use std::net::SocketAddr;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use clap::Parser;
use straggler_protocol::{MetricBatch, MetricRecord};
use tokio::net::{UdpSocket, UnixDatagram};
use tokio::time;

const MAX_UDP_PAYLOAD: usize = 60_000;

#[derive(Debug, Parser)]
#[command(about = "Fail-open per-node collector for Megatron straggler samples")]
struct Args {
    #[arg(long)]
    socket_path: PathBuf,

    #[arg(long)]
    analyzer_addr: SocketAddr,

    #[arg(long, default_value_t = 64)]
    batch_size: usize,

    #[arg(long, default_value_t = 250)]
    flush_ms: u64,

    #[arg(long, default_value_t = 4096)]
    max_datagram_bytes: usize,
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

fn hostname() -> String {
    std::env::var("HOSTNAME").unwrap_or_else(|_| "unknown".to_string())
}

fn prepare_socket_path(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("create socket directory {}", parent.display()))?;
    }
    match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_socket() => {
            std::fs::remove_file(path)
                .with_context(|| format!("remove stale socket {}", path.display()))?;
        }
        Ok(_) => bail!("refusing to remove non-socket path {}", path.display()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(error).with_context(|| format!("inspect socket path {}", path.display()));
        }
    }
    Ok(())
}

fn socket_identity(path: &Path) -> Result<(u64, u64)> {
    let metadata = std::fs::symlink_metadata(path)
        .with_context(|| format!("inspect bound socket {}", path.display()))?;
    if !metadata.file_type().is_socket() {
        bail!("bound path is not a socket: {}", path.display());
    }
    Ok((metadata.dev(), metadata.ino()))
}

fn remove_bound_socket(path: &Path, expected_identity: (u64, u64)) {
    let Ok(metadata) = std::fs::symlink_metadata(path) else {
        return;
    };
    if metadata.file_type().is_socket() && (metadata.dev(), metadata.ino()) == expected_identity {
        let _ = std::fs::remove_file(path);
    }
}

async fn flush(
    udp: &UdpSocket,
    analyzer_addr: SocketAddr,
    agent_hostname: &str,
    records: &mut Vec<MetricRecord>,
    configured_batch_size: usize,
) {
    if records.is_empty() {
        return;
    }
    let drained = std::mem::take(records);
    let mut offset = 0;
    while offset < drained.len() {
        let mut take = configured_batch_size.max(1).min(drained.len() - offset);
        loop {
            let batch = MetricBatch {
                agent_hostname: agent_hostname.to_string(),
                sent_at_ns: now_ns(),
                records: drained[offset..offset + take].to_vec(),
            };
            match serde_json::to_vec(&batch) {
                Ok(payload) if payload.len() <= MAX_UDP_PAYLOAD => {
                    let _ = udp.send_to(&payload, analyzer_addr).await;
                    break;
                }
                Ok(_) if take > 1 => take = (take / 2).max(1),
                _ => break,
            }
        }
        offset += take;
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    prepare_socket_path(&args.socket_path)?;
    let uds = UnixDatagram::bind(&args.socket_path)
        .with_context(|| format!("bind {}", args.socket_path.display()))?;
    let bound_socket_identity = socket_identity(&args.socket_path)?;
    let udp = UdpSocket::bind("0.0.0.0:0")
        .await
        .context("bind UDP sender")?;
    let agent_hostname = hostname();
    let mut buffer = vec![0_u8; args.max_datagram_bytes.max(256)];
    let mut records = Vec::with_capacity(args.batch_size.max(1));
    let mut ticker = time::interval(Duration::from_millis(args.flush_ms.max(1)));
    ticker.set_missed_tick_behavior(time::MissedTickBehavior::Skip);

    eprintln!(
        "straggler-node-agent socket={} analyzer={}",
        args.socket_path.display(),
        args.analyzer_addr
    );

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            _ = ticker.tick() => {
                flush(
                    &udp,
                    args.analyzer_addr,
                    &agent_hostname,
                    &mut records,
                    args.batch_size,
                ).await;
            }
            result = uds.recv(&mut buffer) => {
                match result {
                    Ok(size) => {
                        if let Ok(metric) = serde_json::from_slice::<MetricRecord>(&buffer[..size]) {
                            if metric.is_valid() {
                                records.push(metric);
                            }
                        }
                        if records.len() >= args.batch_size.max(1) {
                            flush(
                                &udp,
                                args.analyzer_addr,
                                &agent_hostname,
                                &mut records,
                                args.batch_size,
                            ).await;
                        }
                    }
                    Err(_) => {
                        // Receiving failures are local observability failures.
                        // Keep the process alive and never affect training ranks.
                        time::sleep(Duration::from_millis(10)).await;
                    }
                }
            }
        }
    }

    flush(
        &udp,
        args.analyzer_addr,
        &agent_hostname,
        &mut records,
        args.batch_size,
    )
    .await;
    remove_bound_socket(&args.socket_path, bound_socket_identity);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixDatagram as StdUnixDatagram;

    fn test_path(label: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "straggler-node-agent-{}-{}-{label}",
            std::process::id(),
            now_ns()
        ))
    }

    #[test]
    fn refuses_to_remove_regular_file() {
        let path = test_path("regular");
        std::fs::write(&path, b"keep").unwrap();

        let error = prepare_socket_path(&path).unwrap_err();

        assert!(error.to_string().contains("refusing to remove non-socket"));
        assert_eq!(std::fs::read(&path).unwrap(), b"keep");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn removes_stale_unix_socket() {
        let path = test_path("stale-socket");
        let socket = StdUnixDatagram::bind(&path).unwrap();
        drop(socket);

        prepare_socket_path(&path).unwrap();

        assert!(!path.exists());
    }

    #[test]
    fn shutdown_cleanup_preserves_replacement_file() {
        let path = test_path("replacement");
        let socket = StdUnixDatagram::bind(&path).unwrap();
        let identity = socket_identity(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        std::fs::write(&path, b"replacement").unwrap();

        remove_bound_socket(&path, identity);

        assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
        std::fs::remove_file(path).unwrap();
        drop(socket);
    }
}
