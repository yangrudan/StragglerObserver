use std::net::SocketAddr;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use clap::Parser;
use straggler_protocol::{BatchAck, MetricBatch, MetricRecord};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpStream, UnixDatagram};
use tokio::sync::mpsc;
use tokio::time;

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

    #[arg(long, default_value_t = 65_536)]
    max_frame_bytes: usize,

    #[arg(long, default_value_t = 256)]
    send_queue_capacity: usize,

    #[arg(long, default_value_t = 64)]
    priority_queue_capacity: usize,

    #[arg(long, default_value_t = 100)]
    reconnect_initial_ms: u64,

    #[arg(long, default_value_t = 5_000)]
    reconnect_max_ms: u64,

    #[arg(long, default_value_t = 5_000)]
    ack_timeout_ms: u64,

    #[arg(long, default_value_t = 5_000)]
    stats_interval_ms: u64,
}

#[derive(Debug)]
struct QueuedBatch {
    batch: MetricBatch,
}

#[derive(Clone, Copy)]
struct TcpWriterConfig {
    analyzer_addr: SocketAddr,
    reconnect_initial_ms: u64,
    reconnect_max_ms: u64,
    ack_timeout_ms: u64,
    max_frame_bytes: usize,
}

#[derive(Default)]
struct TransportCounters {
    batches_queued: AtomicU64,
    batches_dropped_queue_full: AtomicU64,
    records_dropped_queue_full: AtomicU64,
    records_dropped_oversize: AtomicU64,
    connect_successes: AtomicU64,
    connect_failures: AtomicU64,
    batches_retried: AtomicU64,
    batches_acked: AtomicU64,
    protocol_errors: AtomicU64,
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

fn agent_instance_id(hostname: &str) -> String {
    format!("{hostname}-{}-{}", std::process::id(), now_ns())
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

async fn write_frame(stream: &mut TcpStream, payload: &[u8]) -> Result<()> {
    let length = u32::try_from(payload.len()).context("TCP frame exceeds u32")?;
    stream.write_u32(length).await?;
    stream.write_all(payload).await?;
    stream.flush().await?;
    Ok(())
}

async fn read_ack(stream: &mut TcpStream, max_frame_bytes: usize) -> Result<BatchAck> {
    let length = stream.read_u32().await? as usize;
    if length == 0 || length > max_frame_bytes {
        bail!("invalid ACK frame length {length}");
    }
    let mut payload = vec![0_u8; length];
    stream.read_exact(&mut payload).await?;
    serde_json::from_slice(&payload).context("decode analyzer ACK")
}

async fn tcp_writer(
    config: TcpWriterConfig,
    mut priority_rx: mpsc::Receiver<QueuedBatch>,
    mut normal_rx: mpsc::Receiver<QueuedBatch>,
    counters: Arc<TransportCounters>,
) {
    let TcpWriterConfig {
        analyzer_addr,
        reconnect_initial_ms,
        reconnect_max_ms,
        ack_timeout_ms,
        max_frame_bytes,
    } = config;
    let mut stream: Option<TcpStream> = None;
    let initial_backoff = reconnect_initial_ms.max(1);
    let mut backoff_ms = initial_backoff;
    let mut next_batch_seq = 1_u64;

    loop {
        let mut queued = tokio::select! {
            biased;
            batch = priority_rx.recv() => {
                match batch {
                    Some(batch) => batch,
                    None => match normal_rx.recv().await {
                        Some(batch) => batch,
                        None => break,
                    },
                }
            }
            batch = normal_rx.recv() => {
                match batch {
                    Some(batch) => batch,
                    None => match priority_rx.recv().await {
                        Some(batch) => batch,
                        None => break,
                    },
                }
            }
        };
        queued.batch.batch_seq = next_batch_seq;
        next_batch_seq = next_batch_seq.saturating_add(1);
        let payload = match serde_json::to_vec(&queued.batch) {
            Ok(payload) => payload,
            Err(_) => {
                counters.protocol_errors.fetch_add(1, Ordering::Relaxed);
                continue;
            }
        };

        loop {
            if stream.is_none() {
                match time::timeout(
                    Duration::from_millis(ack_timeout_ms.max(1)),
                    TcpStream::connect(analyzer_addr),
                )
                .await
                {
                    Ok(Ok(connected)) => {
                        let _ = connected.set_nodelay(true);
                        stream = Some(connected);
                        counters.connect_successes.fetch_add(1, Ordering::Relaxed);
                        backoff_ms = initial_backoff;
                    }
                    _ => {
                        counters.connect_failures.fetch_add(1, Ordering::Relaxed);
                        time::sleep(Duration::from_millis(backoff_ms)).await;
                        backoff_ms = backoff_ms
                            .saturating_mul(2)
                            .min(reconnect_max_ms.max(initial_backoff));
                        continue;
                    }
                }
            }

            let connected = stream.as_mut().expect("stream initialized");
            let outcome = time::timeout(Duration::from_millis(ack_timeout_ms.max(1)), async {
                write_frame(connected, &payload).await?;
                let ack = read_ack(connected, max_frame_bytes).await?;
                if ack.schema_version != 1
                    || ack.agent_instance_id != queued.batch.agent_instance_id
                    || ack.batch_seq != queued.batch.batch_seq
                {
                    bail!("mismatched analyzer ACK");
                }
                Result::<()>::Ok(())
            })
            .await;

            if matches!(outcome, Ok(Ok(()))) {
                counters.batches_acked.fetch_add(1, Ordering::Relaxed);
                backoff_ms = initial_backoff;
                break;
            }

            counters.batches_retried.fetch_add(1, Ordering::Relaxed);
            if matches!(outcome, Ok(Err(_))) {
                counters.protocol_errors.fetch_add(1, Ordering::Relaxed);
            }
            stream = None;
            time::sleep(Duration::from_millis(backoff_ms)).await;
            backoff_ms = backoff_ms
                .saturating_mul(2)
                .min(reconnect_max_ms.max(initial_backoff));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn enqueue_partition(
    records: Vec<MetricRecord>,
    sender: &mpsc::Sender<QueuedBatch>,
    agent_hostname: &str,
    instance_id: &str,
    configured_batch_size: usize,
    max_frame_bytes: usize,
    counters: &TransportCounters,
) {
    let mut offset = 0;
    while offset < records.len() {
        let mut take = configured_batch_size.max(1).min(records.len() - offset);
        loop {
            let batch = MetricBatch {
                schema_version: 1,
                agent_instance_id: instance_id.to_string(),
                // The writer assigns the sequence in actual wire order. Using the
                // largest value here also makes the frame-size check conservative.
                batch_seq: u64::MAX,
                agent_hostname: agent_hostname.to_string(),
                sent_at_ns: now_ns(),
                records: records[offset..offset + take].to_vec(),
            };
            match serde_json::to_vec(&batch) {
                Ok(payload) if payload.len() <= max_frame_bytes.max(256) => {
                    let record_count = batch.records.len() as u64;
                    if sender.try_send(QueuedBatch { batch }).is_ok() {
                        counters.batches_queued.fetch_add(1, Ordering::Relaxed);
                    } else {
                        counters
                            .batches_dropped_queue_full
                            .fetch_add(1, Ordering::Relaxed);
                        counters
                            .records_dropped_queue_full
                            .fetch_add(record_count, Ordering::Relaxed);
                    }
                    break;
                }
                Ok(_) if take > 1 => take = (take / 2).max(1),
                _ => {
                    counters
                        .records_dropped_oversize
                        .fetch_add(take as u64, Ordering::Relaxed);
                    break;
                }
            }
        }
        offset += take;
    }
}

#[allow(clippy::too_many_arguments)]
fn flush(
    records: &mut Vec<MetricRecord>,
    priority_tx: &mpsc::Sender<QueuedBatch>,
    normal_tx: &mpsc::Sender<QueuedBatch>,
    agent_hostname: &str,
    instance_id: &str,
    configured_batch_size: usize,
    max_frame_bytes: usize,
    counters: &TransportCounters,
) {
    if records.is_empty() {
        return;
    }
    let drained = std::mem::take(records);
    let (priority, normal): (Vec<_>, Vec<_>) = drained
        .into_iter()
        .partition(MetricRecord::is_iteration_timing);
    if !priority.is_empty() {
        enqueue_partition(
            priority,
            priority_tx,
            agent_hostname,
            instance_id,
            configured_batch_size,
            max_frame_bytes,
            counters,
        );
    }
    if !normal.is_empty() {
        enqueue_partition(
            normal,
            normal_tx,
            agent_hostname,
            instance_id,
            configured_batch_size,
            max_frame_bytes,
            counters,
        );
    }
}

fn emit_stats(
    instance_id: &str,
    priority_depth: usize,
    normal_depth: usize,
    counters: &TransportCounters,
) {
    eprintln!(
        "{}",
        serde_json::json!({
            "schema_version": 1,
            "event": "straggler_node_agent_stats",
            "transport": "tcp",
            "agent_instance_id": instance_id,
            "priority_queue_depth": priority_depth,
            "normal_queue_depth": normal_depth,
            "batches_queued": counters.batches_queued.load(Ordering::Relaxed),
            "batches_dropped_queue_full": counters.batches_dropped_queue_full.load(Ordering::Relaxed),
            "records_dropped_queue_full": counters.records_dropped_queue_full.load(Ordering::Relaxed),
            "records_dropped_oversize": counters.records_dropped_oversize.load(Ordering::Relaxed),
            "connect_successes": counters.connect_successes.load(Ordering::Relaxed),
            "connect_failures": counters.connect_failures.load(Ordering::Relaxed),
            "batches_retried": counters.batches_retried.load(Ordering::Relaxed),
            "batches_acked": counters.batches_acked.load(Ordering::Relaxed),
            "protocol_errors": counters.protocol_errors.load(Ordering::Relaxed),
        })
    );
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if args.send_queue_capacity == 0
        || args.priority_queue_capacity == 0
        || args.max_frame_bytes < 256
    {
        bail!("queue capacities must be positive and --max-frame-bytes must be at least 256");
    }

    prepare_socket_path(&args.socket_path)?;
    let uds = UnixDatagram::bind(&args.socket_path)
        .with_context(|| format!("bind {}", args.socket_path.display()))?;
    let bound_socket_identity = socket_identity(&args.socket_path)?;
    let agent_hostname = hostname();
    let instance_id = agent_instance_id(&agent_hostname);
    let counters = Arc::new(TransportCounters::default());
    let (priority_tx, priority_rx) = mpsc::channel(args.priority_queue_capacity);
    let (normal_tx, normal_rx) = mpsc::channel(args.send_queue_capacity);
    let writer = tokio::spawn(tcp_writer(
        TcpWriterConfig {
            analyzer_addr: args.analyzer_addr,
            reconnect_initial_ms: args.reconnect_initial_ms,
            reconnect_max_ms: args.reconnect_max_ms,
            ack_timeout_ms: args.ack_timeout_ms,
            max_frame_bytes: args.max_frame_bytes,
        },
        priority_rx,
        normal_rx,
        Arc::clone(&counters),
    ));

    let mut buffer = vec![0_u8; args.max_datagram_bytes.max(256)];
    let mut records = Vec::with_capacity(args.batch_size.max(1));
    let mut ticker = time::interval(Duration::from_millis(args.flush_ms.max(1)));
    ticker.set_missed_tick_behavior(time::MissedTickBehavior::Skip);
    let mut stats_ticker = time::interval(Duration::from_millis(args.stats_interval_ms.max(1)));
    stats_ticker.set_missed_tick_behavior(time::MissedTickBehavior::Skip);

    eprintln!(
        "straggler-node-agent socket={} analyzer={} transport=tcp instance={}",
        args.socket_path.display(),
        args.analyzer_addr,
        instance_id
    );

    loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => break,
            _ = ticker.tick() => {
                flush(
                    &mut records, &priority_tx, &normal_tx, &agent_hostname, &instance_id,
                    args.batch_size, args.max_frame_bytes, &counters,
                );
            }
            _ = stats_ticker.tick() => {
                emit_stats(
                    &instance_id,
                    args.priority_queue_capacity.saturating_sub(priority_tx.capacity()),
                    args.send_queue_capacity.saturating_sub(normal_tx.capacity()),
                    &counters,
                );
            }
            result = uds.recv(&mut buffer) => {
                match result {
                    Ok(size) => {
                        if let Ok(metric) = serde_json::from_slice::<MetricRecord>(&buffer[..size]) {
                            if metric.is_valid() {
                                let urgent = metric.is_iteration_timing();
                                records.push(metric);
                                if urgent || records.len() >= args.batch_size.max(1) {
                                    flush(
                                        &mut records, &priority_tx, &normal_tx,
                                        &agent_hostname, &instance_id,
                                        args.batch_size, args.max_frame_bytes, &counters,
                                    );
                                }
                            }
                        }
                    }
                    Err(_) => {
                        time::sleep(Duration::from_millis(10)).await;
                    }
                }
            }
        }
    }

    flush(
        &mut records,
        &priority_tx,
        &normal_tx,
        &agent_hostname,
        &instance_id,
        args.batch_size,
        args.max_frame_bytes,
        &counters,
    );
    drop(priority_tx);
    drop(normal_tx);
    let mut writer = writer;
    if time::timeout(Duration::from_secs(2), &mut writer)
        .await
        .is_err()
    {
        writer.abort();
    }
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

    fn queued_batch(instance_id: &str, label: &str) -> QueuedBatch {
        QueuedBatch {
            batch: MetricBatch {
                schema_version: 1,
                agent_instance_id: instance_id.to_string(),
                batch_seq: u64::MAX,
                agent_hostname: label.to_string(),
                sent_at_ns: 1,
                records: Vec::new(),
            },
        }
    }

    async fn read_wire_batch(stream: &mut TcpStream) -> MetricBatch {
        let length = stream.read_u32().await.unwrap() as usize;
        let mut payload = vec![0_u8; length];
        stream.read_exact(&mut payload).await.unwrap();
        serde_json::from_slice(&payload).unwrap()
    }

    async fn write_wire_ack(stream: &mut TcpStream, instance_id: &str, batch_seq: u64) {
        let payload = serde_json::to_vec(&BatchAck {
            schema_version: 1,
            agent_instance_id: instance_id.to_string(),
            batch_seq,
        })
        .unwrap();
        stream.write_u32(payload.len() as u32).await.unwrap();
        stream.write_all(&payload).await.unwrap();
        stream.flush().await.unwrap();
    }

    fn spawn_test_writer(
        address: SocketAddr,
        priority: Vec<QueuedBatch>,
        normal: Vec<QueuedBatch>,
        counters: Arc<TransportCounters>,
    ) -> tokio::task::JoinHandle<()> {
        let (priority_tx, priority_rx) = mpsc::channel(priority.len().max(1));
        let (normal_tx, normal_rx) = mpsc::channel(normal.len().max(1));
        for batch in priority {
            priority_tx.try_send(batch).unwrap();
        }
        for batch in normal {
            normal_tx.try_send(batch).unwrap();
        }
        drop(priority_tx);
        drop(normal_tx);
        tokio::spawn(tcp_writer(
            TcpWriterConfig {
                analyzer_addr: address,
                reconnect_initial_ms: 1,
                reconnect_max_ms: 5,
                ack_timeout_ms: 1_000,
                max_frame_bytes: 65_536,
            },
            priority_rx,
            normal_rx,
            counters,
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

    #[tokio::test]
    async fn wrong_ack_reconnects_and_retries_the_same_batch() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut first_stream, _) = listener.accept().await.unwrap();
            let first = read_wire_batch(&mut first_stream).await;
            write_wire_ack(&mut first_stream, "wrong-instance", first.batch_seq).await;
            drop(first_stream);

            let (mut second_stream, _) = listener.accept().await.unwrap();
            let second = read_wire_batch(&mut second_stream).await;
            write_wire_ack(
                &mut second_stream,
                &second.agent_instance_id,
                second.batch_seq,
            )
            .await;
            (first, second)
        });

        let counters = Arc::new(TransportCounters::default());
        let writer = spawn_test_writer(
            address,
            Vec::new(),
            vec![queued_batch("agent-wrong-ack", "normal")],
            Arc::clone(&counters),
        );
        time::timeout(Duration::from_secs(5), writer)
            .await
            .unwrap()
            .unwrap();
        let (first, second) = server.await.unwrap();

        assert_eq!(first.agent_instance_id, second.agent_instance_id);
        assert_eq!(first.batch_seq, 1);
        assert_eq!(second.batch_seq, 1);
        assert_eq!(counters.batches_retried.load(Ordering::Relaxed), 1);
        assert_eq!(counters.protocol_errors.load(Ordering::Relaxed), 1);
        assert_eq!(counters.batches_acked.load(Ordering::Relaxed), 1);
        assert_eq!(counters.connect_successes.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn analyzer_restart_retries_unacked_batch() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut before_restart, _) = listener.accept().await.unwrap();
            let first = read_wire_batch(&mut before_restart).await;
            drop(before_restart);

            let (mut after_restart, _) = listener.accept().await.unwrap();
            let retried = read_wire_batch(&mut after_restart).await;
            write_wire_ack(
                &mut after_restart,
                &retried.agent_instance_id,
                retried.batch_seq,
            )
            .await;
            (first, retried)
        });

        let counters = Arc::new(TransportCounters::default());
        let writer = spawn_test_writer(
            address,
            Vec::new(),
            vec![queued_batch("agent-analyzer-restart", "normal")],
            Arc::clone(&counters),
        );
        time::timeout(Duration::from_secs(5), writer)
            .await
            .unwrap()
            .unwrap();
        let (first, retried) = server.await.unwrap();

        assert_eq!(first.agent_instance_id, retried.agent_instance_id);
        assert_eq!(first.batch_seq, retried.batch_seq);
        assert_eq!(first.batch_seq, 1);
        assert_eq!(counters.batches_retried.load(Ordering::Relaxed), 1);
        assert_eq!(counters.batches_acked.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn ack_then_disconnect_reconnects_for_the_next_batch() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut first_stream, _) = listener.accept().await.unwrap();
            let first = read_wire_batch(&mut first_stream).await;
            write_wire_ack(&mut first_stream, &first.agent_instance_id, first.batch_seq).await;
            drop(first_stream);

            let (mut second_stream, _) = listener.accept().await.unwrap();
            let second = read_wire_batch(&mut second_stream).await;
            write_wire_ack(
                &mut second_stream,
                &second.agent_instance_id,
                second.batch_seq,
            )
            .await;
            (first, second)
        });

        let counters = Arc::new(TransportCounters::default());
        let writer = spawn_test_writer(
            address,
            Vec::new(),
            vec![
                queued_batch("agent-after-ack", "first"),
                queued_batch("agent-after-ack", "second"),
            ],
            Arc::clone(&counters),
        );
        time::timeout(Duration::from_secs(5), writer)
            .await
            .unwrap()
            .unwrap();
        let (first, second) = server.await.unwrap();

        assert_eq!(first.batch_seq, 1);
        assert_eq!(second.batch_seq, 2);
        assert_eq!(first.agent_hostname, "first");
        assert_eq!(second.agent_hostname, "second");
        assert_eq!(counters.batches_acked.load(Ordering::Relaxed), 2);
        assert!(counters.batches_retried.load(Ordering::Relaxed) >= 1);
        assert_eq!(counters.connect_successes.load(Ordering::Relaxed), 2);
    }

    #[tokio::test]
    async fn agent_restart_uses_a_new_instance_and_resets_wire_sequence() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut old_stream, _) = listener.accept().await.unwrap();
            let old = read_wire_batch(&mut old_stream).await;
            write_wire_ack(&mut old_stream, &old.agent_instance_id, old.batch_seq).await;
            drop(old_stream);

            let (mut new_stream, _) = listener.accept().await.unwrap();
            let new = read_wire_batch(&mut new_stream).await;
            write_wire_ack(&mut new_stream, &new.agent_instance_id, new.batch_seq).await;
            (old, new)
        });

        let old_counters = Arc::new(TransportCounters::default());
        let old_writer = spawn_test_writer(
            address,
            Vec::new(),
            vec![queued_batch("agent-old-instance", "old")],
            Arc::clone(&old_counters),
        );
        time::timeout(Duration::from_secs(5), old_writer)
            .await
            .unwrap()
            .unwrap();

        let new_counters = Arc::new(TransportCounters::default());
        let new_writer = spawn_test_writer(
            address,
            Vec::new(),
            vec![queued_batch("agent-new-instance", "new")],
            Arc::clone(&new_counters),
        );
        time::timeout(Duration::from_secs(5), new_writer)
            .await
            .unwrap()
            .unwrap();

        let (old, new) = server.await.unwrap();
        assert_ne!(old.agent_instance_id, new.agent_instance_id);
        assert_eq!(old.batch_seq, 1);
        assert_eq!(new.batch_seq, 1);
        assert_eq!(old_counters.batches_acked.load(Ordering::Relaxed), 1);
        assert_eq!(new_counters.batches_acked.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn priority_queue_order_defines_monotonic_wire_sequence() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let first = read_wire_batch(&mut stream).await;
            write_wire_ack(&mut stream, &first.agent_instance_id, first.batch_seq).await;
            let second = read_wire_batch(&mut stream).await;
            write_wire_ack(&mut stream, &second.agent_instance_id, second.batch_seq).await;
            (first, second)
        });

        let counters = Arc::new(TransportCounters::default());
        let writer = spawn_test_writer(
            address,
            vec![queued_batch("agent-priority", "priority")],
            vec![queued_batch("agent-priority", "normal")],
            Arc::clone(&counters),
        );
        time::timeout(Duration::from_secs(5), writer)
            .await
            .unwrap()
            .unwrap();
        let (first, second) = server.await.unwrap();

        assert_eq!(first.agent_hostname, "priority");
        assert_eq!(first.batch_seq, 1);
        assert_eq!(second.agent_hostname, "normal");
        assert_eq!(second.batch_seq, 2);
        assert_eq!(counters.batches_acked.load(Ordering::Relaxed), 2);
        assert_eq!(counters.batches_retried.load(Ordering::Relaxed), 0);
    }
}
