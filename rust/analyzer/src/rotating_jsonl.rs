use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::Serialize;

#[derive(Default)]
pub(crate) struct RotatingJsonl {
    path: Option<PathBuf>,
    file: Option<File>,
    current_bytes: u64,
    max_bytes: u64,
    retained_files: usize,
}

impl RotatingJsonl {
    pub(crate) fn open(path: PathBuf, max_bytes: u64, retained_files: usize) -> Result<Self> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("create JSONL log directory {}", parent.display()))?;
        }
        let file = Self::open_file(&path)?;
        let current_bytes = file
            .metadata()
            .with_context(|| format!("stat JSONL log {}", path.display()))?
            .len();
        Ok(Self {
            path: Some(path),
            file: Some(file),
            current_bytes,
            max_bytes,
            retained_files,
        })
    }

    fn open_file(path: &Path) -> Result<File> {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("open JSONL log {}", path.display()))
    }

    pub(crate) fn enabled(&self) -> bool {
        self.file.is_some()
    }

    pub(crate) fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    fn rotated_path(path: &Path, index: usize) -> PathBuf {
        let mut value: OsString = path.as_os_str().to_os_string();
        value.push(format!(".{index}"));
        PathBuf::from(value)
    }

    fn rotate(&mut self) -> Result<()> {
        let path = self
            .path
            .as_deref()
            .context("JSONL log path is unavailable")?
            .to_path_buf();
        self.file.take();

        if self.retained_files == 0 {
            if path.exists() {
                fs::remove_file(&path)
                    .with_context(|| format!("truncate JSONL log {}", path.display()))?;
            }
        } else {
            let oldest = Self::rotated_path(&path, self.retained_files);
            if oldest.exists() {
                fs::remove_file(&oldest)
                    .with_context(|| format!("remove oldest JSONL log {}", oldest.display()))?;
            }
            for index in (1..self.retained_files).rev() {
                let source = Self::rotated_path(&path, index);
                if source.exists() {
                    let destination = Self::rotated_path(&path, index + 1);
                    fs::rename(&source, &destination).with_context(|| {
                        format!(
                            "rotate JSONL log {} to {}",
                            source.display(),
                            destination.display()
                        )
                    })?;
                }
            }
            if path.exists() {
                let destination = Self::rotated_path(&path, 1);
                fs::rename(&path, &destination).with_context(|| {
                    format!(
                        "rotate JSONL log {} to {}",
                        path.display(),
                        destination.display()
                    )
                })?;
            }
        }

        self.file = Some(Self::open_file(&path)?);
        self.current_bytes = 0;
        Ok(())
    }

    pub(crate) fn write<T: Serialize>(&mut self, record: &T) -> io::Result<bool> {
        let mut encoded = serde_json::to_vec(record)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        encoded.push(b'\n');
        let encoded_len = encoded.len() as u64;
        let mut rotated = false;
        if self.current_bytes > 0 && self.current_bytes.saturating_add(encoded_len) > self.max_bytes
        {
            self.rotate().map_err(io::Error::other)?;
            rotated = true;
        }
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotConnected, "JSONL log is disabled"))?;
        file.write_all(&encoded)?;
        file.flush()?;
        self.current_bytes = self.current_bytes.saturating_add(encoded_len);
        Ok(rotated)
    }
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use serde_json::json;

    use super::*;

    fn test_path(name: &str) -> PathBuf {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "straggler-analyzer-{name}-{}-{nonce}.jsonl",
            std::process::id()
        ))
    }

    #[test]
    fn rotates_and_bounds_retained_files() {
        let path = test_path("rotation");
        let mut log = RotatingJsonl::open(path.clone(), 80, 2).unwrap();

        assert!(!log
            .write(&json!({"record": 1, "payload": "x".repeat(40)}))
            .unwrap());
        assert!(log
            .write(&json!({"record": 2, "payload": "x".repeat(40)}))
            .unwrap());
        assert!(log
            .write(&json!({"record": 3, "payload": "x".repeat(40)}))
            .unwrap());
        assert!(log
            .write(&json!({"record": 4, "payload": "x".repeat(40)}))
            .unwrap());

        let active = fs::read_to_string(&path).unwrap();
        let previous = fs::read_to_string(RotatingJsonl::rotated_path(&path, 1)).unwrap();
        assert!(active.contains("\"record\":4"));
        assert!(previous.contains("\"record\":3"));
        assert!(RotatingJsonl::rotated_path(&path, 2).exists());
        assert!(!RotatingJsonl::rotated_path(&path, 3).exists());

        let _ = fs::remove_file(&path);
        let _ = fs::remove_file(RotatingJsonl::rotated_path(&path, 1));
        let _ = fs::remove_file(RotatingJsonl::rotated_path(&path, 2));
    }
}
