//! The optional context statistics table (`system.ctx`): download, update
//! and removal.
//!
//! The table is derived from CC BY-SA 4.0 text, so like the neural model it
//! is not bundled. The settings app downloads it from a data release into the
//! data directory, where `paths::with_user_data` loads it when a converter
//! starts. The version this build offers is pinned by its SHA-256.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use sha2::{Digest, Sha256};
use sweet_engine::paths;
use sweet_ui::eframe::egui::{self, RichText};
use sweet_ui::{card_group, setting_row};

const FILE_NAME: &str = "system.ctx";
const TAG: &str = "context-stats-2026.12.21";
const SHA256: &str = "d7988eca16db22ff9c9b377025964f3b9f226ebb54aab74a527886038fe01cc2";
const BYTES: u64 = 117_746_704;

fn url() -> String {
    format!("https://github.com/frost-1256/sweet-ime/releases/download/{TAG}/{FILE_NAME}")
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Missing,
    /// The table this build offers, recorded by its sidecar.
    Current,
    /// Another table: an older download or one placed by hand.
    Other,
}

fn state(dir: &Path) -> State {
    let path = dir.join(FILE_NAME);
    if !path.is_file() {
        return State::Missing;
    }
    let recorded = std::fs::read_to_string(sweet_engine::trust::sidecar_path(&path))
        .map(|s| s.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if recorded == SHA256 {
        State::Current
    } else {
        State::Other
    }
}

/// A unique name next to `path` for a file moved out of the way.
fn aside_path(path: &Path, tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    let mut name = path.as_os_str().to_os_string();
    name.push(format!(".{tag}-{}-{nanos}", std::process::id()));
    PathBuf::from(name)
}

/// Removes tables that running input methods still mapped when they were
/// replaced or removed.
fn remove_leftovers(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("system.ctx.old-") || name.starts_with("system.ctx.part-") {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Moves the current table aside and deletes it if no process maps it.
fn remove(dir: &Path) -> Result<(), String> {
    let path = dir.join(FILE_NAME);
    let _ = std::fs::remove_file(sweet_engine::trust::sidecar_path(&path));
    match std::fs::metadata(&path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        _ => {}
    }
    let old = aside_path(&path, "old");
    std::fs::rename(&path, &old).map_err(|e| format!("統計表を削除できません: {e}"))?;
    let _ = std::fs::remove_file(&old);
    Ok(())
}

/// Puts a verified download in place of the current table.
fn install(dir: &Path, part: &Path) -> Result<(), String> {
    let path = dir.join(FILE_NAME);
    let sidecar = sweet_engine::trust::sidecar_path(&path);
    let _ = std::fs::remove_file(&sidecar);
    let old = path.exists().then(|| aside_path(&path, "old"));
    if let Some(old) = &old {
        std::fs::rename(&path, old).map_err(|e| format!("今の統計表を置き換えられません: {e}"))?;
    }
    if let Err(e) = std::fs::rename(part, &path) {
        if let Some(old) = &old {
            let _ = std::fs::rename(old, &path);
        }
        return Err(format!("統計表を保存できません: {e}"));
    }
    if let Some(old) = &old {
        let _ = std::fs::remove_file(old);
    }
    sweet_engine::user_file::write(&sidecar, &format!("{SHA256}\n"))
        .map_err(|e| format!("統計表の記録を保存できません: {e}"))
}

#[derive(Default)]
struct Progress {
    received: AtomicU64,
    cancel: AtomicBool,
    result: Mutex<Option<Result<(), String>>>,
}

fn download(dir: &Path, progress: &Progress) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("保存先のフォルダーを作れません: {e}"))?;
    let part = aside_path(&dir.join(FILE_NAME), "part");
    let result = download_to(&part, progress).and_then(|()| install(dir, &part));
    let _ = std::fs::remove_file(&part);
    result
}

fn download_to(part: &Path, progress: &Progress) -> Result<(), String> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(part)
        .map_err(|e| format!("ダウンロード先のファイルを作れません: {e}"))?;
    let mut child = crate::update::curl()
        .args([
            "-q",
            "-fsSL",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "15",
            "--max-time",
            "1800",
            "--max-redirs",
            "5",
            "--max-filesize",
        ])
        .arg(BYTES.to_string())
        .args(["-H", "User-Agent: sweet-ime-settings", "--"])
        .arg(url())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("curl を実行できません: {e}"))?;
    let mut stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let errors = std::thread::spawn(move || crate::update::drain_stderr(stderr));
    let mut hasher = Sha256::new();
    let mut received = 0u64;
    let mut buf = vec![0u8; 256 * 1024];
    let failure = loop {
        if progress.cancel.load(Ordering::Relaxed) {
            break Some("ダウンロードを中止しました。".to_string());
        }
        match stdout.read(&mut buf) {
            Ok(0) => break None,
            Ok(n) => {
                received += n as u64;
                if received > BYTES {
                    break Some("ダウンロードしたファイルが大きすぎます。".into());
                }
                hasher.update(&buf[..n]);
                if let Err(e) = file.write_all(&buf[..n]) {
                    break Some(format!("ダウンロードしたファイルを保存できません: {e}"));
                }
                progress.received.store(received, Ordering::Relaxed);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => break Some(format!("ダウンロードに失敗しました: {e}")),
        }
    };
    if let Some(message) = failure {
        let _ = child.kill();
        let _ = child.wait();
        let _ = errors.join();
        return Err(message);
    }
    let status = child
        .wait()
        .map_err(|e| format!("curl を実行できません: {e}"))?;
    let stderr = errors.join().unwrap_or_default();
    if !status.success() {
        return Err(format!("通信に失敗しました: {stderr}"));
    }
    file.sync_all()
        .map_err(|e| format!("ダウンロードしたファイルを保存できません: {e}"))?;
    drop(file);
    if received != BYTES {
        return Err(format!(
            "ダウンロードしたファイルのサイズが違います（{received} / {BYTES} バイト）。"
        ));
    }
    let digest: String = hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    if digest != SHA256 {
        return Err("ダウンロードしたファイルのハッシュが一致しません。".into());
    }
    Ok(())
}

fn megabytes(bytes: u64) -> String {
    format!("{:.0} MB", bytes as f64 / 1_000_000.0)
}

fn applied_notice() -> &'static str {
    #[cfg(windows)]
    {
        "Windows にサインインし直すと使われます。"
    }
    #[cfg(not(windows))]
    {
        "ログインし直すと使われます。"
    }
}

/// The row on the dictionary page.
#[derive(Default)]
pub struct ContextStatsCard {
    job: Option<Arc<Progress>>,
    cleaned: bool,
}

impl ContextStatsCard {
    pub fn ui(&mut self, ui: &mut egui::Ui, status: &mut Option<(String, bool)>) {
        let Some(dir) = paths::data_dir() else {
            return;
        };
        if !self.cleaned {
            remove_leftovers(&dir);
            self.cleaned = true;
        }
        if let Some(job) = &self.job {
            let finished = job.result.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(result) = finished {
                *status = Some(match result {
                    Ok(()) => (
                        format!("文脈統計表をダウンロードしました。{}", applied_notice()),
                        true,
                    ),
                    Err(e) => (e, false),
                });
                self.job = None;
            } else {
                ui.ctx().request_repaint_after(Duration::from_millis(200));
            }
        }
        let state = state(&dir);
        let desc = match state {
            State::Missing => format!(
                "長い文の変換精度を上げる追加データです（約 {}、CC BY-SA 4.0）。",
                megabytes(BYTES)
            ),
            State::Current => "ダウンロード済みです。長い文の変換精度を上げます。".into(),
            State::Other => "別の版が入っています。更新すると最新版に置き換えます。".into(),
        };
        card_group(ui, |ui| {
            setting_row(ui, "文脈統計表", &desc, |ui| {
                if let Some(job) = self.job.clone() {
                    if ui.button("中止").clicked() {
                        job.cancel.store(true, Ordering::Relaxed);
                    }
                    let percent = job.received.load(Ordering::Relaxed) * 100 / BYTES;
                    ui.label(RichText::new(format!("{percent}%")).weak());
                    ui.add(egui::Spinner::new());
                    return;
                }
                if state != State::Missing && ui.button("削除").clicked() {
                    *status = Some(match remove(&dir) {
                        Ok(()) => (
                            format!("文脈統計表を削除しました。{}", applied_notice()),
                            true,
                        ),
                        Err(e) => (e, false),
                    });
                }
                let label = match state {
                    State::Missing => Some("ダウンロード"),
                    State::Other => Some("更新"),
                    State::Current => None,
                };
                if let Some(label) = label
                    && ui.button(label).clicked()
                {
                    let job = Arc::new(Progress::default());
                    let worker = Arc::clone(&job);
                    let dir = dir.clone();
                    let ctx = ui.ctx().clone();
                    std::thread::spawn(move || {
                        let result = download(&dir, &worker);
                        *worker.result.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
                        ctx.request_repaint();
                    });
                    self.job = Some(job);
                    *status = None;
                }
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "sweet-ime-context-stats-{name}-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn state_follows_the_recorded_digest() {
        let dir = temp_dir("state");
        assert_eq!(state(&dir), State::Missing);
        let path = dir.join(FILE_NAME);
        std::fs::write(&path, b"table").unwrap();
        assert_eq!(state(&dir), State::Other);
        std::fs::write(
            sweet_engine::trust::sidecar_path(&path),
            format!("{}\n", SHA256.to_ascii_uppercase()),
        )
        .unwrap();
        assert_eq!(state(&dir), State::Current);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn install_replaces_the_table_and_remove_deletes_it() {
        let dir = temp_dir("install");
        let path = dir.join(FILE_NAME);
        std::fs::write(&path, b"old").unwrap();
        let part = aside_path(&path, "part");
        std::fs::write(&part, b"new").unwrap();
        install(&dir, &part).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        assert!(!part.exists());
        assert_eq!(state(&dir), State::Current);
        remove(&dir).unwrap();
        assert_eq!(state(&dir), State::Missing);
        assert!(!sweet_engine::trust::sidecar_path(&path).exists());
        remove_leftovers(&dir);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Downloads the pinned table, then replaces and removes it while a
    /// converter maps it, as a running input method does.
    /// `cargo test -p sweet-settings -- --ignored downloads_the_pinned_table`
    #[test]
    #[ignore = "downloads about 118 MB"]
    fn downloads_the_pinned_table() {
        let dir = temp_dir("download");
        download(&dir, &Progress::default()).unwrap();
        assert_eq!(state(&dir), State::Current);
        let dict = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
        let mapped = sweet_engine::Dictionary::open(dict).ok().map(|d| {
            sweet_engine::Converter::new(d)
                .with_context_stats(dir.join(FILE_NAME))
                .unwrap()
        });
        download(&dir, &Progress::default()).unwrap();
        assert_eq!(state(&dir), State::Current);
        remove(&dir).unwrap();
        assert_eq!(state(&dir), State::Missing);
        drop(mapped);
        remove_leftovers(&dir);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
