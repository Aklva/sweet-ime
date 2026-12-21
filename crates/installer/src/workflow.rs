//! Installation and removal steps executed by the setup worker.

use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Mutex;
use std::sync::mpsc::Sender;

use sweet_ui::eframe::egui;

use crate::{ops, payload};

pub(super) const ZENZ_MODEL: &str = "Miwa-Keita/zenz-v3.1-xsmall";

/// Labels of the steps `run_install` reports, by index.
pub(super) const INSTALL_STEPS: &[&str] = &[
    "ファイルを展開",
    "64 ビットアプリ用に登録",
    "32 ビットアプリ用に登録",
    "日本語キーボードに追加",
    "スタートメニューに追加",
    "アプリの一覧に登録",
    "AI 変換モデルをダウンロード",
];

/// Labels of the steps `run_uninstall` reports, by index.
pub(super) const UNINSTALL_STEPS: &[&str] = &[
    "キーボードの一覧から削除",
    "Windows への登録を解除",
    "スタートメニューから削除",
    "アプリの一覧から削除",
    "ファイルを削除",
    "学習データと設定を削除",
];

pub(super) struct InstallOptions {
    pub(super) keyboard: bool,
    pub(super) shortcut: bool,
    pub(super) model: bool,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum StepState {
    Pending,
    Running,
    Done,
    Skipped,
    Failed,
}

pub(super) enum Msg {
    Step(usize, StepState),
    Detail(String),
    /// Ok(true): finished, Ok(false): finished but a restart is needed.
    Finished(Result<bool, String>),
}

/// Ensures parent directories exist without traversing reparse points or `..`.
fn ensure_safe_parent_dirs(parent: &Path) -> std::io::Result<()> {
    let mut cur = std::path::PathBuf::new();
    for comp in parent.components() {
        match comp {
            std::path::Component::ParentDir => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "parent directory traversal in elevated log path",
                ));
            }
            std::path::Component::CurDir => continue,
            std::path::Component::Prefix(_) | std::path::Component::RootDir => {
                cur.push(comp.as_os_str());
                continue;
            }
            std::path::Component::Normal(seg) => {
                cur.push(seg);
                match std::fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        if ops::is_link(&meta) || !meta.file_type().is_dir() {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::PermissionDenied,
                                "unsafe reparse point in elevated log path",
                            ));
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        std::fs::create_dir(&cur)?;
                        let meta = std::fs::symlink_metadata(&cur)?;
                        if ops::is_link(&meta) || !meta.file_type().is_dir() {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::PermissionDenied,
                                "unsafe reparse point created in elevated log path",
                            ));
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
        }
    }
    Ok(())
}

/// The text log that `--log <path>` asks for.
pub(super) struct Log(Mutex<File>);

impl Log {
    pub(super) fn create(path: &Path, elevated: bool) -> std::io::Result<Self> {
        let mut opts = File::options();
        opts.create(true).append(true);
        #[cfg(windows)]
        let file = if elevated {
            use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
            use windows::Win32::Storage::FileSystem::{
                FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_OPEN_REPARSE_POINT,
            };
            if path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "parent directory traversal in elevated log path",
                ));
            }
            if let Some(dir) = path.parent() {
                ensure_safe_parent_dirs(dir)?;
            }
            if ops::has_reparse_ancestor(path) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "reparse point rejected for elevated log",
                ));
            }
            if let Ok(meta) = std::fs::symlink_metadata(path)
                && (ops::is_link(&meta) || !meta.file_type().is_file())
            {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "elevated log target is not a regular file",
                ));
            }
            let file = opts
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT.0)
                .open(path)?;
            let meta = file.metadata()?;
            if meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT.0 != 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "elevated log handle resolved to a reparse point",
                ));
            }
            file
        } else {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            opts.open(path)?
        };
        #[cfg(not(windows))]
        let file = {
            let _ = elevated;
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            opts.open(path)?
        };
        Ok(Self(Mutex::new(file)))
    }

    pub(super) fn line(&self, text: &str) {
        if let Ok(mut f) = self.0.lock() {
            let _ = writeln!(f, "{text}");
        }
    }
}

pub(super) struct Reporter {
    pub(super) tx: Sender<Msg>,
    /// The window to repaint; `None` when running without one.
    pub(super) ctx: Option<egui::Context>,
    pub(super) log: Option<std::sync::Arc<Log>>,
    /// `INSTALL_STEPS` or `UNINSTALL_STEPS`, for the log.
    pub(super) labels: &'static [&'static str],
}

impl Reporter {
    fn send(&self, m: Msg) {
        if let Some(log) = &self.log {
            match &m {
                Msg::Step(i, s) => {
                    let state = match s {
                        StepState::Pending => None,
                        StepState::Running => Some("start"),
                        StepState::Done => Some("done"),
                        StepState::Skipped => Some("skipped"),
                        StepState::Failed => Some("failed"),
                    };
                    if let Some(state) = state {
                        log.line(&format!(
                            "[{state}] {}",
                            self.labels.get(*i).unwrap_or(&"?")
                        ));
                    }
                }
                Msg::Detail(d) if !d.is_empty() => log.line(&format!("  {d}")),
                Msg::Detail(_) => {}
                Msg::Finished(Ok(true)) => log.line("[result] success"),
                Msg::Finished(Ok(false)) => {
                    log.line("[result] success; files in use are removed at the next restart")
                }
                Msg::Finished(Err(e)) => log.line(&format!("[result] error: {e}")),
            }
        }
        let _ = self.tx.send(m);
        if let Some(ctx) = &self.ctx {
            ctx.request_repaint();
        }
    }

    /// Runs step `i` if `enabled`, reporting its state; returns its error.
    fn step(
        &self,
        i: usize,
        enabled: bool,
        f: impl FnOnce() -> ops::Result<()>,
    ) -> ops::Result<()> {
        if !enabled {
            self.send(Msg::Step(i, StepState::Skipped));
            return Ok(());
        }
        self.send(Msg::Step(i, StepState::Running));
        let r = f();
        if let (Err(e), Some(log)) = (&r, &self.log) {
            log.line(&format!("  {e}"));
        }
        self.send(Msg::Step(
            i,
            if r.is_ok() {
                StepState::Done
            } else {
                StepState::Failed
            },
        ));
        r
    }
}

pub(super) fn run_install(
    target: &Path,
    InstallOptions {
        keyboard,
        shortcut,
        model,
    }: InstallOptions,
    r: &Reporter,
) {
    let result = (|| -> ops::Result<bool> {
        r.step(0, true, || {
            r.send(Msg::Detail("変換コアを停止しています…".into()));
            ops::stop_core(target);
            r.send(Msg::Detail("展開しています…".into()));
            let files =
                payload::read().map_err(|e| format!("インストーラーが壊れています: {e}"))?;
            ops::copy_files(&files, target)?;
            ops::write_uninstaller(target)?;
            ops::allow_app_container_read(target);
            ops::stop_stale_core(target);
            Ok(())
        })?;
        r.step(1, true, || {
            ops::regsvr32(false, &target.join(r"x64\sweet_tsf.dll"), false)
        })?;
        r.step(2, true, || {
            ops::regsvr32(true, &target.join(r"x86\sweet_tsf.dll"), false)
        })?;
        r.step(3, keyboard, ops::add_to_language_list)?;
        r.step(4, shortcut, || ops::create_shortcut(target))?;
        r.step(5, true, || ops::register_uninstall(target))?;
        // The model is optional: report a failure but keep the install.
        let model_result = r.step(6, model, || {
            ops::download_model(target, ZENZ_MODEL, |l| r.send(Msg::Detail(l)))
        });
        if let Err(e) = model_result {
            return Err(format!(
                "Sweet IME はインストールできましたが、AI 変換モデルのダウンロードに失敗しました。\
                 設定アプリからもう一度お試しください。\n{e}"
            ));
        }
        Ok(true)
    })();
    r.send(Msg::Detail(String::new()));
    r.send(Msg::Finished(result));
}

pub(super) fn run_uninstall(target: &Path, remove_data: bool, r: &Reporter) {
    // The setup runs from the folder it removes. Release the self handle so
    // the uninstaller can rename its own exe out of the way.
    crate::payload::unlock_self();
    // Best effort: keep going so as much as possible is removed, then report
    // what could not be.
    let mut errors = Vec::new();
    let mut check = |result: ops::Result<()>| {
        if let Err(e) = result {
            errors.push(e);
        }
    };
    check(r.step(0, true, ops::remove_from_language_list));
    check(r.step(1, true, || {
        let a = ops::regsvr32(false, &target.join(r"x64\sweet_tsf.dll"), true);
        let b = ops::regsvr32(true, &target.join(r"x86\sweet_tsf.dll"), true);
        a.and(b)
    }));
    check(r.step(2, true, || {
        ops::remove_shortcut();
        if ops::has_shortcut() {
            Err("スタートメニューのショートカットを削除できませんでした".into())
        } else {
            Ok(())
        }
    }));
    check(r.step(3, true, ops::unregister_uninstall));
    let mut clean = true;
    check(r.step(4, true, || {
        ops::stop_core(target);
        clean = ops::remove_files(target);
        Ok(())
    }));
    check(r.step(5, remove_data, ops::remove_user_data));
    let result = if errors.is_empty() {
        Ok(clean)
    } else {
        Err(format!(
            "Sweet IME の一部を削除できませんでした。\n{}",
            errors.join("\n")
        ))
    };
    r.send(Msg::Finished(result));
}
