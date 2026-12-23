//! Status of the out-of-process conversion core.
//!
//! The probe runs on its own thread: a stalled core must not freeze the
//! settings window.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use sweet_core_ipc::{Client, Endpoint, Request, Response};
use sweet_ui::card_frame;
use sweet_ui::eframe::egui::{self, RichText};

/// How often the card asks whether the core answers.
const PROBE_INTERVAL: Duration = Duration::from_secs(2);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Remote,
    AppContainer,
}

#[derive(Clone)]
struct Status {
    version: String,
    reranker: bool,
}

#[derive(Default)]
pub struct CoreStatus {
    checked_at: Option<Instant>,
    probing: Arc<AtomicBool>,
    status: Arc<Mutex<Option<Status>>>,
}

impl CoreStatus {
    pub fn show(&mut self, ui: &mut egui::Ui) {
        let Some((mode, path)) = environment() else {
            return;
        };
        self.refresh(&path, ui.ctx());
        let status = self
            .status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        // The status goes under the description, not beside it: a card's
        // control column does not wrap, so long status lines pushed the
        // page past the sidebar in a narrow window.
        card_frame(ui).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.spacing_mut().item_spacing.y = sweet_ui::metrics::XS;
            ui.label(RichText::new("変換コア").size(15.5));
            ui.label(RichText::new(description(mode)).small().weak());
            ui.add_space(sweet_ui::metrics::XS);
            ui.label(status_text(mode, status.as_ref()));
        });
        if status.is_none()
            && let Some(log) = core_log()
        {
            ui.label(
                RichText::new(format!(
                    "起動しないときは {} を確認してください。",
                    log.display()
                ))
                .small()
                .weak(),
            );
        }
    }

    fn refresh(&mut self, path: &Path, ctx: &egui::Context) {
        struct ProbeGuard(Arc<AtomicBool>);
        impl Drop for ProbeGuard {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }

        let now = Instant::now();
        if self.probing.load(Ordering::Acquire) {
            ctx.request_repaint_after(Duration::from_millis(250));
            return;
        }
        if let Some(at) = self.checked_at {
            let elapsed = now.duration_since(at);
            if elapsed < PROBE_INTERVAL {
                ctx.request_repaint_after(PROBE_INTERVAL.saturating_sub(elapsed));
                return;
            }
        }
        if self
            .probing
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            ctx.request_repaint_after(Duration::from_millis(250));
            return;
        }
        self.checked_at = Some(now);
        let status = Arc::clone(&self.status);
        let probing = Arc::clone(&self.probing);
        let path = path.to_path_buf();
        let thread_ctx = ctx.clone();
        std::thread::spawn(move || {
            let _guard = ProbeGuard(probing);
            let found = probe(&path);
            *status.lock().unwrap_or_else(|e| e.into_inner()) = found;
            thread_ctx.request_repaint();
        });
        ctx.request_repaint_after(PROBE_INTERVAL);
    }
}

fn status_text(mode: Mode, status: Option<&Status>) -> String {
    match status {
        Some(status) if status.reranker => format!(
            "実行中です (バージョン {})。AI 変換も有効です。",
            status.version
        ),
        Some(status) => format!("実行中です (バージョン {})。", status.version),
        None if mode == Mode::AppContainer => {
            "停止しています。入力時に自動で起動します。AppContainer 隔離モードでは、ログイン時にブローカーが起動します。"
                .to_owned()
        }
        None => "停止しています。入力時に自動で起動します。".to_owned(),
    }
}

fn description(mode: Mode) -> &'static str {
    match mode {
        Mode::Remote => {
            "IME の辞書と AI モデルを別のプロセスで動かします。ログイン時に起動し、更新後は自動で入れ替わります。"
        }
        Mode::AppContainer => {
            "AppContainer サンドボックス内で変換コアを隔離して動かします（ブローカー経由）。"
        }
    }
}

/// The mode from `core-mode.txt` (or the development override) and the
/// matching executable next to the settings app or in the install root.
fn environment() -> Option<(Mode, PathBuf)> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let mut files = vec![dir.join("core-mode.txt")];
    if let Some(root) = dir.parent() {
        files.push(root.join("core-mode.txt"));
    }
    let text = std::env::var("SWEET_IME_CORE").ok().or_else(|| {
        files
            .into_iter()
            .find_map(|path| std::fs::read_to_string(path).ok())
    })?;
    let trimmed = text.trim();
    let mode = if trimmed.eq_ignore_ascii_case("wai") {
        Mode::AppContainer
    } else if trimmed.eq_ignore_ascii_case("remote") {
        Mode::Remote
    } else {
        return None;
    };
    let name = if mode == Mode::AppContainer {
        "sweet-core-broker.exe"
    } else {
        "sweet-core-server.exe"
    };
    let mut candidates = vec![dir.join(name)];
    if let Some(root) = dir.parent() {
        candidates.push(root.join(name));
    }
    let path = candidates.into_iter().find(|path| path.is_file())?;
    Some((mode, path))
}

fn probe(path: &Path) -> Option<Status> {
    let token = sweet_core_ipc::default_token()?;
    let endpoint = Endpoint {
        token,
        server: path.to_path_buf(),
    };
    let mut client = Client::connect(&endpoint).ok()?;
    match client.call(&Request::Hello).ok()? {
        Response::Status {
            reranker, version, ..
        } => Some(Status { version, reranker }),
        _ => None,
    }
}

fn core_log() -> Option<PathBuf> {
    sweet_engine::paths::data_dir()
        .map(|dir| dir.join("core-server.log"))
        .filter(|path| path.exists())
}
