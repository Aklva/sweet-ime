//! C ABI over the Sweet IME engine, used by the fcitx5 addon (`cpp/`) and
//! the IBus engine (`../ibus`).
//!
//! One `SweetContext` per input context. The frontend feeds key events with
//! X keysyms, which are mapped to the Windows virtual-key codes the key map
//! uses, so `keymap.txt` is shared across platforms. After every call that
//! changes the state the frontend reads the snapshot (commit text, preedit,
//! candidate page) through the getters; returned strings stay valid until
//! the next call on the same context.
//!
//! Live conversion is refined by the neural reranker on a worker thread.
//! When a result is ready, the notify callback is called on the worker
//! thread; the frontend then calls `sweet_apply_live` on its main thread.

use std::ffi::{CString, c_void};
use std::path::PathBuf;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once, OnceLock};
use std::time::{Duration, Instant};

use sweet_core_client::{CoreChoice, CoreMode};
use sweet_engine::keymap::{Action, Chord, Keymap, ModifierTap, is_modifier_key};
use sweet_engine::live::LiveConversionWorker;
use sweet_engine::simeji;
use sweet_engine::{
    Conversion, Converter, ConverterApi, Dictionary, Key, ListKind, Session, SpanAttr,
    alpha_feedback, paths,
};

mod ffi;
mod keysym;

pub use ffi::*;

static LIVE: LiveConversionWorker = LiveConversionWorker::new();

pub const MOD_SHIFT: u32 = 1;
pub const MOD_CTRL: u32 = 2;
pub const MOD_ALT: u32 = 4;
pub const MOD_RELEASE: u32 = 8;
pub const MOD_SUPER: u32 = 16;

pub const RESULT_CONSUMED: u32 = 1;
/// The IME was switched on or off.
pub const RESULT_MODE_CHANGED: u32 = 2;

/// Keys an on-screen keyboard sends without a keysym (`sweet_process_special`).
pub const SPECIAL_KANA_VARIANT: u32 = 1;
pub const SPECIAL_HALF_SPACE: u32 = 2;

/// `sweet_keyboard_state` bits.
pub const STATE_COMPOSING: u32 = 1;
pub const STATE_CONVERTING: u32 = 2;
pub const STATE_CAN_UNDO: u32 = 4;

/// Where the system dictionary is looked up, first match wins.
fn dictionary_paths() -> Vec<PathBuf> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("SWEET_IME_DICT") {
        v.push(PathBuf::from(p));
    }
    if let Some(dir) = option_env!("SWEET_IME_DATADIR") {
        v.push(PathBuf::from(dir).join("system.dict"));
    }
    if let Some(d) = paths::data_dir() {
        v.push(d.join("system.dict"));
    }
    let dirs =
        std::env::var("XDG_DATA_DIRS").unwrap_or_else(|_| "/usr/local/share:/usr/share".into());
    for d in dirs.split(':').filter(|d| !d.is_empty()) {
        v.push(PathBuf::from(d).join("sweet-ime").join("system.dict"));
    }
    v
}

static CONV: OnceLock<Option<Box<dyn ConverterApi + Send + Sync>>> = OnceLock::new();

/// Frees what the loaded converter keeps only to speed up the next
/// conversion (the AI model's prompt state and scratch buffers). Does not
/// load the converter.
pub fn release_memory() {
    if let Some(Some(conv)) = CONV.get() {
        conv.release_memory();
    }
}

/// How long after an input context is deactivated, with no key typed in
/// any context, the converter's caches are freed. One process serves every
/// context, so moving between fields must not rebuild them each time.
const IDLE_RELEASE: Duration = Duration::from_secs(60);

static IDLE_DUE: Mutex<Option<Instant>> = Mutex::new(None);
static IDLE_WAKE: Condvar = Condvar::new();

/// Frees the converter's caches once no key has been typed for
/// [`IDLE_RELEASE`], on a background thread.
pub fn release_memory_when_idle() {
    static WORKER: Once = Once::new();
    *IDLE_DUE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now() + IDLE_RELEASE);
    WORKER.call_once(|| {
        let _ = std::thread::Builder::new()
            .name("sweet-idle-release".into())
            .spawn(idle_release_worker);
    });
    IDLE_WAKE.notify_one();
}

/// A key was typed: keep the caches.
pub fn note_input() {
    *IDLE_DUE.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn idle_release_worker() {
    let mut due = IDLE_DUE.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        due = match *due {
            None => IDLE_WAKE.wait(due).unwrap_or_else(|e| e.into_inner()),
            Some(at) => {
                let now = Instant::now();
                if now < at {
                    IDLE_WAKE
                        .wait_timeout(due, at - now)
                        .unwrap_or_else(|e| e.into_inner())
                        .0
                } else {
                    *due = None;
                    drop(due);
                    // Only try_lock inside: a conversion running now keeps
                    // what it holds.
                    release_memory();
                    IDLE_DUE.lock().unwrap_or_else(|e| e.into_inner())
                }
            }
        };
    }
}

fn remote_core_server_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("SWEET_IME_CORE_SERVER") {
        let path = PathBuf::from(path);
        return path.is_file().then_some(path);
    }
    let mut candidates = Vec::new();
    if let Some(dir) = option_env!("SWEET_IME_BINDIR") {
        candidates.push(PathBuf::from(dir).join("sweet-core-server"));
    }
    if let Some(dir) = option_env!("SWEET_IME_DATADIR")
        && let Some(prefix) = PathBuf::from(dir).parent().and_then(|p| p.parent())
    {
        candidates.push(prefix.join("bin").join("sweet-core-server"));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("sweet-core-server"));
        if let Some(prefix) = dir.parent() {
            candidates.push(prefix.join("bin").join("sweet-core-server"));
        }
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            candidates.push(dir.join("sweet-core-server"));
        }
    }
    candidates.into_iter().find(|p| p.is_file())
}

/// The converter shared by every input context in the process.
///
/// Uses a private out-of-process sandboxed `sweet-core-server --stdio` child
/// (Landlock + seccomp with all sockets denied on Linux) when available,
/// unless `SWEET_IME_CORE=inproc` (in-process) or `SWEET_IME_CORE=serve`
/// (shared per-user Unix socket) is set.
pub fn converter() -> Option<&'static (dyn ConverterApi + Send + Sync)> {
    CONV.get_or_init(|| {
        let dict = dictionary_paths().into_iter().find(|p| p.is_file());
        match CoreMode::from_env().connect(remote_core_server_path, dict) {
            CoreChoice::Server(remote) => {
                return Some(Box::new(remote) as Box<dyn ConverterApi + Send + Sync>);
            }
            CoreChoice::Unavailable => return None,
            CoreChoice::InProcess => {}
        }
        let conv = dictionary_paths()
            .into_iter()
            .find_map(|p| Dictionary::open(&p).ok())
            .map(Converter::new)?;
        let conv = paths::with_user_data(conv);
        let conv = match load_zenz() {
            Some(r) => conv.with_reranker(Box::new(r)),
            None => conv,
        };
        Some(Box::new(conv) as Box<dyn ConverterApi + Send + Sync>)
    })
    .as_deref()
}

/// Optional neural reranker (not bundled; see `get-zenz.sh`).
fn load_zenz() -> Option<sweet_zenz::ZenzReranker> {
    let mut v = Vec::new();
    if let Ok(p) = std::env::var("SWEET_IME_ZENZ") {
        v.push(PathBuf::from(p));
    }
    v.extend(paths::zenz_file());
    let cache = paths::zenz_cache_dir();
    v.into_iter()
        .find_map(|p| sweet_zenz::Zenz::load_with_cache(&p, cache.as_deref()).ok())
        .map(sweet_zenz::ZenzReranker::new)
}

type NotifyFn = extern "C" fn(*mut c_void);

struct Notify {
    f: NotifyFn,
    user: usize,
}

/// Shared with the live worker: the latest refined result and how to wake
/// the frontend.
#[derive(Default)]
struct LiveShared {
    /// Reading, left context, and refined surface of the latest result.
    result: Mutex<Option<(String, String, Conversion)>>,
    cloud: Mutex<Option<simeji::Response>>,
    notify: Mutex<Option<Notify>>,
}

#[derive(Default)]
struct Snapshot {
    commit: CString,
    /// Backs the pointer `sweet_undoable_commit` returns.
    undoable: CString,
    preedit: CString,
    /// The keys typed for the composition, when `show_typed_input` allows it.
    typed: CString,
    caret: u32,
    spans: Vec<(u32, u32, u32)>,
    candidates: Vec<CString>,
    cursor: i32,
    page_start: u32,
    total: u32,
    kind: u32,
}

static NEXT_WINDOW_ID: AtomicIsize = AtomicIsize::new(1);

pub struct SweetContext {
    // IBus uses the same C ABI and retains the standard bindings.
    desktop_keys: bool,
    window_id: isize,
    session: Session,
    keymap: Keymap,
    modifier_tap: ModifierTap,
    open: bool,
    settings: paths::SettingsWatch,
    live: Arc<LiveShared>,
    snap: Snapshot,
    /// The Alpha feedback consent in effect for the current composition,
    /// set when it starts in a field that may contribute.
    feedback: Option<alpha_feedback::Consent>,
    /// Whether the focused field is a password or otherwise private field,
    /// as the frontend judged from its capability flags.
    private_field: bool,
}

/// The frontend's view of a key event.
pub enum Input {
    Desktop(sweet_engine::session::skk::Input),
    Toggle(Option<bool>),
    Key(Key),
}

impl SweetContext {
    fn new() -> Self {
        let mut c = Self::bare();
        c.reload_settings();
        c
    }

    /// Built-in settings, no files read.
    fn bare() -> Self {
        Self {
            desktop_keys: false,
            window_id: NEXT_WINDOW_ID.fetch_add(1, Ordering::Relaxed),
            session: Session::new(),
            keymap: Keymap::default(),
            modifier_tap: ModifierTap::default(),
            open: true,
            settings: paths::SettingsWatch::default(),
            live: Arc::default(),
            snap: Snapshot::default(),
            feedback: None,
            private_field: false,
        }
    }

    fn reload_settings(&mut self) {
        self.settings.loaded();
        let o = paths::load_options();
        if let Some(c) = converter() {
            c.apply_options(&o);
        }
        self.session.options = o;
        self.session.private = o.private_fields && self.private_field;
        self.keymap = paths::load_keymap();
        paths::apply_romaji_table();
    }

    fn reload_settings_if_changed(&mut self) {
        if self.settings.changed(false) {
            self.reload_settings();
        }
    }

    /// Maps a key event to an IME action; `None` lets the application have it.
    pub fn translate(&self, sym: u32, unicode: u32, mods: u32) -> Option<Input> {
        let (ctrl, shift, alt) = (
            mods & MOD_CTRL != 0,
            mods & MOD_SHIFT != 0,
            mods & MOD_ALT != 0,
        );
        let vk = keysym::to_vk(sym).unwrap_or_default();
        if self.session.numpad_passes_through(vk) {
            return None;
        }
        let chord = Chord {
            vk,
            ctrl,
            shift,
            alt,
        };
        let action = if self.desktop_keys && self.open {
            use sweet_engine::session::skk;
            match self
                .session
                .desktop_input(&self.keymap, chord, || char::from_u32(unicode))?
            {
                skk::Input::Standard(action) => action,
                other => return Some(Input::Desktop(other)),
            }
        } else if let Some(action) = self.keymap.lookup_in(
            chord,
            self.session.is_active(),
            self.session.is_converting(),
        ) {
            action
        } else {
            if ctrl || alt {
                return None;
            }
            return Key::typed(char::from_u32(unicode)?, shift).map(Input::Key);
        };
        Some(match action {
            Action::ImeToggle => Input::Toggle(None),
            Action::ImeOn => Input::Toggle(Some(true)),
            Action::ImeOff => Input::Toggle(Some(false)),
            Action::Key(k) => Input::Key(k),
        })
    }

    fn allows(&self, key: Key) -> bool {
        if converter().is_none() || !self.open {
            return false;
        }
        self.session.is_active() || key.starts_composition()
    }

    fn process_key(&mut self, sym: u32, unicode: u32, mods: u32, allow_cloud: bool) -> u32 {
        let vk = keysym::to_vk(sym).unwrap_or_default();
        let release = mods & MOD_RELEASE != 0;
        let mods = mods & !MOD_RELEASE;
        let modifier = is_modifier_key(vk);
        let own = match vk {
            0xA0 | 0xA1 => MOD_SHIFT,
            0xA2 | 0xA3 => MOD_CTRL,
            0xA4 | 0xA5 => MOD_ALT,
            _ => 0,
        };
        let alone = mods & !own == 0;
        if release {
            if !self.modifier_tap.release(vk) || !alone {
                return 0;
            }
        } else {
            self.modifier_tap.press(vk, alone);
            if modifier || mods & MOD_SUPER != 0 {
                return 0;
            }
        }
        self.reload_settings_if_changed();
        let input = if release {
            self.translate(sym, 0, 0)
        } else {
            self.translate(sym, unicode, mods)
        };
        let key = match input {
            None => return 0,
            Some(Input::Toggle(t)) => {
                let new = t.unwrap_or(!self.open);
                if !new && self.session.is_active() {
                    self.session
                        .commit_all(converter().map(|c| c as &dyn sweet_engine::ConverterApi));
                }
                let changed = new != self.open;
                self.open = new;
                self.snapshot();
                return RESULT_CONSUMED | if changed { RESULT_MODE_CHANGED } else { 0 };
            }
            Some(Input::Desktop(input)) => {
                let Some(conv) = converter() else { return 0 };
                let old = self.session.alphabet();
                self.session.handle_desktop(conv, input);
                self.snapshot();
                self.request_live_refinement(conv);
                return RESULT_CONSUMED
                    | if old != self.session.alphabet() {
                        RESULT_MODE_CHANGED
                    } else {
                        0
                    };
            }
            Some(Input::Key(k)) => k,
        };
        self.handle_key(key, allow_cloud)
    }

    /// A key from an on-screen keyboard that has no keysym.
    fn process_special(&mut self, kind: u32, allow_cloud: bool) -> u32 {
        self.modifier_tap = ModifierTap::default();
        self.reload_settings_if_changed();
        let key = match kind {
            SPECIAL_KANA_VARIANT => Key::KanaVariant,
            SPECIAL_HALF_SPACE => Key::HalfSpace,
            _ => return 0,
        };
        self.handle_key(key, allow_cloud)
    }

    fn handle_key(&mut self, key: Key, allow_cloud: bool) -> u32 {
        if !self.allows(key) {
            return 0;
        }
        let cloud_reading = allow_cloud
            .then(|| self.session.simeji_conversion_reading(key))
            .flatten();
        let Some(conv) = converter() else { return 0 };
        if !self.session.handle(conv, key) {
            return 0;
        }
        if let Some(reading) = cloud_reading {
            let shared = Arc::downgrade(&self.live);
            self.session.request_simeji(reading, move |response| {
                if let Some(shared) = shared.upgrade() {
                    let mut latest = shared.cloud.lock().unwrap_or_else(|e| e.into_inner());
                    if latest.as_ref().is_none_or(|item| item.id < response.id) {
                        *latest = Some(response);
                    }
                    drop(latest);
                    shared.notify_ready();
                }
            });
        }
        self.snapshot();
        self.request_live_refinement(conv);
        RESULT_CONSUMED
    }

    fn request_live_refinement(&self, conv: &'static (dyn ConverterApi + Send + Sync)) {
        if !conv.has_reranker() {
            return;
        }
        let Some((reading, left_context)) = self.session.live_request() else {
            return;
        };
        let shared = Arc::downgrade(&self.live);
        let debounce =
            std::time::Duration::from_millis(self.session.options.live_debounce_ms.into());
        // Keep the left context with the result, so a late result from an
        // earlier composition with the same reading is not applied after the
        // cursor moved.
        let requested_context = left_context.clone();
        LIVE.submit_for_window(
            self.window_id,
            conv,
            reading,
            left_context,
            debounce,
            move |reading, refinement| {
                let Some(shared) = shared.upgrade() else {
                    return;
                };
                *shared.result.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some((reading, requested_context, refinement));
                shared.notify_ready();
            },
        );
    }

    fn apply_live(&mut self, allow_cloud: bool) -> bool {
        let mut changed = false;
        let cloud = self
            .live
            .cloud
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if !allow_cloud {
            self.session.cancel_simeji();
        }
        if let (Some(response), Some(conv)) = (cloud, converter())
            && self.session.apply_simeji(conv, response)
        {
            changed = true;
        }
        let r = self
            .live
            .result
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some((reading, left_context, refinement)) = r
            && self
                .session
                .apply_live_for(&reading, &left_context, &refinement)
        {
            changed = true;
        }
        if changed {
            self.snapshot();
        }
        changed
    }

    /// Whether the focused field may contribute Alpha feedback, as the
    /// frontend judged from its capability flags. The consent file is read
    /// when a composition starts; a field that stops qualifying mid-way (its
    /// flags changed) drops the composition from collection.
    fn set_feedback_field(&mut self, eligible: bool) {
        if !self.session.is_active() {
            let consent = alpha_feedback::consent();
            if consent.is_some() {
                alpha_feedback::note_field(if eligible {
                    "対象"
                } else {
                    "対象外(パスワード・機密・メールアドレス・URL・氏名などの入力欄)"
                });
            }
            self.feedback = consent.filter(|_| eligible);
        } else if !eligible {
            self.feedback = None;
        }
        self.session.capture_feedback = self.feedback.is_some();
    }

    /// Marks a password or otherwise private field. The session does not
    /// learn from it while `private_fields` is on, and it never shows the
    /// typed keys or takes a commit back.
    fn set_private(&mut self, private: bool) {
        self.private_field = private;
        self.session.private = self.session.options.private_fields && private;
    }

    /// Whether the candidate window may show the keys typed for the reading.
    fn shows_typed_input(&self) -> bool {
        self.session.options.show_typed_input && !self.private_field
    }

    /// The commit that `undo_commit` would take back. The frontend checks
    /// that the document still has it before the caret. Nothing typed in a
    /// password or other private field can be taken back.
    fn undoable_commit(&self) -> Option<&str> {
        (self.open && !self.private_field && !self.session.options.private_mode)
            .then(|| self.session.undoable_commit())
            .flatten()
    }

    /// Takes the last commit back into the reading after the frontend has
    /// verified the committed text is still before the caret.
    fn undo_commit(&mut self) -> bool {
        self.take_back(Key::UndoCommit)
    }

    /// Whether Backspace should take back the last commit and delete its
    /// last key (とーkん typed as to-kn): see `Session::backspace_reopens`.
    fn backspace_reopens(&self) -> bool {
        // A key binding for Backspace keeps its action.
        let plain = matches!(
            self.translate(0xff08, 0x08, 0),
            None | Some(Input::Key(Key::Backspace))
        );
        !self.session.alphabet()
            && plain
            && self.undoable_commit().is_some()
            && self.session.backspace_reopens()
    }

    /// Backspace on such a commit, after the frontend has verified it.
    fn reopen_commit(&mut self) -> bool {
        self.backspace_reopens() && self.take_back(Key::ReopenCommit)
    }

    fn take_back(&mut self, key: Key) -> bool {
        let Some(conv) = converter() else {
            return false;
        };
        if self.undoable_commit().is_none() || !self.session.handle(conv, key) {
            return false;
        }
        // The frontend already owns the text to delete.
        self.session.take_undo();
        self.snapshot();
        true
    }

    fn keyboard_state(&self) -> u32 {
        let mut state = 0;
        if self.session.is_active() {
            state |= STATE_COMPOSING;
        }
        if self.session.is_converting() {
            state |= STATE_CONVERTING;
        }
        if self.undoable_commit().is_some() {
            state |= STATE_CAN_UNDO;
        }
        state
    }

    /// Turns the private mode setting on or off from the status area menu.
    /// Returns whether the setting was saved; when it was not, private mode
    /// still applies to this input context.
    fn set_private_mode(&mut self, on: bool) -> bool {
        let saved = paths::save_private_mode(on).is_ok();
        self.reload_settings();
        if !saved {
            self.session.options.private_mode = on;
            if let Some(c) = converter() {
                c.apply_options(&self.session.options);
            }
        }
        saved
    }

    /// Queues the conversion just committed, if its composition qualified and
    /// the consent has not changed since it started.
    fn report_feedback(&mut self, commit: &str) {
        let Some(consent) = self.feedback.take() else {
            return;
        };
        if alpha_feedback::consent().as_ref() != Some(&consent) {
            self.session.capture_feedback = false;
            alpha_feedback::note_skip("入力を始めた後に同意が変わったため記録しませんでした");
            return;
        }
        // `conversion_feedback` reads the capture flag, so clear it only after
        // the eligible commit has been extracted.
        if let Some((reading, text, original)) = self.session.conversion_feedback(commit) {
            alpha_feedback::enqueue(consent, reading, text, original);
        } else {
            alpha_feedback::note_skip(
                "変換を伴わない確定(ひらがなのまま・予測候補など)のため記録しませんでした",
            );
        }
        self.session.capture_feedback = false;
    }

    /// Captures the session state for the getters (takes the commit text).
    fn snapshot(&mut self) {
        let cs = |s: &str| {
            if !s.as_bytes().contains(&0) {
                CString::new(s).unwrap_or_default()
            } else {
                CString::new(s.replace('\0', "")).unwrap_or_default()
            }
        };
        let commit = self.session.take_commit();
        if !commit.is_empty() {
            self.report_feedback(&commit);
        }
        let typed = if self.shows_typed_input() && self.session.is_active() {
            cs(&self.session.typed_input_display())
        } else {
            CString::default()
        };
        let s = &mut self.snap;
        s.commit = cs(&commit);
        let p = self.session.preedit();
        let map_offset = |off: usize| -> u32 {
            let clamped = off.min(p.text.len());
            if !p.text.as_bytes().contains(&0) {
                clamped as u32
            } else {
                p.text.as_bytes()[..clamped]
                    .iter()
                    .filter(|&&b| b != 0)
                    .count() as u32
            }
        };
        s.preedit = cs(&p.text);
        s.typed = typed;
        s.caret = map_offset(p.caret);
        s.spans.clear();
        s.spans.extend(p.spans.iter().map(|&(a, b, attr)| {
            let attr = match attr {
                SpanAttr::Input => 0,
                SpanAttr::Converted => 1,
                SpanAttr::Focused => 2,
            };
            let start = map_offset(a);
            let end = map_offset(b).max(start);
            (start, end, attr)
        }));
        s.candidates.clear();
        s.cursor = -1;
        s.page_start = 0;
        s.total = 0;
        s.kind = 0;
        if let Some(list) = self.session.candidate_list() {
            let start = list.page_start();
            s.candidates.extend(list.page().iter().map(|t| cs(t)));
            s.page_start = start as u32;
            s.total = list.items.len() as u32;
            match list.kind {
                ListKind::Conversion => s.cursor = (list.selected - start) as i32,
                ListKind::Suggestion => s.kind = 1,
            }
        }
    }
}

impl LiveShared {
    fn notify_ready(&self) {
        // Keep the callback alive while context destruction waits on the lock.
        let n = self.notify.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(n) = n.as_ref() {
            (n.f)(n.user as *mut c_void);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typing_cancels_the_idle_release() {
        release_memory_when_idle();
        let due = *IDLE_DUE.lock().unwrap();
        assert!(due.is_some_and(|at| at > Instant::now() + IDLE_RELEASE / 2));
        note_input();
        assert!(IDLE_DUE.lock().unwrap().is_none());
    }

    /// Points the shared converter and the settings at a temporary directory.
    /// The converter opens the user's files and may rewrite them, so it must
    /// stay off the real settings directory whichever test creates it first.
    fn use_test_dirs() -> Option<&'static str> {
        let dict = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
        let home =
            std::env::temp_dir().join(format!("sweet-ime-fcitx5-test-{}", std::process::id()));
        unsafe {
            std::env::set_var("SWEET_IME_DICT", dict);
            // macOS keeps the settings under HOME.
            std::env::set_var("HOME", &home);
            std::env::set_var("XDG_CONFIG_HOME", &home);
            std::env::set_var("XDG_DATA_HOME", &home);
            std::env::set_var("APPDATA", &home);
            std::env::set_var("LOCALAPPDATA", &home);
        }
        std::path::Path::new(dict).exists().then_some(dict)
    }

    #[test]
    fn mode_indicator_can_be_hidden() {
        unsafe {
            let p = Box::into_raw(Box::new(SweetContext::bare()));
            (*p).settings.loaded();
            assert!(sweet_mode_indicator(p));
            (*p).session.options.mode_indicator = false;
            assert!(!sweet_mode_indicator(p));
            sweet_context_free(p);
        }
    }

    #[test]
    fn private_mode_is_saved_from_the_menu() {
        use_test_dirs();
        let mut c = SweetContext::bare();
        assert!(c.set_private_mode(true));
        assert!(c.session.options.private_mode);
        assert!(paths::load_options().private_mode);
        assert!(c.set_private_mode(false));
        assert!(!c.session.options.private_mode);
        assert!(!paths::load_options().private_mode);
    }

    #[test]
    fn private_mode_keeps_a_settings_file_it_cannot_read() {
        use_test_dirs();
        let config = paths::config_file().unwrap();
        std::fs::create_dir_all(config.parent().unwrap()).unwrap();
        let unreadable = b"neural = off\n\xff\n";
        std::fs::write(&config, unreadable).unwrap();
        let mut c = SweetContext::bare();
        // Not saved, but this context still uses private mode.
        assert!(!c.set_private_mode(true));
        assert!(c.session.options.private_mode);
        assert_eq!(std::fs::read(&config).unwrap(), unreadable);
        std::fs::remove_file(&config).unwrap();
    }

    #[test]
    fn keysyms_go_through_the_keymap() {
        let c = SweetContext::bare();
        // Zenkaku_Hankaku toggles, Henkan turns on (built-in layout).
        assert!(matches!(
            c.translate(0xff2a, 0, 0),
            Some(Input::Toggle(None))
        ));
        assert!(matches!(
            c.translate(0xff23, 0, 0),
            Some(Input::Toggle(Some(true)))
        ));
        assert!(matches!(
            c.translate(0x60, 0x60, MOD_ALT),
            Some(Input::Toggle(None))
        ));
        assert!(matches!(
            c.translate(0xff0d, 0x0d, 0),
            Some(Input::Key(Key::Enter))
        ));
        assert!(matches!(
            c.translate(0x61, 0x61, 0),
            Some(Input::Key(Key::Char('a')))
        ));
        assert!(matches!(
            c.translate(0x41, 0x41, MOD_SHIFT),
            Some(Input::Key(Key::ShiftedLetter('A')))
        ));
        assert!(matches!(
            c.translate(0x2d, 0x2d, 0),
            Some(Input::Key(Key::Char('-')))
        ));
        assert!(c.translate(0x61, 0x61, MOD_CTRL).is_none());
        assert!(matches!(
            c.translate(0xffc4, 0, 0),
            Some(Input::Key(Key::ToKatakana))
        ));
    }

    #[test]
    fn ctrl_backspace_uses_refined_segments_without_a_repaint() {
        if use_test_dirs().is_none() {
            return;
        }
        let mut c = SweetContext::new();
        c.session.options.live_conversion = true;
        c.session.options.neural = false;
        for ch in "kyouhatenki".chars() {
            c.process_key(ch as u32, ch as u32, 0, false);
        }
        let (reading, left) = c.session.live_request().unwrap();
        let result = converter()
            .unwrap()
            .convert(&reading, &[reading.len()], 1)
            .pop()
            .unwrap();
        assert_eq!(result.segments.len(), 1);
        assert_eq!(result.surface(), c.session.preedit().text);
        *c.live.result.lock().unwrap() = Some((reading, left, result));
        assert!(!unsafe { sweet_apply_live(&mut c, false) });
        assert_eq!(
            unsafe { sweet_process_key(&mut c, 0xff08, 8, MOD_CTRL, false) },
            RESULT_CONSUMED
        );
        assert_eq!(c.snap.preedit.to_str().unwrap(), "");
        assert_eq!(c.snap.commit.to_str().unwrap(), "");
    }

    #[test]
    fn ctrl_backspace_removes_the_last_segment_before_typing() {
        if use_test_dirs().is_none() {
            return;
        }
        for (input, remaining) in [("kisha", ""), ("kyouhatenki", "今日は")] {
            let mut c = SweetContext::new();
            c.session.options.live_conversion = false;
            c.session.options.suggestions = false;
            for ch in input.chars() {
                c.process_key(ch as u32, ch as u32, 0, false);
            }
            assert_eq!(c.process_key(0x20, 0x20, 0, false), RESULT_CONSUMED);
            assert!(c.session.is_converting());
            assert_eq!(c.process_key(0xff08, 8, MOD_CTRL, false), RESULT_CONSUMED);
            assert_eq!(c.snap.preedit.to_str().unwrap(), remaining);
            assert_eq!(c.snap.commit.to_str().unwrap(), "");
            assert_eq!(c.process_key(0x61, 0x61, 0, false), RESULT_CONSUMED);
            assert_eq!(c.snap.commit.to_str().unwrap(), remaining);
            assert_eq!(c.snap.preedit.to_str().unwrap(), "あ");
        }
    }

    #[test]
    fn shift_tab_returns_to_the_previous_candidate() {
        if use_test_dirs().is_none() {
            return;
        }
        let mut c = SweetContext::new();
        c.session.options.live_conversion = false;
        c.session.options.suggestions = false;
        for ch in "kisha".chars() {
            c.process_key(ch as u32, ch as u32, 0, false);
        }
        assert_eq!(c.process_key(0x20, 0x20, 0, false), RESULT_CONSUMED);
        let first = c.snap.preedit.to_str().unwrap().to_owned();
        assert_eq!(c.process_key(0xff09, 9, 0, false), RESULT_CONSUMED);
        assert_ne!(c.snap.preedit.to_str().unwrap(), first);
        // X11 and Wayland send ISO_Left_Tab for Shift+Tab.
        assert_eq!(c.process_key(0xfe20, 0, MOD_SHIFT, false), RESULT_CONSUMED);
        assert_eq!(c.snap.preedit.to_str().unwrap(), first);
    }

    #[test]
    fn on_screen_keyboard_keys_and_undo() {
        if use_test_dirs().is_none() {
            return;
        }
        let mut c = SweetContext::new();
        c.session.options.live_conversion = false;
        c.session.options.suggestions = false;
        c.session.options.undo_commit = true;
        assert_eq!(c.keyboard_state(), 0);
        // Half-width space outside a composition.
        assert_eq!(
            c.process_special(SPECIAL_HALF_SPACE, false),
            RESULT_CONSUMED
        );
        assert_eq!(c.snap.commit.to_str().unwrap(), " ");
        // 小゛゜ turns か into が.
        for ch in "ka".chars() {
            c.process_key(ch as u32, ch as u32, 0, false);
        }
        assert_eq!(c.keyboard_state(), STATE_COMPOSING);
        assert_eq!(
            c.process_special(SPECIAL_KANA_VARIANT, false),
            RESULT_CONSUMED
        );
        assert_eq!(c.snap.preedit.to_str().unwrap(), "が");
        assert_eq!(c.process_key(0x20, 0x20, 0, false), RESULT_CONSUMED);
        assert_eq!(c.keyboard_state() & STATE_CONVERTING, STATE_CONVERTING);
        assert_eq!(c.process_key(0xff0d, 0x0d, 0, false), RESULT_CONSUMED);
        let committed = c.snap.commit.to_str().unwrap().to_owned();
        assert!(!committed.is_empty());
        // The commit can be taken back, but not from a private field.
        assert_eq!(c.keyboard_state(), STATE_CAN_UNDO);
        assert_eq!(c.undoable_commit(), Some(committed.as_str()));
        c.set_private(true);
        assert_eq!(c.keyboard_state(), 0);
        assert!(!c.undo_commit());
        c.set_private(false);
        assert!(c.undo_commit());
        assert_eq!(c.snap.commit.to_str().unwrap(), "");
        assert_eq!(c.snap.preedit.to_str().unwrap(), "が");
        assert_eq!(c.keyboard_state(), STATE_COMPOSING);
        assert_eq!(c.process_special(99, false), 0);
    }

    #[test]
    fn backspace_reopens_a_commit_with_letters_left() {
        if use_test_dirs().is_none() {
            return;
        }
        let mut c = SweetContext::new();
        c.session.options.live_conversion = false;
        c.session.options.suggestions = false;
        c.session.options.undo_commit = true;
        for ch in "to-kn".chars() {
            c.process_key(ch as u32, ch as u32, 0, false);
        }
        assert_eq!(c.process_key(0xff0d, 0x0d, 0, false), RESULT_CONSUMED);
        assert_eq!(c.snap.commit.to_str().unwrap(), "とーkん");
        assert!(c.backspace_reopens());
        assert!(c.reopen_commit());
        assert_eq!(c.snap.preedit.to_str().unwrap(), "とーk");
        c.process_key('u' as u32, 'u' as u32, 0, false);
        assert_eq!(c.snap.preedit.to_str().unwrap(), "とーく");
        // An ordinary commit leaves Backspace to the application.
        c.process_key(0xff0d, 0x0d, 0, false);
        assert!(!c.backspace_reopens());
        assert!(!c.reopen_commit());
    }

    #[test]
    fn private_fields_setting_controls_learning_only() {
        let mut c = SweetContext::bare();
        c.set_private(true);
        assert!(c.session.private);
        c.session.options.private_fields = false;
        c.set_private(true);
        // Learning follows the setting; the field itself stays private.
        assert!(!c.session.private);
        assert!(c.private_field);
        c.session.options.show_typed_input = true;
        assert!(!c.shows_typed_input());
        c.set_private(false);
        assert!(c.shows_typed_input());
    }

    #[test]
    fn typed_input_shows_the_keys_outside_private_fields() {
        if use_test_dirs().is_none() {
            return;
        }
        let mut c = SweetContext::new();
        c.session.options.live_conversion = false;
        c.session.options.suggestions = false;
        for ch in "kana".chars() {
            c.process_key(ch as u32, ch as u32, 0, false);
        }
        assert_eq!(c.snap.typed.to_str().unwrap(), "");
        c.session.options.show_typed_input = true;
        c.process_key('n' as u32, 'n' as u32, 0, false);
        assert_eq!(c.snap.typed.to_str().unwrap(), "kanan");
        c.set_private(true);
        c.process_key('o' as u32, 'o' as u32, 0, false);
        assert_eq!(c.snap.typed.to_str().unwrap(), "");
        c.set_private(false);
        c.process_key(0xff0d, 0x0d, 0, false);
        assert_eq!(c.snap.typed.to_str().unwrap(), "");
    }

    #[test]
    fn desktop_keys_are_opt_in_and_preserve_activation() {
        if use_test_dirs().is_none() {
            return;
        }
        let mut c = SweetContext::new();
        let send =
            |c: &mut SweetContext, ch: char, mods| c.process_key(ch as u32, ch as u32, mods, false);
        assert!(matches!(
            c.translate(108, 108, 0),
            Some(Input::Key(Key::Char('l')))
        ));
        unsafe { sweet_activate_desktop(&mut c, false) };
        for mods in [MOD_ALT, MOD_SUPER, MOD_RELEASE] {
            assert_eq!(send(&mut c, 'l', mods), 0);
        }
        for ch in ['g', 'j'] {
            assert_eq!(send(&mut c, ch, MOD_CTRL | MOD_SHIFT), 0);
        }
        c.open = false;
        assert_eq!(send(&mut c, 'l', 0), 0);
        assert_eq!(send(&mut c, 'j', MOD_CTRL), 0);
        c.open = true;
        let changed = RESULT_CONSUMED | RESULT_MODE_CHANGED;
        for private in [true, false] {
            c.set_private(private);
            assert_eq!(send(&mut c, 'j', MOD_CTRL), RESULT_CONSUMED);
            assert_eq!(send(&mut c, 'l', 0), changed);
            assert!(c.open && c.session.alphabet());
            for ch in "hello worldql".chars() {
                assert_eq!(send(&mut c, ch, 0), 0);
            }
            assert_eq!(send(&mut c, 'j', MOD_CTRL), changed);
            assert!(c.open && !c.session.alphabet());
        }
        c.session.options.live_conversion = false;
        for ch in "watashihalLinux".chars() {
            let mods = if ch.is_ascii_uppercase() {
                MOD_SHIFT
            } else {
                0
            };
            assert_ne!(send(&mut c, ch, mods) & RESULT_CONSUMED, 0);
            assert!(c.snap.commit.is_empty());
        }
        assert_eq!(send(&mut c, 'j', MOD_CTRL), changed);
        for ch in "wotsukau".chars() {
            assert_eq!(send(&mut c, ch, 0), RESULT_CONSUMED);
        }
        assert_eq!(c.process_key(0xff0d, 13, 0, false), RESULT_CONSUMED);
        assert_eq!(c.snap.commit.to_str().unwrap(), "わたしはLinuxをつかう");
        assert!(c.snap.preedit.is_empty());
    }

    #[test]
    fn types_and_commits_with_the_dictionary() {
        if use_test_dirs().is_none() {
            return;
        }
        let mut c = SweetContext::new();
        c.session.options.live_conversion = false;
        c.session.options.suggestions = false;
        for ch in "kana".chars() {
            assert_eq!(
                c.process_key(ch as u32, ch as u32, 0, false),
                RESULT_CONSUMED
            );
        }
        assert_eq!(c.snap.preedit.to_str().unwrap(), "かな");
        assert_eq!(c.process_key(0xff0d, 0x0d, 0, false), RESULT_CONSUMED);
        assert_eq!(c.snap.commit.to_str().unwrap(), "かな");
        assert_eq!(c.snap.preedit.to_str().unwrap(), "");
        // Off: keys pass through.
        assert_eq!(
            c.process_key(0xff2a, 0, 0, false),
            RESULT_CONSUMED | RESULT_MODE_CHANGED
        );
        assert_eq!(c.process_key('a' as u32, 'a' as u32, 0, false), 0);
    }
}
