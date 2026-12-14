//! InputMethodKit bridge. The controller owns a context and calls it on the
//! main thread. Only the shared engine's live conversion runs in the worker.

use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::json;
use sweet_core_client::{CoreChoice, CoreMode};
use sweet_engine::keymap::{Action, Chord, Keymap, ModifierTap};
use sweet_engine::live::LiveConversionWorker;
use sweet_engine::simeji;
use sweet_engine::{
    CandidateList, Conversion, Converter, ConverterApi, Dictionary, Key, ListKind, Options,
    Session, SpanAttr, paths,
};

static CONVERTER: OnceLock<Box<dyn ConverterApi + Send + Sync>> = OnceLock::new();
static LIVE: LiveConversionWorker = LiveConversionWorker::new();

struct CachedSettings {
    watch: paths::SettingsWatch,
    options: Options,
    keymap: Keymap,
}

static SETTINGS_CACHE: OnceLock<Mutex<Option<CachedSettings>>> = OnceLock::new();

fn load_cached_settings(
    converter: &(dyn ConverterApi + Send + Sync),
    force: bool,
) -> (Options, Keymap) {
    let cache = SETTINGS_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(entry) = guard.as_mut()
        && !entry.watch.changed(force)
    {
        return (entry.options, entry.keymap.clone());
    }
    let watch = match guard.take() {
        // `changed` noted the files as they are now.
        Some(entry) => entry.watch,
        None => {
            let mut watch = paths::SettingsWatch::default();
            watch.loaded();
            watch
        }
    };
    let options = paths::load_options();
    converter.apply_options(&options);
    let keymap = paths::load_keymap();
    paths::apply_romaji_table();
    *guard = Some(CachedSettings {
        watch,
        options,
        keymap: keymap.clone(),
    });
    (options, keymap)
}

/// Saves the private mode setting and applies it to every context in this
/// process. Returns whether it was saved; when it was not, private mode still
/// applies until the input method restarts or the settings change.
fn save_private_mode(converter: &(dyn ConverterApi + Send + Sync), on: bool) -> bool {
    let saved = paths::save_private_mode(on).is_ok();
    let cache = SETTINGS_CACHE.get_or_init(|| Mutex::new(None));
    // Read every setting again, as the next check would.
    *cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
    load_cached_settings(converter, true);
    if !saved {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = guard.as_mut() {
            entry.options.private_mode = on;
            converter.apply_options(&entry.options);
        }
    }
    saved
}

type NotifyFn = extern "C" fn(*mut c_void);

#[derive(Clone, Copy)]
struct Notify {
    callback: NotifyFn,
    user: usize,
}

fn fire_notify(notify: &Mutex<Option<Notify>>) {
    let guard = notify.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(n) = *guard {
        (n.callback)(n.user as *mut c_void);
    }
}

static NEXT_WINDOW_ID: AtomicIsize = AtomicIsize::new(1);

pub struct Context {
    window_id: isize,
    converter: &'static (dyn ConverterApi + Send + Sync),
    session: Session,
    keymap: Keymap,
    modifier_tap: ModifierTap,
    enabled: bool,
    live: Option<Receiver<(String, String, Conversion)>>,
    cloud: Option<Receiver<simeji::Response>>,
    notify: Arc<Mutex<Option<Notify>>>,
    snapshot: CString,
}

impl Drop for Context {
    fn drop(&mut self) {
        *self.notify.lock().unwrap_or_else(|e| e.into_inner()) = None;
        LIVE.cancel_window(self.window_id);
    }
}

impl Context {
    fn reload(&mut self) {
        self.modifier_tap = ModifierTap::default();
        let (options, keymap) = load_cached_settings(self.converter, true);
        self.session.options = options;
        self.keymap = keymap;
    }

    /// The input menu chose ローマ字 (enabled) or 直接入力. Turning the IME
    /// off commits the composition, as the toggle key does.
    fn set_enabled(&mut self, enabled: bool) {
        if !enabled && self.enabled {
            self.finish(true);
        }
        self.enabled = enabled;
    }

    fn set_private_mode(&mut self, on: bool) -> bool {
        let saved = save_private_mode(self.converter, on);
        self.reload();
        saved
    }

    fn handle(&mut self, vk: u16, character: u32, modifiers: u8) -> bool {
        if self.enabled && self.session.numpad_passes_through(vk) {
            return false;
        }
        let chord = Chord {
            vk,
            shift: modifiers & 1 != 0,
            ctrl: modifiers & 2 != 0,
            alt: modifiers & 4 != 0,
        };
        let action = self.keymap.lookup_in(
            chord,
            self.session.is_active(),
            self.session.is_converting(),
        );
        let key = match action {
            Some(Action::ImeOn) => {
                self.enabled = true;
                return true;
            }
            Some(Action::ImeToggle | Action::ImeOff) => {
                self.enabled = action == Some(Action::ImeToggle) && !self.enabled;
                if !self.enabled {
                    self.finish(true);
                }
                return true;
            }
            Some(Action::Key(key)) => key,
            None if !chord.ctrl && !chord.alt => {
                match char::from_u32(character).and_then(|ch| Key::typed(ch, chord.shift)) {
                    Some(key) => key,
                    None => return false,
                }
            }
            None => return false,
        };
        let cloud_reading = self.session.simeji_conversion_reading(key);
        if !self.enabled
            || key == Key::UndoCommit
            || !(self.session.is_active() || key.starts_composition() || key == Key::ReportCommit)
        {
            return false;
        }
        // Cancel any in-flight live neural job before calling into the
        // converter so main-thread keystrokes never block behind slow
        // inference on the shared stdio transport.
        LIVE.cancel_window(self.window_id);
        self.live = None;
        if !self.session.handle(self.converter, key) {
            return false;
        }
        if let Some(reading) = cloud_reading {
            let (send, receive) = mpsc::channel();
            let notify = Arc::clone(&self.notify);
            if self.session.request_simeji(reading, move |response| {
                if send.send(response).is_ok() {
                    fire_notify(&notify);
                }
            }) {
                self.cloud = Some(receive);
            }
        } else {
            self.cloud = None;
        }
        if let Some(report) = self.session.take_report()
            && let Some(path) = paths::reports_file()
        {
            let _ = sweet_engine::reports::add(&path, report);
        }
        if self.session.is_converting() && key != Key::Escape {
            self.session.open_candidates(self.converter);
        }
        self.request_live();
        true
    }

    fn request_live(&mut self) {
        self.live = None;
        if !self.session.options.neural || !self.converter.has_reranker() {
            return;
        }
        if let Some((reading, left_context)) = self.session.live_request() {
            let (send, receive) = mpsc::channel();
            let notify = Arc::clone(&self.notify);
            let debounce =
                std::time::Duration::from_millis(self.session.options.live_debounce_ms.into());
            LIVE.submit_for_window(
                self.window_id,
                self.converter,
                reading,
                left_context.clone(),
                debounce,
                move |reading, refinement| {
                    if send.send((reading, left_context, refinement)).is_ok() {
                        fire_notify(&notify);
                    }
                },
            );
            self.live = Some(receive);
        }
    }

    fn page(&self) -> Option<CandidateList> {
        self.session
            .candidates()
            .filter(|list| !list.items.is_empty())
    }

    fn select(&mut self, row: usize) -> bool {
        let Some(list) = self.page() else {
            return false;
        };
        LIVE.cancel_window(self.window_id);
        if row >= list.page_size
            || !self
                .session
                .select_candidate(self.converter, list.page_start() + row)
        {
            return false;
        }
        self.live = None;
        if self.session.is_converting() {
            self.session.open_candidates(self.converter);
        }
        true
    }

    fn finish(&mut self, commit: bool) {
        self.modifier_tap = ModifierTap::default();
        LIVE.cancel_window(self.window_id);
        self.live = None;
        self.cloud = None;
        if commit {
            self.session.commit_all(Some(self.converter));
        } else {
            self.session.reset();
            self.session.take_commit();
        }
    }

    fn snapshot(&mut self) -> &CStr {
        let preedit = self.session.preedit();
        let utf16_index = |index| preedit.text[..index].encode_utf16().count();
        let spans: Vec<_> = preedit
            .spans
            .iter()
            .map(|&(start, end, attr)| {
                (
                    utf16_index(start),
                    utf16_index(end),
                    attr == SpanAttr::Focused,
                )
            })
            .collect();
        let mut selected = None;
        // The footer: "index / total" while converting, a Tab hint for predictions.
        let mut footer = None;
        let list = self.page();
        let candidates = list.as_ref().map_or(&[][..], |list| {
            let start = list.page_start();
            if list.kind == ListKind::Conversion {
                selected = Some(list.selected - start);
                footer = Some(format!("{} / {}", list.selected + 1, list.items.len()));
            } else {
                footer = Some("Tab".to_string());
            }
            &list.items[start..(start + list.page_size).min(list.items.len())]
        });
        let value = json!({
            "commit": self.session.take_commit(),
            "preedit": preedit.text,
            "caret": utf16_index(preedit.caret),
            "spans": spans,
            "candidates": candidates,
            "selected": selected,
            "footer": footer,
        });
        // JSON serialization escapes control characters, including NUL.
        self.snapshot = CString::new(value.to_string()).expect("JSON is NUL-free");
        &self.snapshot
    }
}

/// Runs `f`, turning panics into `default` so they never abort the input
/// method process across the C boundary.
fn guard<T>(default: T, f: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(default)
}

fn remote_core_server_path() -> Option<std::path::PathBuf> {
    if cfg!(debug_assertions)
        && let Some(path) = std::env::var_os("SWEET_IME_CORE_SERVER")
    {
        let path = std::path::PathBuf::from(path);
        return path.is_file().then_some(path);
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let candidate = dir.join("sweet-core-server");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// C entry points are declared in macos/bridge.h. The controller guarantees
/// valid pointers and takes a copy of each snapshot before calling again.
///
/// # Safety
/// `dictionary` must be a valid NUL-terminated C string or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_load(dictionary: *const c_char) -> bool {
    if dictionary.is_null() {
        return false;
    }
    guard(false, || {
        if CONVERTER.get().is_some() {
            return true;
        }
        let Ok(path) = (unsafe { CStr::from_ptr(dictionary) }).to_str() else {
            return false;
        };
        let dict_path = std::path::PathBuf::from(path);
        match CoreMode::from_env().connect(remote_core_server_path, Some(dict_path.clone())) {
            CoreChoice::Server(remote) => {
                let _ = CONVERTER.set(Box::new(remote));
                return true;
            }
            CoreChoice::Unavailable => return false,
            CoreChoice::InProcess => {}
        }
        let Ok(dictionary) = Dictionary::open(&dict_path) else {
            return false;
        };
        let converter = paths::with_user_data(Converter::new(dictionary));
        let mut models = std::env::var_os("SWEET_IME_ZENZ")
            .map(std::path::PathBuf::from)
            .into_iter()
            .chain(paths::zenz_file());
        let cache = paths::zenz_cache_dir();
        let model =
            models.find_map(|path| sweet_zenz::Zenz::load_with_cache(&path, cache.as_deref()).ok());
        let converter = match model {
            Some(model) => converter.with_reranker(Box::new(sweet_zenz::ZenzReranker::new(model))),
            None => converter,
        };
        let _ = CONVERTER.set(Box::new(converter));
        true
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn sweet_macos_new() -> *mut Context {
    guard(std::ptr::null_mut(), || {
        let Some(converter) = CONVERTER.get().map(|c| c.as_ref()) else {
            return std::ptr::null_mut();
        };
        let mut context = Context {
            window_id: NEXT_WINDOW_ID.fetch_add(1, Ordering::Relaxed),
            converter,
            session: Session::new(),
            keymap: Keymap::default(),
            modifier_tap: ModifierTap::default(),
            enabled: true,
            live: None,
            cloud: None,
            notify: Arc::new(Mutex::new(None)),
            snapshot: CString::default(),
        };
        context.reload();
        Box::into_raw(Box::new(context))
    })
}

/// # Safety
/// `context` must come from `sweet_macos_new` and not be used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_free(context: *mut Context) {
    if context.is_null() {
        return;
    }
    guard((), || drop(unsafe { Box::from_raw(context) }));
}

unsafe fn with_ctx<T>(context: *mut Context, default: T, f: impl FnOnce(&mut Context) -> T) -> T {
    if context.is_null() {
        return default;
    }
    guard(default, || {
        let ctx = unsafe { &mut *context };
        f(ctx)
    })
}

unsafe fn with_ctx_ref<T>(context: *const Context, default: T, f: impl FnOnce(&Context) -> T) -> T {
    if context.is_null() {
        return default;
    }
    guard(default, || {
        let ctx = unsafe { &*context };
        f(ctx)
    })
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_activate(context: *mut Context) {
    unsafe { with_ctx(context, (), Context::reload) };
}

/// Frees what the loaded converter keeps only to speed up the next
/// conversion (the AI model's prompt state and scratch buffers). Does not
/// load the converter.
#[unsafe(no_mangle)]
pub extern "C" fn sweet_macos_release_memory() {
    guard((), || {
        if let Some(conv) = CONVERTER.get() {
            conv.release_memory();
        }
    });
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_key(
    context: *mut Context,
    vk: u16,
    character: u32,
    modifiers: u8,
) -> bool {
    unsafe {
        with_ctx(context, false, |context| {
            context.modifier_tap.press(0, false);
            context.handle(vk, character, modifiers)
        })
    }
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_modifier(
    context: *mut Context,
    vk: u16,
    pressed: bool,
    alone: bool,
) -> bool {
    unsafe {
        with_ctx(context, false, |context| {
            if pressed {
                context.modifier_tap.press(vk, alone);
                false
            } else {
                context.modifier_tap.release(vk) && alone && context.handle(vk, 0, 0)
            }
        })
    }
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_enabled(context: *const Context) -> bool {
    unsafe { with_ctx_ref(context, false, |context| context.enabled) }
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_set_enabled(context: *mut Context, enabled: bool) {
    unsafe { with_ctx(context, (), |context| context.set_enabled(enabled)) };
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_private_mode(context: *mut Context) -> bool {
    unsafe {
        with_ctx(context, false, |context| {
            load_cached_settings(context.converter, false)
                .0
                .private_mode
        })
    }
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_set_private_mode(context: *mut Context, on: bool) -> bool {
    unsafe { with_ctx(context, false, |context| context.set_private_mode(on)) }
}

/// Leaves a page request for the settings app, which macOS reuses when it is
/// already running and so does not see new arguments.
///
/// # Safety
/// `page` must be a valid NUL-terminated C string or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_request_settings_page(page: *const c_char) -> bool {
    if page.is_null() {
        return false;
    }
    guard(false, || {
        let Ok(page) = (unsafe { CStr::from_ptr(page) }).to_str() else {
            return false;
        };
        paths::request_settings_page(page).is_ok()
    })
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_select(context: *mut Context, row: usize) -> bool {
    unsafe { with_ctx(context, false, |context| context.select(row)) }
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_finish(context: *mut Context, commit: bool) {
    unsafe { with_ctx(context, (), |context| context.finish(commit)) };
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_snapshot(context: *mut Context) -> *const c_char {
    unsafe {
        with_ctx(context, std::ptr::null(), |context| {
            context.snapshot().as_ptr()
        })
    }
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_live_pending(context: *const Context) -> bool {
    unsafe {
        with_ctx_ref(context, false, |context| {
            context.live.is_some() || context.cloud.is_some()
        })
    }
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_set_notify(
    context: *mut Context,
    callback: Option<NotifyFn>,
    user: *mut c_void,
) {
    unsafe {
        with_ctx(context, (), |context| {
            *context.notify.lock().unwrap_or_else(|e| e.into_inner()) = callback.map(|cb| Notify {
                callback: cb,
                user: user as usize,
            });
        });
    }
}

/// # Safety
/// `context` must come from `sweet_macos_new` and stay live for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_macos_apply_live(context: *mut Context) -> bool {
    unsafe {
        with_ctx(context, false, |context| {
            if let Some(result) = context.cloud.as_ref().map(Receiver::try_recv) {
                match result {
                    Ok(response) => {
                        context.cloud = None;
                        if context.session.apply_simeji(context.converter, response) {
                            context.live = None;
                            return true;
                        }
                    }
                    Err(TryRecvError::Disconnected) => {
                        context.cloud = None;
                        context.session.cancel_simeji();
                    }
                    Err(TryRecvError::Empty) => {}
                }
            }
            match context.live.as_ref().map(Receiver::try_recv) {
                Some(Ok((reading, left_context, refinement))) => {
                    context.live = None;
                    context
                        .session
                        .apply_live_for(&reading, &left_context, &refinement)
                }
                Some(Err(TryRecvError::Disconnected)) => {
                    context.live = None;
                    false
                }
                _ => false,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_and_commits_a_candidate_through_the_bridge() {
        let dictionary =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/system.dict");
        if !dictionary.is_file() {
            return; // Same dictionary requirement as the engine's session tests.
        }
        let converter = Box::leak(Box::new(Converter::new(
            Dictionary::open(dictionary).unwrap(),
        )));
        let mut context = Context {
            window_id: NEXT_WINDOW_ID.fetch_add(1, Ordering::Relaxed),
            converter,
            session: Session::new(),
            keymap: Keymap::default(),
            modifier_tap: ModifierTap::default(),
            enabled: true,
            live: None,
            cloud: None,
            notify: Arc::new(Mutex::new(None)),
            snapshot: CString::default(),
        };
        context
            .keymap
            .bindings
            .extend(Keymap::parse("#! version 3\nLeftAlt ime_off\nRightAlt ime_on\n").bindings);
        unsafe {
            assert!(!sweet_macos_modifier(&mut context, 0xA4, true, true));
            assert!(sweet_macos_modifier(&mut context, 0xA4, false, true));
            assert!(!context.enabled);
            assert!(!sweet_macos_modifier(&mut context, 0xA5, true, true));
            assert!(!sweet_macos_key(&mut context, 0x41, 'a' as u32, 4));
            assert!(!sweet_macos_modifier(&mut context, 0xA5, false, true));
            assert!(!context.enabled);
            assert!(!sweet_macos_modifier(&mut context, 0xA5, true, true));
            assert!(sweet_macos_modifier(&mut context, 0xA5, false, true));
            assert!(context.enabled);
        }

        context.session.options.live_conversion = false;
        assert!(context.handle(0x20, ' ' as u32, 0));
        let state: serde_json::Value =
            serde_json::from_slice(context.snapshot().to_bytes()).unwrap();
        assert_eq!(state["commit"], "　");
        for ch in "kana".chars() {
            assert!(context.handle(ch.to_ascii_uppercase() as u16, ch as u32, 0));
        }
        let state: serde_json::Value =
            serde_json::from_slice(context.snapshot().to_bytes()).unwrap();
        assert_eq!(state["preedit"], "かな");
        assert_eq!(state["caret"], 2);
        assert_eq!(state["spans"], json!([[0, 2, false]]));
        assert!(context.handle(0x20, ' ' as u32, 0));
        let state: serde_json::Value =
            serde_json::from_slice(context.snapshot().to_bytes()).unwrap();
        let total = state["footer"].as_str().unwrap();
        assert!(total.starts_with("1 / "), "{total}");
        let row = state["candidates"]
            .as_array()
            .unwrap()
            .iter()
            .position(|item| item == "仮名")
            .unwrap();
        assert!(context.select(row));
        let state: serde_json::Value =
            serde_json::from_slice(context.snapshot().to_bytes()).unwrap();
        assert_eq!(state["commit"], "仮名");
        assert_eq!(state["preedit"], "");

        // Choosing 直接入力 from the input menu commits the composition.
        for ch in "kana".chars() {
            assert!(context.handle(ch.to_ascii_uppercase() as u16, ch as u32, 0));
        }
        context.set_enabled(false);
        assert!(unsafe { !sweet_macos_enabled(&context) });
        let state: serde_json::Value =
            serde_json::from_slice(context.snapshot().to_bytes()).unwrap();
        assert_eq!(state["commit"], "かな");
        assert_eq!(state["preedit"], "");
        assert!(!context.handle('A' as u16, 'a' as u32, 0));
        context.set_enabled(true);
        assert!(context.handle('A' as u16, 'a' as u32, 0));
    }
}
