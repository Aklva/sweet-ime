//! sweet-ime Text Services Framework (TSF) text input processor: the core.
//!
//! Applications load the registered entry point `sweet_tsf.dll`
//! (`crates/tsf-shim`), which loads this DLL (`sweet_tsf_core-<version>.dll`
//! when installed) and switches to a newer one after an update.

#![cfg(windows)]
#![allow(non_snake_case)]

mod acrylic;
mod candidate_window;
mod display_attr;
mod edit;
mod keys;
mod langbar;
mod lock_screen;
mod mode_indicator;
mod password;
mod pixels;
mod service;
mod taskbar_menu;
mod uia;

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicIsize, AtomicU32, Ordering};

use sweet_core_client::RemoteConverter;
use sweet_engine::{Converter, ConverterApi, Dictionary};
use windows::Win32::Foundation::{
    CLASS_E_CLASSNOTAVAILABLE, CLASS_E_NOAGGREGATION, E_POINTER, E_UNEXPECTED, HINSTANCE, HMODULE,
    MAX_PATH, S_FALSE, S_OK,
};
use windows::Win32::System::Com::{IClassFactory, IClassFactory_Impl};
use windows::Win32::System::LibraryLoader::{DisableThreadLibraryCalls, GetModuleFileNameW};
use windows::Win32::System::SystemServices::DLL_PROCESS_ATTACH;
use windows_core::{BOOL, GUID, HRESULT, IUnknown, Interface, Ref, Result, implement};

pub const CLSID_SWEET_IME: GUID = GUID::from_u128(0x7e1d3c2a_5b8f_4c1e_9a3d_2f6b8c4e1a01);
pub const GUID_PROFILE: GUID = GUID::from_u128(0x7e1d3c2a_5b8f_4c1e_9a3d_2f6b8c4e1a02);
pub const GUID_ATTR_INPUT: GUID = GUID::from_u128(0x7e1d3c2a_5b8f_4c1e_9a3d_2f6b8c4e1a03);
pub const GUID_ATTR_CONVERTED: GUID = GUID::from_u128(0x7e1d3c2a_5b8f_4c1e_9a3d_2f6b8c4e1a04);
pub const GUID_ATTR_FOCUSED: GUID = GUID::from_u128(0x7e1d3c2a_5b8f_4c1e_9a3d_2f6b8c4e1a05);

/// Private `ActivateEx` flag from the entry point: this core replaces an
/// older one in a running application. Keep the input mode and stay quiet.
pub const ACTIVATE_HOT_SWAP: u32 = 0x4000_0000;

static DLL_INSTANCE: AtomicIsize = AtomicIsize::new(0);
static LOCKS: AtomicU32 = AtomicU32::new(0);

pub(crate) fn dll_instance() -> HINSTANCE {
    HINSTANCE(DLL_INSTANCE.load(Ordering::Relaxed) as *mut c_void)
}

pub(crate) fn dll_path() -> Option<PathBuf> {
    let mut buf = [0u16; MAX_PATH as usize * 4];
    let n = unsafe { GetModuleFileNameW(Some(HMODULE(dll_instance().0)), &mut buf) } as usize;
    if n == 0 || n >= buf.len() {
        return None;
    }
    let path = PathBuf::from(String::from_utf16_lossy(&buf[..n]));
    path.is_absolute().then_some(path)
}

/// The converter is shared by every text service instance in the process.
/// The dictionary is memory-mapped, so pages are shared across processes too.
static CONV: OnceLock<Option<Box<dyn ConverterApi + Send + Sync>>> = OnceLock::new();

/// The converter if it has been loaded, without loading it.
pub(crate) fn loaded_converter() -> Option<&'static (dyn ConverterApi + Send + Sync)> {
    CONV.get()?.as_deref()
}

pub(crate) fn converter() -> Option<&'static (dyn ConverterApi + Send + Sync)> {
    CONV.get_or_init(|| {
        let elevated = sweet_core_client::is_elevated();
        if remote_core_enabled() {
            let remote = RemoteConverter::with_server_path(remote_core_server_path());
            if remote.is_available() {
                return Some(Box::new(remote) as Box<dyn ConverterApi + Send + Sync>);
            }
            if sweet_core_client::is_app_container() || elevated {
                // An AppContainer or elevated host must not fall back to
                // in-process user-data parsing/writing when the core is down.
                debug_log!("remote core unavailable in sandboxed or elevated host");
                return None;
            }
            debug_log!("remote core unavailable, using the in-process converter");
        }
        let mut candidates = Vec::new();
        if let Some(dir) = dll_path().as_deref().and_then(|p| p.parent()) {
            candidates.push(dir.join("system.dict"));
            // Install layout: <root>\x64\sweet_tsf.dll + <root>\system.dict
            if let Some(root) = dir.parent() {
                candidates.push(root.join("system.dict"));
            }
            if !elevated {
                candidates.push(dir.join("data").join("system.dict"));
            }
        }
        if !elevated && let Ok(p) = std::env::var("SWEET_IME_DICT") {
            candidates.insert(0, PathBuf::from(p));
        }
        let conv = candidates
            .into_iter()
            .find_map(|p| Dictionary::open(&p).ok())
            .map(Converter::new)?;
        let conv = if elevated {
            conv
        } else {
            sweet_engine::paths::with_user_data(conv)
        };
        let conv = match load_zenz() {
            Some(r) => conv.with_reranker(Box::new(r)),
            None => conv,
        };
        Some(Box::new(conv) as Box<dyn ConverterApi + Send + Sync>)
    })
    .as_deref()
}

/// `SWEET_IME_CORE=remote` makes the TSF use the v2.0.0 core server. The
/// default stays in-process so an existing install keeps working until the
/// server is installed and started at login.
fn remote_core_enabled() -> bool {
    remote_core_mode().is_some()
}

fn remote_core_mode() -> Option<String> {
    if !sweet_core_client::is_elevated()
        && let Ok(value) = std::env::var("SWEET_IME_CORE")
    {
        return valid_core_mode(&value);
    }
    let dll = dll_path()?;
    let dir = dll.parent()?;
    let mut candidates = vec![dir.join("core-mode.txt")];
    if let Some(root) = dir.parent() {
        candidates.push(root.join("core-mode.txt"));
    }
    candidates.into_iter().find_map(|path| {
        let text = std::fs::read_to_string(path).ok()?;
        valid_core_mode(text.trim())
    })
}

fn valid_core_mode(value: &str) -> Option<String> {
    if value.eq_ignore_ascii_case("remote") || value.eq_ignore_ascii_case("wai") {
        Some(value.to_ascii_lowercase())
    } else {
        None
    }
}

/// `sweet-core-server.exe`: an explicit non-elevated override, the DLL folder,
/// or the install root (the layout `scripts/build.ps1` produces).
fn remote_core_server_path() -> PathBuf {
    if !sweet_core_client::is_elevated()
        && let Some(path) = std::env::var_os("SWEET_IME_CORE_SERVER")
    {
        return PathBuf::from(path);
    }
    let name = if remote_core_mode().is_some_and(|mode| mode.eq_ignore_ascii_case("wai")) {
        "sweet-core-broker.exe"
    } else {
        "sweet-core-server.exe"
    };
    let Some(dll) = dll_path() else {
        return PathBuf::new();
    };
    let Some(dir) = dll.parent() else {
        return PathBuf::new();
    };
    let mut candidates = vec![dir.join(name)];
    if let Some(root) = dir.parent() {
        candidates.push(root.join(name));
    }
    candidates
        .into_iter()
        .find(|path| path.is_file())
        .unwrap_or_else(|| dir.join(name))
}

/// Opens the settings app (`sweet-settings.exe` in the install root, or
/// next to the DLL during development).
pub(crate) fn launch_settings() {
    launch_settings_page(None);
}

/// Opens the settings app on `page` (`about`, `dictionary`, ...). The page is
/// left in a small file because the app is started through Explorer so an
/// elevated host does not hand its administrator token to the settings app.
pub(crate) fn launch_settings_page(page: Option<&str>) {
    if !sweet_core_client::is_elevated()
        && let Some(page) = page
        && let Err(e) = sweet_engine::paths::request_settings_page(page)
    {
        debug_log!("settings page: {e}");
    }
    let Some(dll) = dll_path() else {
        return;
    };
    let Some(dir) = dll.parent() else {
        return;
    };
    let mut candidates = vec![dir.join("sweet-settings.exe")];
    if let Some(root) = dir.parent() {
        candidates.insert(0, root.join("sweet-settings.exe"));
    }
    match candidates.into_iter().find(|p| p.exists()) {
        Some(exe) => {
            // Open through the shell so an elevated host does not hand its
            // administrator token to the settings app.
            let explorer = sweet_engine::paths::windows_dir().join("explorer.exe");
            let r = std::process::Command::new(explorer)
                .arg(&exe)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn();
            match r {
                // The running shell may start the settings app in another
                // process whose id is not known here, so the grant cannot name
                // it. Grant only once the launch has started; it ends with the
                // next user input.
                Ok(_) => unsafe {
                    let _ = windows::Win32::UI::WindowsAndMessaging::AllowSetForegroundWindow(
                        windows::Win32::UI::WindowsAndMessaging::ASFW_ANY,
                    );
                },
                Err(e) => debug_log!("launch settings: {e}"),
            }
        }
        None => debug_log!("sweet-settings.exe not found"),
    }
}

/// Per-user settings from `%APPDATA%\SweetIME\config.txt` (`key = value`).
/// Read on every activation, so edits apply the next time the IME is
/// activated in an application.
pub(crate) fn load_options() -> sweet_engine::Options {
    let o = sweet_engine::paths::load_options();
    sweet_engine::paths::apply_romaji_table();
    set_theme(o.theme);
    if let Some(c) = converter() {
        c.apply_options(&o);
    }
    o
}

static THEME: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

fn set_theme(t: sweet_engine::Theme) {
    let i = sweet_engine::Theme::ALL
        .iter()
        .position(|&x| x == t)
        .unwrap_or(0);
    THEME.store(i as u8, std::sync::atomic::Ordering::Relaxed);
}

/// The theme from the last settings load.
pub(crate) fn theme() -> sweet_engine::Theme {
    let i = THEME.load(std::sync::atomic::Ordering::Relaxed) as usize;
    sweet_engine::Theme::ALL.get(i).copied().unwrap_or_default()
}

/// Colors of the current theme for the current Windows app theme.
pub(crate) fn theme_colors() -> sweet_engine::theme::Colors {
    let t = theme();
    if t == sweet_engine::Theme::Custom {
        sweet_engine::paths::load_user_theme().colors()
    } else {
        t.colors(candidate_window::system_light())
    }
}

pub(crate) type SettingsStamp = [Option<std::time::SystemTime>; 4];

/// Modification times of the settings files; a change means the settings
/// app saved something and the service should reload.
pub(crate) fn settings_stamp() -> SettingsStamp {
    sweet_engine::paths::windows_settings_stamp()
}

/// This application's mode from the per-application settings (the text
/// service runs inside the application's process).
pub(crate) fn app_mode() -> sweet_engine::app_modes::AppMode {
    let exe = std::env::current_exe().ok();
    let exe = exe
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("");
    sweet_engine::paths::load_app_modes().mode_for(exe)
}

/// Optional neural reranker. Not bundled (the model is CC BY-SA 4.0); the
/// user installs it with get-zenz.ps1 into `%LOCALAPPDATA%\SweetIME`.
/// Also looked up via `SWEET_IME_ZENZ` and next to the DLL (development).
fn load_zenz() -> Option<sweet_zenz::ZenzReranker> {
    let elevated = sweet_core_client::is_elevated();
    let mut paths = Vec::new();
    if !elevated && let Ok(p) = std::env::var("SWEET_IME_ZENZ") {
        paths.push(PathBuf::from(p));
    }
    if !elevated && let Some(p) = sweet_engine::paths::zenz_file() {
        paths.push(p);
    }
    if let Some(dir) = dll_path().as_deref().and_then(|p| p.parent()) {
        paths.push(dir.join("zenz.swz"));
        if let Some(root) = dir.parent() {
            paths.push(root.join("zenz.swz"));
        }
        if !elevated {
            paths.push(dir.join("data").join("zenz.swz"));
        }
    }
    // Every non-elevated application shares its quantized weights through the cache.
    // Elevated hosts never read or write per-user cache state and only load a
    // verified DLL-adjacent zenz.swz directly into memory.
    let cache = (!elevated)
        .then(sweet_engine::paths::zenz_cache_dir)
        .flatten();
    paths
        .into_iter()
        .find_map(|p| {
            if sweet_engine::trust::verify_sidecar(&p).is_err() {
                return None;
            }
            match &cache {
                Some(c) => sweet_zenz::Zenz::load_cached(&p, c).ok(),
                None => sweet_zenz::Zenz::load(&p).ok(),
            }
        })
        .map(sweet_zenz::ZenzReranker::new)
}

pub(crate) fn lock_module(lock: bool) {
    // Never let an unbalanced LockServer make the count negative, which
    // would keep the module from ever unloading.
    let _ = LOCKS.try_update(Ordering::SeqCst, Ordering::SeqCst, |n| {
        Some(if lock {
            n.saturating_add(1)
        } else {
            n.saturating_sub(1)
        })
    });
}

#[unsafe(no_mangle)]
extern "system" fn DllMain(hinst: HINSTANCE, reason: u32, _reserved: *mut c_void) -> BOOL {
    if reason == DLL_PROCESS_ATTACH {
        DLL_INSTANCE.store(hinst.0 as isize, Ordering::Relaxed);
        unsafe {
            let _ = DisableThreadLibraryCalls(HMODULE(hinst.0));
        }
    }
    BOOL(1)
}

#[implement(IClassFactory)]
struct ClassFactory;

impl IClassFactory_Impl for ClassFactory_Impl {
    fn CreateInstance(
        &self,
        outer: Ref<IUnknown>,
        riid: *const GUID,
        ppv: *mut *mut c_void,
    ) -> Result<()> {
        if ppv.is_null() || riid.is_null() {
            return Err(E_POINTER.into());
        }
        crate::guard(|| {
            unsafe { *ppv = std::ptr::null_mut() };
            if outer.is_some() {
                return Err(CLASS_E_NOAGGREGATION.into());
            }
            let unk: IUnknown = service::TextService::new().into();
            unsafe { unk.query(riid, ppv).ok() }
        })
    }

    fn LockServer(&self, lock: BOOL) -> Result<()> {
        lock_module(lock.as_bool());
        Ok(())
    }
}

#[unsafe(no_mangle)]
unsafe extern "system" fn DllGetClassObject(
    rclsid: *const GUID,
    riid: *const GUID,
    ppv: *mut *mut c_void,
) -> HRESULT {
    if ppv.is_null() || rclsid.is_null() || riid.is_null() {
        return E_POINTER;
    }
    guard_hr(
        || unsafe {
            *ppv = std::ptr::null_mut();
            if *rclsid != CLSID_SWEET_IME {
                return CLASS_E_CLASSNOTAVAILABLE;
            }
            let factory: IClassFactory = ClassFactory.into();
            factory.query(riid, ppv)
        },
        E_UNEXPECTED,
    )
}

#[unsafe(no_mangle)]
extern "system" fn DllCanUnloadNow() -> HRESULT {
    if LOCKS.load(Ordering::SeqCst) == 0 {
        S_OK
    } else {
        S_FALSE
    }
}

thread_local! {
    static BUSY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Records whether the text service on this thread has a composition.
pub(crate) fn set_busy(busy: bool) {
    BUSY.with(|b| b.set(busy));
}

/// Whether text is being composed on the calling thread. The entry point
/// asks before replacing this core with a newer one.
#[unsafe(no_mangle)]
extern "system" fn SweetCoreBusy() -> BOOL {
    BOOL(BUSY.with(|b| b.get()) as i32)
}

/// The diagnostic log folder that holds the switch file, if the log is on.
/// Apps in an app container see their own folder as `%LOCALAPPDATA%`, so
/// the folder under the user profile is tried as well.
fn debug_log_dir() -> Option<std::path::PathBuf> {
    if sweet_core_client::is_elevated() {
        return None;
    }
    use sweet_engine::paths;
    [paths::tsf_debug_dir(), paths::tsf_debug_dir_from_profile()]
        .into_iter()
        .flatten()
        .find(|dir| dir.join(paths::TSF_DEBUG_FLAG).exists())
}

/// Whether to write debug logs: `SWEET_IME_DEBUG` is set, or the switch file
/// `%LOCALAPPDATA%\SweetIME\logs\tsf-debug` exists. The settings app creates
/// and removes the file with its diagnostic log switch, so running apps look
/// for it again every few seconds.
pub(crate) fn debug_enabled() -> bool {
    if sweet_core_client::is_elevated() {
        return false;
    }
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::time::{Duration, Instant};
    static START: OnceLock<Instant> = OnceLock::new();
    static NEXT_CHECK_MS: AtomicU64 = AtomicU64::new(0);
    static FLAG: AtomicBool = AtomicBool::new(false);
    const CHECK_EVERY: Duration = Duration::from_secs(2);
    if key_debug_enabled() {
        return true;
    }
    let now = START.get_or_init(Instant::now).elapsed().as_millis() as u64;
    if now >= NEXT_CHECK_MS.load(Ordering::Relaxed) {
        NEXT_CHECK_MS.store(now + CHECK_EVERY.as_millis() as u64, Ordering::Relaxed);
        FLAG.store(debug_log_dir().is_some(), Ordering::Relaxed);
    }
    FLAG.load(Ordering::Relaxed)
}

const DEBUG_LOG_MAX_BYTES: u64 = 2 * 1024 * 1024;

/// Writes one debug line to stderr, the debugger, and
/// `%LOCALAPPDATA%\SweetIME\tsf-debug.log`. Lines name the process, so the
/// log of several apps can be told apart. Callers never pass typed text.
pub(crate) fn debug_write(message: std::fmt::Arguments) {
    use std::io::Write;
    static PROCESS: OnceLock<String> = OnceLock::new();
    static FILE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let process = PROCESS.get_or_init(|| {
        let name = std::env::current_exe()
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_default();
        format!("{name}:{}", std::process::id())
    });
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64());
    let line = format!(
        "[sweet-ime] {secs:.3} {process} {message}
"
    );
    // `eprint!` panics when stderr is unavailable, which is common in GUI
    // host processes launched without console handles.
    let _ = std::io::stderr().write_all(line.as_bytes());
    if cfg!(debug_assertions) {
        let w: Vec<u16> = line.encode_utf16().chain(Some(0)).collect();
        unsafe {
            windows::Win32::System::Diagnostics::Debug::OutputDebugStringW(windows_core::PCWSTR(
                w.as_ptr(),
            ))
        };
    }
    if sweet_core_client::is_elevated() {
        return;
    }
    let Some(path) = debug_log_dir().map(|d| d.join(sweet_engine::paths::TSF_DEBUG_LOG)) else {
        return;
    };
    let _guard = FILE.lock().unwrap_or_else(|e| e.into_inner());
    // Start over instead of growing without bound.
    if std::fs::metadata(&path).is_ok_and(|m| m.len() > DEBUG_LOG_MAX_BYTES) {
        let _ = std::fs::remove_file(&path);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        let _ = f.write_all(line.as_bytes());
    }
}

/// Debug log when [`debug_enabled`] is true. See [`debug_write`].
macro_rules! debug_log {
    ($($t:tt)*) => {
        if $crate::debug_enabled() {
            $crate::debug_write(format_args!($($t)*));
        }
    };
}
pub(crate) use debug_log;

/// A rectangle as `(left, top)-(right, bottom)` for debug logs.
pub(crate) fn rect_text(rc: windows::Win32::Foundation::RECT) -> String {
    format!("({}, {})-({}, {})", rc.left, rc.top, rc.right, rc.bottom)
}

/// A window's class name, process and thread for debug logs.
pub(crate) fn window_text(hwnd: Option<windows::Win32::Foundation::HWND>) -> String {
    use windows::Win32::UI::WindowsAndMessaging::{GetClassNameW, GetWindowThreadProcessId};
    let Some(hwnd) = hwnd else {
        return "none".into();
    };
    let mut class = [0u16; 128];
    let len = unsafe { GetClassNameW(hwnd, &mut class) }.max(0) as usize;
    let mut pid = 0;
    let tid = unsafe { GetWindowThreadProcessId(hwnd, Some(&mut pid)) };
    format!(
        "{:#x} class {:?} pid {pid} tid {tid}",
        hwnd.0 as usize,
        String::from_utf16_lossy(&class[..len])
    )
}

/// Whether `SWEET_IME_DEBUG` is set. Logs of keys go only behind it, since
/// the key codes spell out what the user types.
pub(crate) fn key_debug_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(debug_assertions) && std::env::var_os("SWEET_IME_DEBUG").is_some())
}

/// Debug log of keys, only with `SWEET_IME_DEBUG`. See [`key_debug_enabled`].
macro_rules! key_log {
    ($($t:tt)*) => {
        if $crate::key_debug_enabled() {
            $crate::debug_write(format_args!($($t)*));
        }
    };
}
pub(crate) use key_log;

/// Run `f`, converting panics into `E_UNEXPECTED` so they never unwind
/// across the COM boundary into the host application.
pub(crate) fn guard<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(r) => r,
        Err(_) => Err(windows::Win32::Foundation::E_UNEXPECTED.into()),
    }
}

/// Runs `f`, turning panics into `fallback`, for entry points that return a
/// raw `HRESULT` instead of `Result`.
pub(crate) fn guard_hr(f: impl FnOnce() -> HRESULT, fallback: HRESULT) -> HRESULT {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(fallback)
}
