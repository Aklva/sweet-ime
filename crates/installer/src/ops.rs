//! Install and uninstall steps (run elevated, on a worker thread).

use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use windows::Win32::Security::{
    ACL, ACL_REVISION, AddAccessAllowedAceEx, CONTAINER_INHERIT_ACE, CreateWellKnownSid,
    DuplicateTokenEx, EqualSid, GetTokenInformation, InitializeAcl, InitializeSecurityDescriptor,
    OBJECT_INHERIT_ACE, PSECURITY_DESCRIPTOR, PSID, SE_DACL_PROTECTED, SECURITY_ATTRIBUTES,
    SECURITY_DESCRIPTOR, SecurityImpersonation, SetSecurityDescriptorControl,
    SetSecurityDescriptorDacl, TOKEN_ADJUST_DEFAULT, TOKEN_ADJUST_SESSIONID, TOKEN_ASSIGN_PRIMARY,
    TOKEN_DUPLICATE, TOKEN_ELEVATION, TOKEN_ELEVATION_TYPE, TOKEN_QUERY, TOKEN_USER,
    TokenElevation, TokenElevationType, TokenElevationTypeDefault, TokenPrimary, TokenUser,
    WinBuiltinAdministratorsSid, WinLocalSystemSid,
};
use windows::Win32::Storage::FileSystem::{
    CreateDirectoryW, FILE_ALL_ACCESS, FILE_ATTRIBUTE_REPARSE_POINT, MOVEFILE_DELAY_UNTIL_REBOOT,
    MoveFileExW,
};
use windows::Win32::System::Com::{
    CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
    CoUninitialize, IPersistFile,
};
use windows::Win32::System::Registry::{
    HKEY, HKEY_LOCAL_MACHINE, KEY_READ, KEY_WRITE, REG_DWORD, REG_OPTION_NON_VOLATILE, REG_SZ,
    RegCloseKey, RegCreateKeyExW, RegDeleteKeyValueW, RegDeleteTreeW, RegOpenKeyExW,
    RegSetValueExW,
};
use windows::Win32::System::Threading::{
    CREATE_UNICODE_ENVIRONMENT, CreateProcessWithTokenW, GetCurrentProcess, GetExitCodeProcess,
    INFINITE, LOGON_WITH_PROFILE, OpenProcess, OpenProcessToken, PROCESS_CREATION_FLAGS,
    PROCESS_INFORMATION, PROCESS_QUERY_LIMITED_INFORMATION, STARTUPINFOW, WaitForSingleObject,
};
use windows::Win32::UI::Shell::{IShellLinkW, ShellLink};
use windows::Win32::UI::WindowsAndMessaging::{GetShellWindow, GetWindowThreadProcessId};
use windows::core::{HSTRING, Interface, PCWSTR, PWSTR};

use crate::payload::Entry;

pub const DISPLAY_NAME: &str = "Sweet IME";
const UNINSTALL_KEY: &str = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\SweetIME";
const RUN_KEY: &str = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Run";
const UPDATE_CHECK_VALUE: &str = "SweetIMEUpdateCheck";
const CORE_RUN_VALUE: &str = "SweetIMECore";
const TIP: &str =
    "0411:{7E1D3C2A-5B8F-4C1E-9A3D-2F6B8C4E1A01}{7E1D3C2A-5B8F-4C1E-9A3D-2F6B8C4E1A02}";
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub type Result<T> = std::result::Result<T, String>;

pub fn is_elevated() -> bool {
    unsafe { windows::Win32::UI::Shell::IsUserAnAdmin().as_bool() }
}

pub fn target_dir() -> PathBuf {
    known_folder(&windows::Win32::UI::Shell::FOLDERID_ProgramFiles)
        .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"))
        .join("SweetIME")
}

fn admin_cleanup_dir_path() -> PathBuf {
    known_folder(&windows::Win32::UI::Shell::FOLDERID_ProgramFiles)
        .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"))
        .join("SweetIME.cleanup")
}

pub fn has_shortcut() -> bool {
    shortcut_path().exists()
}

fn shortcut_path() -> PathBuf {
    known_folder(&windows::Win32::UI::Shell::FOLDERID_ProgramData)
        .unwrap_or_else(|| PathBuf::from(r"C:\ProgramData"))
        .join(r"Microsoft\Windows\Start Menu\Programs")
        .join("Sweet IME の設定.lnk")
}

pub fn is_installed() -> bool {
    let mut key = HKEY::default();
    let ok = unsafe {
        RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            &HSTRING::from(UNINSTALL_KEY),
            None,
            KEY_READ,
            &mut key,
        )
    }
    .is_ok();
    if ok {
        unsafe {
            let _ = RegCloseKey(key);
        }
    }
    ok
}

fn timestamp() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis())
}

/// Returns true when `path` already exists with the exact bytes of `data`.
fn file_matches(path: &Path, data: &[u8]) -> bool {
    use std::io::Read;
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if meta.len() != data.len() as u64 {
        return false;
    }
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 64 * 1024];
    let mut offset = 0;
    while offset < data.len() {
        let Ok(n) = f.read(&mut buf) else {
            return false;
        };
        if n == 0 {
            return false;
        }
        if offset + n > data.len() || buf[..n] != data[offset..offset + n] {
            return false;
        }
        offset += n;
    }
    true
}

fn old_backup_path(dst: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU32, Ordering};
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let n = COUNT.fetch_add(1, Ordering::Relaxed);
    let mut name = dst.as_os_str().to_os_string();
    name.push(format!(".{}.{n}.old", timestamp()));
    PathBuf::from(name)
}

/// Writes `data` to `dst`. Skips rewriting when `dst` already has identical
/// bytes (saving disk space for unchanged large files like `system.dict`).
/// Always moves any existing file aside before writing so a failed write (such
/// as disk full) restores the previous file instead of leaving a 0-byte file.
fn replace_file(dst: &Path, data: &[u8]) -> Result<()> {
    if let Some(d) = dst.parent() {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    if file_matches(dst, data) {
        return Ok(());
    }
    let mut backup = None;
    if dst.exists() {
        let old = old_backup_path(dst);
        std::fs::rename(dst, &old).map_err(|e| format!("{}: {e}", dst.display()))?;
        backup = Some(old);
    }
    if let Err(e) = std::fs::write(dst, data) {
        let _ = std::fs::remove_file(dst);
        if let Some(old) = backup {
            let _ = std::fs::rename(&old, dst);
        }
        return Err(format!("{}: {e}", dst.display()));
    }
    if let Some(old) = backup {
        delete_later(&old);
    }
    Ok(())
}

/// Deletes now, or at the next restart if the file is in use (never scheduling
/// delayed deletion on user-writable paths or paths traversing reparse points).
fn delete_later(p: &Path) {
    let Ok(meta) = std::fs::symlink_metadata(p) else {
        return;
    };
    let link = is_link(&meta);
    let r = if meta.file_type().is_dir() && !link {
        std::fs::remove_dir(p)
    } else if link {
        std::fs::remove_file(p).or_else(|_| std::fs::remove_dir(p))
    } else {
        std::fs::remove_file(p)
    };
    if r.is_err() && is_elevated() && !is_user_writable_path(p) && !has_reparse_ancestor(p) {
        unsafe {
            let _ = MoveFileExW(
                &HSTRING::from(p.as_os_str()),
                PCWSTR::null(),
                MOVEFILE_DELAY_UNTIL_REBOOT,
            );
        }
    }
}

pub fn copy_files(files: &[Entry], target: &Path) -> Result<()> {
    // Reclaim leftovers from earlier updates first to maximize free disk space,
    // excluding any core DLLs present in the incoming payload.
    remove_old_files(target);
    let incoming_cores: Vec<&str> = files
        .iter()
        .filter_map(|f| Path::new(&f.name).file_name().and_then(|n| n.to_str()))
        .filter(|n| n.to_ascii_lowercase().starts_with("sweet_tsf_core-"))
        .collect();
    for arch in ["x64", "x86"] {
        remove_old_cores(&target.join(arch), &incoming_cores);
    }
    // core.txt last: running applications switch to the core it names, so
    // that core must already be in place.
    let is_core_txt = |f: &&Entry| {
        Path::new(&f.name)
            .file_name()
            .is_some_and(|n| n == "core.txt")
    };
    for f in files
        .iter()
        .filter(|f| !is_core_txt(f))
        .chain(files.iter().filter(is_core_txt))
    {
        replace_file(&target.join(&f.name), &f.data)?;
    }
    // Leftovers from earlier updates that are no longer in use.
    remove_old_files(target);
    for arch in ["x64", "x86"] {
        remove_old_cores(&target.join(arch), &[]);
    }
    if is_elevated() {
        let _ = std::fs::remove_dir(admin_cleanup_dir_path());
    }
    Ok(())
}

/// Deletes the TSF cores that `core.txt` no longer names (and are not in
/// `keep`). Applications that have not switched to the new core yet keep
/// theirs loaded, so those go at the next restart.
fn remove_old_cores(dir: &Path, keep: &[&str]) {
    let Ok(current) = std::fs::read_to_string(dir.join("core.txt")) else {
        return;
    };
    let current = current.trim();
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        let lower = name.to_ascii_lowercase();
        if lower.starts_with("sweet_tsf_core-")
            && lower.ends_with(".dll")
            && !name.eq_ignore_ascii_case(current)
            && !keep.iter().any(|k| name.eq_ignore_ascii_case(k))
        {
            delete_later(&e.path());
        }
    }
}

fn remove_old_files(dir: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for e in rd.flatten() {
        let p = e.path();
        let Ok(meta) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        if is_link(&meta) {
            continue;
        }
        if meta.file_type().is_dir() {
            remove_old_files(&p);
        } else if p.extension().is_some_and(|x| x == "old") {
            let _ = std::fs::remove_file(&p);
        }
    }
}

/// Copies the plain installer (no payload) as the uninstaller.
pub fn write_uninstaller(target: &Path) -> Result<()> {
    let exe = crate::payload::plain_exe().map_err(|e| e.to_string())?;
    replace_file(&target.join("uninstall.exe"), &exe)
}

pub fn system_dir(name: &str) -> PathBuf {
    known_folder(&windows::Win32::UI::Shell::FOLDERID_Windows)
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"))
        .join(name)
}

/// A known folder resolved by the shell, never from an environment variable
/// that the user can override before elevation.
fn known_folder(id: &windows::core::GUID) -> Option<PathBuf> {
    use windows::Win32::System::Com::CoTaskMemFree;
    use windows::Win32::UI::Shell::SHGetKnownFolderPath;
    unsafe {
        let path = SHGetKnownFolderPath(id, Default::default(), None).ok()?;
        let text = path.to_string().ok()?;
        CoTaskMemFree(Some(path.0 as *const _));
        Some(PathBuf::from(text))
    }
}

/// Registers (or with `unregister` removes) the DLL for one architecture.
pub fn regsvr32(x86: bool, dll: &Path, unregister: bool) -> Result<()> {
    let exe = system_dir(if x86 {
        r"SysWOW64\regsvr32.exe"
    } else {
        r"System32\regsvr32.exe"
    });
    let mut cmd = Command::new(exe);
    cmd.arg("/s");
    if unregister {
        cmd.arg("/u");
    }
    let status = cmd
        .arg(dll)
        .status()
        .map_err(|e| format!("regsvr32: {e}"))?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("regsvr32 failed ({status})"))
    }
}

fn powershell(script: &str) -> Result<String> {
    let out = Command::new(system_dir(
        r"System32\WindowsPowerShell\v1.0\powershell.exe",
    ))
    .args([
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-Command",
        script,
    ])
    .creation_flags(CREATE_NO_WINDOW)
    .output()
    .map_err(|e| format!("powershell: {e}"))?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_string())
    }
}

pub fn add_to_language_list() -> Result<()> {
    powershell(&format!(
        "$tip = '{TIP}'; $list = Get-WinUserLanguageList; \
         $ja = $list | Where-Object LanguageTag -eq 'ja'; \
         if (-not $ja) {{ $list.Add('ja'); $ja = $list | Where-Object LanguageTag -eq 'ja' }}; \
         if (-not ($ja.InputMethodTips -contains $tip)) {{ $ja.InputMethodTips.Add($tip); Set-WinUserLanguageList $list -Force }}"
    ))
    .map(|_| ())
}

pub fn remove_from_language_list() -> Result<()> {
    powershell(&format!(
        "$tip = '{TIP}'; $list = Get-WinUserLanguageList; $changed = $false; \
         foreach ($l in $list) {{ if ($l.InputMethodTips -contains $tip) {{ [void]$l.InputMethodTips.Remove($tip); $changed = $true }} }}; \
         if ($changed) {{ Set-WinUserLanguageList $list -Force }}"
    ))
    .map(|_| ())
}

pub fn create_shortcut(target: &Path) -> Result<()> {
    save_shortcut(&shortcut_path(), &target.join("sweet-settings.exe"), target)
}

struct ComGuard(bool);

impl Drop for ComGuard {
    fn drop(&mut self) {
        if self.0 {
            unsafe { CoUninitialize() };
        }
    }
}

/// Saves a .lnk through IShellLinkW (Unicode paths, unlike WScript.Shell).
fn save_shortcut(lnk: &Path, exe: &Path, target: &Path) -> Result<()> {
    unsafe {
        let hr = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        if hr.is_err() && hr != windows::Win32::Foundation::RPC_E_CHANGED_MODE {
            return Err(hr.message());
        }
        let _com = ComGuard(hr.is_ok());
        let link: IShellLinkW =
            CoCreateInstance(&ShellLink, None, CLSCTX_INPROC_SERVER).map_err(|e| e.to_string())?;
        link.SetPath(&HSTRING::from(exe.as_os_str()))
            .map_err(|e| e.to_string())?;
        link.SetWorkingDirectory(&HSTRING::from(target.as_os_str()))
            .map_err(|e| e.to_string())?;
        link.SetDescription(&HSTRING::from("Sweet IME の設定"))
            .map_err(|e| e.to_string())?;
        let file: IPersistFile = link.cast().map_err(|e| e.to_string())?;
        file.Save(&HSTRING::from(lnk.as_os_str()), true)
            .map_err(|e| format!("{}: {e}", lnk.display()))
    }
}

pub fn remove_shortcut() {
    let _ = std::fs::remove_file(shortcut_path());
}

fn set_value(key: HKEY, name: &str, value: &Value) -> Result<()> {
    let r = unsafe {
        match value {
            Value::Str(s) => {
                let wide: Vec<u16> = s.encode_utf16().chain(Some(0)).collect();
                let bytes = std::slice::from_raw_parts(wide.as_ptr() as *const u8, wide.len() * 2);
                RegSetValueExW(key, &HSTRING::from(name), None, REG_SZ, Some(bytes))
            }
            Value::Dword(d) => RegSetValueExW(
                key,
                &HSTRING::from(name),
                None,
                REG_DWORD,
                Some(&d.to_le_bytes()),
            ),
        }
    };
    r.ok().map_err(|e| format!("registry {name}: {e}"))
}

enum Value {
    Str(String),
    Dword(u32),
}

fn dir_size(dir: &Path) -> u64 {
    std::fs::read_dir(dir).map_or(0, |rd| {
        rd.flatten()
            .map(|e| {
                let p = e.path();
                let Ok(meta) = std::fs::symlink_metadata(&p) else {
                    return 0;
                };
                if is_link(&meta) {
                    0
                } else if meta.file_type().is_dir() {
                    dir_size(&p)
                } else {
                    meta.len()
                }
            })
            .sum()
    })
}

/// "Installed apps" entry with an uninstall command.
pub fn register_uninstall(target: &Path) -> Result<()> {
    let t = target.display().to_string();
    let values = [
        ("DisplayName", Value::Str(DISPLAY_NAME.into())),
        (
            "DisplayVersion",
            Value::Str(env!("CARGO_PKG_VERSION").into()),
        ),
        ("Publisher", Value::Str("Sweet IME contributors".into())),
        ("InstallLocation", Value::Str(t.clone())),
        (
            "DisplayIcon",
            Value::Str(format!("{t}\\sweet-settings.exe")),
        ),
        (
            "UninstallString",
            Value::Str(format!("\"{t}\\uninstall.exe\" --uninstall")),
        ),
        // Package managers such as winget run this one to uninstall unattended.
        (
            "QuietUninstallString",
            Value::Str(format!("\"{t}\\uninstall.exe\" --uninstall --silent")),
        ),
        ("NoModify", Value::Dword(1)),
        ("NoRepair", Value::Dword(1)),
        (
            "EstimatedSize",
            Value::Dword((dir_size(target) / 1024) as u32),
        ),
    ];
    write_values(UNINSTALL_KEY, &values)?;
    // Run enabled per-user tasks at sign-in: the conversion core (or the WAI
    // broker, which starts the AppContainer core) and the update check.
    let check = [
        (
            UPDATE_CHECK_VALUE,
            Value::Str(format!("\"{t}\\sweet-settings.exe\" --sign-in")),
        ),
        (CORE_RUN_VALUE, Value::Str(core_command(target))),
    ];
    write_values(RUN_KEY, &check)
}

/// The sign-in command for the core this install selected. The WAI broker
/// starts its AppContainer core itself.
fn core_command(target: &Path) -> String {
    let wai = std::fs::read_to_string(target.join("core-mode.txt"))
        .is_ok_and(|text| text.trim().eq_ignore_ascii_case("wai"));
    let name = if wai {
        "sweet-core-broker.exe"
    } else {
        "sweet-core-server.exe"
    };
    format!("\"{}\" --serve", target.join(name).display())
}

struct OwnedHandle(windows::Win32::Foundation::HANDLE);

impl Drop for OwnedHandle {
    fn drop(&mut self) {
        if !self.0.is_invalid() {
            unsafe {
                let _ = windows::Win32::Foundation::CloseHandle(self.0);
            }
        }
    }
}

enum SpawnUnelevatedError {
    NoSplitToken,
    Other(String),
}

fn current_process_token() -> Option<OwnedHandle> {
    let mut raw = windows::Win32::Foundation::HANDLE::default();
    unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut raw) }.ok()?;
    Some(OwnedHandle(raw))
}

fn token_has_default_elevation(token: windows::Win32::Foundation::HANDLE) -> bool {
    let mut et = TOKEN_ELEVATION_TYPE::default();
    let mut needed = 0u32;
    let ok = unsafe {
        GetTokenInformation(
            token,
            TokenElevationType,
            Some(&mut et as *mut _ as *mut core::ffi::c_void),
            std::mem::size_of::<TOKEN_ELEVATION_TYPE>() as u32,
            &mut needed,
        )
    };
    ok.is_ok() && et == TokenElevationTypeDefault
}

fn token_user_buf(token: windows::Win32::Foundation::HANDLE) -> Option<Vec<usize>> {
    let mut needed = 0u32;
    let _ = unsafe { GetTokenInformation(token, TokenUser, None, 0, &mut needed) };
    if needed < std::mem::size_of::<TOKEN_USER>() as u32 {
        return None;
    }
    let words = (needed as usize).div_ceil(std::mem::size_of::<usize>());
    let mut buf = vec![0usize; words];
    unsafe {
        GetTokenInformation(
            token,
            TokenUser,
            Some(buf.as_mut_ptr() as *mut core::ffi::c_void),
            (words * std::mem::size_of::<usize>()) as u32,
            &mut needed,
        )
    }
    .ok()?;
    Some(buf)
}

fn same_token_user(
    a: windows::Win32::Foundation::HANDLE,
    b: windows::Win32::Foundation::HANDLE,
) -> bool {
    let (Some(buf_a), Some(buf_b)) = (token_user_buf(a), token_user_buf(b)) else {
        return false;
    };
    let sid_a = unsafe { (*(buf_a.as_ptr() as *const TOKEN_USER)).User.Sid };
    let sid_b = unsafe { (*(buf_b.as_ptr() as *const TOKEN_USER)).User.Sid };
    unsafe { EqualSid(sid_a, sid_b) }.is_ok()
}

/// Runs `exe` with the interactive desktop shell user's non-elevated token.
fn spawn_unelevated(
    exe: &Path,
    args: &[&str],
    wait: bool,
) -> std::result::Result<(), SpawnUnelevatedError> {
    let shell_hwnd = unsafe { GetShellWindow() };
    if shell_hwnd.is_invalid() {
        return Err(SpawnUnelevatedError::Other(
            "対話的なデスクトップシェルが見つかりません".into(),
        ));
    }
    let mut pid = 0u32;
    unsafe { GetWindowThreadProcessId(shell_hwnd, Some(&mut pid)) };
    if pid == 0 {
        return Err(SpawnUnelevatedError::Other(
            "デスクトップシェルのプロセス ID を取得できません".into(),
        ));
    }
    let proc_handle = OwnedHandle(
        unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }
            .map_err(|e| SpawnUnelevatedError::Other(format!("shell process: {e}")))?,
    );
    let mut raw_token = windows::Win32::Foundation::HANDLE::default();
    unsafe { OpenProcessToken(proc_handle.0, TOKEN_DUPLICATE | TOKEN_QUERY, &mut raw_token) }
        .map_err(|e| SpawnUnelevatedError::Other(format!("shell token: {e}")))?;
    let shell_token = OwnedHandle(raw_token);

    let mut raw_primary = windows::Win32::Foundation::HANDLE::default();
    unsafe {
        DuplicateTokenEx(
            shell_token.0,
            TOKEN_ASSIGN_PRIMARY
                | TOKEN_DUPLICATE
                | TOKEN_QUERY
                | TOKEN_ADJUST_DEFAULT
                | TOKEN_ADJUST_SESSIONID,
            None,
            SecurityImpersonation,
            TokenPrimary,
            &mut raw_primary,
        )
    }
    .map_err(|e| SpawnUnelevatedError::Other(format!("duplicate token: {e}")))?;
    let primary = OwnedHandle(raw_primary);

    // Never run user-context helpers through an elevated shell token.
    // On systems without UAC split tokens (EnableLUA=0 or built-in Admin)
    // running as the same user, allow callers to fall back in-process.
    let mut elevation = TOKEN_ELEVATION::default();
    let mut needed = 0u32;
    let ok = unsafe {
        GetTokenInformation(
            primary.0,
            TokenElevation,
            Some(&mut elevation as *mut _ as *mut core::ffi::c_void),
            std::mem::size_of::<TOKEN_ELEVATION>() as u32,
            &mut needed,
        )
    };
    if ok.is_err() || elevation.TokenIsElevated != 0 {
        if ok.is_ok()
            && elevation.TokenIsElevated != 0
            && let Some(cur_token) = current_process_token()
            && token_has_default_elevation(cur_token.0)
            && same_token_user(primary.0, cur_token.0)
        {
            return Err(SpawnUnelevatedError::NoSplitToken);
        }
        return Err(SpawnUnelevatedError::Other(
            "非管理者トークンを取得できませんでした".into(),
        ));
    }

    let mut full_args = Vec::with_capacity(1 + args.len());
    full_args.push(exe.to_string_lossy().into_owned());
    full_args.extend(args.iter().map(|s| (*s).to_string()));
    let mut cmd_wide: Vec<u16> = crate::cli::command_line(&full_args)
        .encode_utf16()
        .chain(Some(0))
        .collect();
    let cwd = HSTRING::from(system_dir("System32").as_os_str());
    let si = STARTUPINFOW {
        cb: std::mem::size_of::<STARTUPINFOW>() as u32,
        ..Default::default()
    };
    let mut pi = PROCESS_INFORMATION::default();
    unsafe {
        CreateProcessWithTokenW(
            primary.0,
            LOGON_WITH_PROFILE,
            &HSTRING::from(exe.as_os_str()),
            Some(PWSTR(cmd_wide.as_mut_ptr())),
            PROCESS_CREATION_FLAGS(CREATE_NO_WINDOW) | CREATE_UNICODE_ENVIRONMENT,
            None,
            &cwd,
            &si,
            &mut pi,
        )
    }
    .map_err(|e| SpawnUnelevatedError::Other(format!("create unelevated process: {e}")))?;

    let _thread = OwnedHandle(pi.hThread);
    let process = OwnedHandle(pi.hProcess);
    if wait {
        unsafe { WaitForSingleObject(process.0, INFINITE) };
        let mut code = 1u32;
        if unsafe { GetExitCodeProcess(process.0, &mut code) }.is_err() {
            return Err(SpawnUnelevatedError::Other(
                "子プロセスの終了コードを取得できませんでした".into(),
            ));
        }
        if code != 0 {
            return Err(SpawnUnelevatedError::Other(format!(
                "終了コード {code} で失敗しました"
            )));
        }
    }
    Ok(())
}

/// Gracefully shuts down the current interactive user's core without elevating
/// `sweet-core-server.exe`.
pub fn stop_core_graceful(target: &Path) {
    let exe = target.join("sweet-core-server.exe");
    if !exe.is_file() {
        return;
    }
    if is_elevated() {
        match spawn_unelevated(&exe, &["--shutdown"], true) {
            Err(SpawnUnelevatedError::NoSplitToken) => {}
            _ => return,
        }
    }
    let _ = Command::new(&exe)
        .arg("--shutdown")
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// Stops the running core before files are replaced or removed. The helper
/// also stops a WAI broker, because both own the same per-user pipe name.
pub fn stop_core(target: &Path) {
    // Run graceful shutdown only under an unelevated token so `sweet-core-server`
    // never touches per-user `%LOCALAPPDATA%` logs as Administrator.
    stop_core_graceful(target);
    // Other signed-in users keep their own broker and core. The installer is
    // elevated, so taskkill can reach them; without this an old core keeps
    // the DLLs and the dictionary mapped after an update or uninstall.
    // Their pending history is not flushed, which is acceptable for this
    // prototype and documented as a limitation.
    for name in CORE_EXES {
        let _ = Command::new(system_dir(r"System32\taskkill.exe"))
            .args(["/F", "/IM", name])
            .creation_flags(CREATE_NO_WINDOW)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    std::thread::sleep(Duration::from_millis(300));
}

/// Stops cores that still run from an executable `copy_files` moved aside.
///
/// A TSF client restarts the core as soon as `stop_core` ends it, so a core
/// can start from the old executable just before it is replaced. That core
/// keeps the per-user pipe, so the new one exits at once and the settings app
/// sees a server image that no longer matches the install.
pub fn stop_stale_core(target: &Path) {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };
    use windows::Win32::System::Threading::{
        PROCESS_NAME_WIN32, PROCESS_TERMINATE, QueryFullProcessImageNameW, TerminateProcess,
    };

    let Ok(snapshot) = (unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) }) else {
        return;
    };
    let mut entry = PROCESSENTRY32W {
        dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
        ..Default::default()
    };
    let mut stopped = false;
    let mut more = unsafe { Process32FirstW(snapshot, &mut entry) }.is_ok();
    while more {
        let len = entry
            .szExeFile
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(entry.szExeFile.len());
        let name = String::from_utf16_lossy(&entry.szExeFile[..len]);
        if is_core_process_name(&name)
            && let Ok(process) = unsafe {
                OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_TERMINATE,
                    false,
                    entry.th32ProcessID,
                )
            }
        {
            let mut buffer = [0u16; 1024];
            let mut size = buffer.len() as u32;
            let image = unsafe {
                QueryFullProcessImageNameW(
                    process,
                    PROCESS_NAME_WIN32,
                    PWSTR(buffer.as_mut_ptr()),
                    &mut size,
                )
            }
            .ok()
            .map(|()| PathBuf::from(String::from_utf16_lossy(&buffer[..size as usize])));
            if image.is_some_and(|image| is_stale_core_image(&image, target)) {
                stopped |= unsafe { TerminateProcess(process, 1) }.is_ok();
            }
            unsafe {
                let _ = CloseHandle(process);
            }
        }
        more = unsafe { Process32NextW(snapshot, &mut entry) }.is_ok();
    }
    unsafe {
        let _ = CloseHandle(snapshot);
    }
    if stopped {
        std::thread::sleep(Duration::from_millis(300));
    }
}

/// The core executables `stop_core` and `stop_stale_core` look for.
const CORE_EXES: [&str; 2] = ["sweet-core-broker.exe", "sweet-core-server.exe"];

/// True for a core image in `target` that `replace_file` renamed to
/// `<name>.<time>.<n>.old`.
fn is_stale_core_image(image: &Path, target: &Path) -> bool {
    let (Some(dir), Some(name)) = (image.parent(), image.file_name()) else {
        return false;
    };
    let name = name.to_string_lossy().to_ascii_lowercase();
    same_dir(dir, target)
        && name.ends_with(".old")
        && CORE_EXES
            .iter()
            .any(|exe| name.starts_with(&format!("{exe}.")))
}

/// True for a Toolhelp process name that may be a core. Windows may report
/// a renamed image by its `.old` name or its original one, so this only
/// checks the stem; the full image path decides.
fn is_core_process_name(name: &str) -> bool {
    CORE_EXES.iter().any(|exe| {
        let stem = exe.trim_end_matches(".exe");
        name.get(..stem.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(stem))
    })
}

fn same_dir(a: &Path, b: &Path) -> bool {
    let clean = |p: &Path| {
        let text = p.to_string_lossy().replace('/', "\\");
        let text = text.strip_prefix(r"\\?\").unwrap_or(&text).to_owned();
        text.trim_end_matches('\\').to_ascii_lowercase()
    };
    clean(a) == clean(b)
}

/// Starts the core selected by `core-mode.txt` at the standard user's
/// integrity level.
pub fn start_core(target: &Path) {
    let wai = std::fs::read_to_string(target.join("core-mode.txt"))
        .is_ok_and(|text| text.trim().eq_ignore_ascii_case("wai"));
    let name = if wai {
        "sweet-core-broker.exe"
    } else {
        "sweet-core-server.exe"
    };
    let exe = target.join(name);
    if !exe.is_file() {
        return;
    }
    if is_elevated() {
        match spawn_unelevated(&exe, &["--serve"], false) {
            Err(SpawnUnelevatedError::NoSplitToken) => {}
            _ => return,
        }
    }
    // A duplicate exits when it loses the per-user lock, so this is safe even
    // if the sign-in task or a TSF already started it.
    let _ = Command::new(exe)
        .arg("--serve")
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
}

/// Lets UWP / AppContainer hosts load the TSF DLLs and read the dictionary.
/// The AppContainer SID only gets read and execute; user data stays private.
pub fn allow_app_container_read(target: &Path) {
    match Command::new(system_dir(r"System32\icacls.exe"))
        .arg(target)
        .args(["/grant", "*S-1-15-2-1:(OI)(CI)RX", "/T", "/C", "/L", "/Q"])
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .output()
    {
        Ok(out) if out.status.success() => {}
        Ok(out) => eprintln!(
            "icacls failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ),
        Err(e) => eprintln!("icacls failed: {e}"),
    }
}

/// Creates `HKLM\<subkey>` if needed and sets `values` in it.
fn write_values(subkey: &str, values: &[(&str, Value)]) -> Result<()> {
    let mut key = HKEY::default();
    unsafe {
        RegCreateKeyExW(
            HKEY_LOCAL_MACHINE,
            &HSTRING::from(subkey),
            None,
            None,
            REG_OPTION_NON_VOLATILE,
            KEY_WRITE,
            None,
            &mut key,
            None,
        )
        .ok()
        .map_err(|e| format!("registry: {e}"))?;
    }
    let r = values.iter().try_for_each(|(n, v)| set_value(key, n, v));
    unsafe {
        let _ = RegCloseKey(key);
    }
    r
}

pub fn unregister_uninstall() -> Result<()> {
    unsafe {
        let _ = RegDeleteTreeW(HKEY_LOCAL_MACHINE, &HSTRING::from(UNINSTALL_KEY));
        let _ = RegDeleteKeyValueW(
            HKEY_LOCAL_MACHINE,
            &HSTRING::from(RUN_KEY),
            &HSTRING::from(UPDATE_CHECK_VALUE),
        );
        let _ = RegDeleteKeyValueW(
            HKEY_LOCAL_MACHINE,
            &HSTRING::from(RUN_KEY),
            &HSTRING::from(CORE_RUN_VALUE),
        );
    }
    if is_installed() {
        Err("アプリの一覧から削除できませんでした".into())
    } else {
        Ok(())
    }
}

/// Runs get-zenz.ps1 from the install directory under an unelevated token,
/// reporting output lines when running directly as the user.
pub fn download_model(target: &Path, model: &str, mut line: impl FnMut(String)) -> Result<()> {
    use std::io::BufRead;
    let script = target.join("get-zenz.ps1");
    let script_arg = script.to_string_lossy().into_owned();
    let ps = system_dir(r"System32\WindowsPowerShell\v1.0\powershell.exe");
    if is_elevated() {
        line("ユーザー権限でモデルをダウンロードしています…".into());
        match spawn_unelevated(
            &ps,
            &[
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                &script_arg,
                "-Model",
                model,
            ],
            true,
        ) {
            Ok(()) => return Ok(()),
            Err(SpawnUnelevatedError::NoSplitToken) => {}
            Err(SpawnUnelevatedError::Other(e)) => {
                return Err(format!("AI 変換モデルのダウンロードに失敗しました: {e}"));
            }
        }
    }
    let mut child = Command::new(ps)
        .args([
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ])
        .arg(&script)
        .args(["-Model", model])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| format!("powershell: {e}"))?;
    let err = child.stderr.take().expect("piped stderr");
    let err_thread = std::thread::spawn(move || {
        std::io::BufReader::new(err)
            .lines()
            .map_while(std::result::Result::ok)
            .collect::<Vec<_>>()
            .join("\n")
    });
    for l in std::io::BufReader::new(child.stdout.take().expect("piped stdout"))
        .lines()
        .map_while(std::result::Result::ok)
    {
        line(l);
    }
    let status = child.wait().map_err(|e| e.to_string())?;
    let stderr = err_thread.join().unwrap_or_default();
    if status.success() {
        Ok(())
    } else {
        Err(if stderr.is_empty() {
            status.to_string()
        } else {
            stderr
        })
    }
}

/// Removes the install directory; files in use go at the next restart.
pub fn remove_files(target: &Path) -> bool {
    let Ok(root_meta) = std::fs::symlink_metadata(target) else {
        return !target.exists();
    };
    if is_link(&root_meta) {
        if std::fs::remove_dir(target).is_ok() || std::fs::remove_file(target).is_ok() {
            return true;
        }
        delete_later(target);
        return false;
    }
    if !root_meta.file_type().is_dir() {
        return std::fs::remove_file(target).is_ok();
    }
    let mut all_gone = true;
    fn walk(dir: &Path, all_gone: &mut bool) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            *all_gone = false;
            return;
        };
        for e in rd {
            let Ok(e) = e else {
                *all_gone = false;
                continue;
            };
            let p = e.path();
            // A junction or symbolic link is removed itself, never what it
            // points at. On metadata failure treat as unsafe and skip.
            let Ok(meta) = std::fs::symlink_metadata(&p) else {
                *all_gone = false;
                continue;
            };
            if is_link(&meta) {
                if std::fs::remove_file(&p).is_err() && std::fs::remove_dir(&p).is_err() {
                    *all_gone = false;
                    delete_later(&p);
                }
            } else if meta.file_type().is_dir() {
                walk(&p, all_gone);
            } else if std::fs::remove_file(&p).is_err() {
                *all_gone = false;
                let moved = move_aside(&p);
                delete_later(&moved);
            }
        }
        if std::fs::remove_dir(dir).is_err() {
            *all_gone = false;
            delete_later(dir);
        }
    }
    walk(target, &mut all_gone);
    if !all_gone && is_elevated() && !is_user_writable_path(target) {
        let cleanup = admin_cleanup_dir_path();
        if std::fs::symlink_metadata(&cleanup).is_ok() {
            delete_later(&cleanup);
        }
    }
    all_gone
}

/// Whether the directory entry is a symbolic link or a mount point (junction).
pub(crate) fn is_link(meta: &std::fs::Metadata) -> bool {
    let ft = meta.file_type();
    if ft.is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::{FileTypeExt, MetadataExt};
        if ft.is_symlink_dir()
            || ft.is_symlink_file()
            || (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT.0 != 0)
        {
            return true;
        }
    }
    false
}

pub(crate) fn has_reparse_ancestor(path: &Path) -> bool {
    let mut cur = PathBuf::new();
    for comp in path.components() {
        cur.push(comp.as_os_str());
        if matches!(
            comp,
            std::path::Component::Prefix(_) | std::path::Component::RootDir
        ) {
            continue;
        }
        match std::fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if is_link(&meta) {
                    return true;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => break,
            Err(_) => return true,
        }
    }
    false
}

fn normalize_win_path(p: &Path) -> String {
    let s = p.to_string_lossy().replace('/', "\\");
    let stripped = s.strip_prefix(r"\\?\").unwrap_or(&s);
    stripped.trim_end_matches('\\').to_ascii_lowercase()
}

fn is_under_dir(path: &Path, dir: &Path) -> bool {
    let p = normalize_win_path(path);
    let d = normalize_win_path(dir);
    !d.is_empty() && (p == d || p.starts_with(&format!("{d}\\")))
}

fn is_user_writable_path(p: &Path) -> bool {
    let mut roots = vec![std::env::temp_dir()];
    for var in ["TEMP", "TMP", "LOCALAPPDATA", "APPDATA"] {
        if let Some(v) = std::env::var_os(var) {
            roots.push(PathBuf::from(v));
        }
    }
    for id in [
        &windows::Win32::UI::Shell::FOLDERID_LocalAppData,
        &windows::Win32::UI::Shell::FOLDERID_RoamingAppData,
        &windows::Win32::UI::Shell::FOLDERID_LocalAppDataLow,
    ] {
        if let Some(d) = known_folder(id) {
            roots.push(d);
        }
    }
    roots.iter().any(|r| is_under_dir(p, r))
}

fn ensure_admin_cleanup_dir() -> Option<PathBuf> {
    #[repr(C)]
    struct AlignedAcl([u32; 128]);

    let dir = admin_cleanup_dir_path();
    let mut admin_sid = [0u8; 68];
    let mut admin_len = admin_sid.len() as u32;
    let mut sys_sid = [0u8; 68];
    let mut sys_len = sys_sid.len() as u32;
    let mut acl = AlignedAcl([0; 128]);
    let mut sd = SECURITY_DESCRIPTOR::default();

    unsafe {
        CreateWellKnownSid(
            WinBuiltinAdministratorsSid,
            None,
            Some(PSID(admin_sid.as_mut_ptr() as *mut _)),
            &mut admin_len,
        )
        .ok()?;
        CreateWellKnownSid(
            WinLocalSystemSid,
            None,
            Some(PSID(sys_sid.as_mut_ptr() as *mut _)),
            &mut sys_len,
        )
        .ok()?;
        let acl_ptr = acl.0.as_mut_ptr() as *mut ACL;
        InitializeAcl(acl_ptr, std::mem::size_of_val(&acl.0) as u32, ACL_REVISION).ok()?;
        let inherit = CONTAINER_INHERIT_ACE | OBJECT_INHERIT_ACE;
        AddAccessAllowedAceEx(
            acl_ptr,
            ACL_REVISION,
            inherit,
            FILE_ALL_ACCESS.0,
            PSID(admin_sid.as_mut_ptr() as *mut _),
        )
        .ok()?;
        AddAccessAllowedAceEx(
            acl_ptr,
            ACL_REVISION,
            inherit,
            FILE_ALL_ACCESS.0,
            PSID(sys_sid.as_mut_ptr() as *mut _),
        )
        .ok()?;
        let p_sd = PSECURITY_DESCRIPTOR(&mut sd as *mut _ as *mut _);
        InitializeSecurityDescriptor(p_sd, 1).ok()?;
        SetSecurityDescriptorDacl(p_sd, true, Some(acl_ptr as *const _), false).ok()?;
        SetSecurityDescriptorControl(p_sd, SE_DACL_PROTECTED, SE_DACL_PROTECTED).ok()?;
        let sa = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: p_sd.0,
            bInheritHandle: false.into(),
        };
        if let Err(e) = CreateDirectoryW(&HSTRING::from(dir.as_os_str()), Some(&sa))
            && e.code() != windows::Win32::Foundation::ERROR_ALREADY_EXISTS.to_hresult()
        {
            return None;
        }
    }
    let meta = std::fs::symlink_metadata(&dir).ok()?;
    if is_link(&meta) || !meta.file_type().is_dir() {
        return None;
    }
    Some(dir)
}

/// Moves a file that is in use (`uninstall.exe` itself, a DLL loaded in a
/// running app) out of the install directory so the install directory can go
/// now. Elevated installs stage into an Admin/SYSTEM-only cleanup directory,
/// never `%TEMP%`.
fn move_aside(p: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU32, Ordering};
    static COUNT: AtomicU32 = AtomicU32::new(0);
    let Some(name) = p.file_name() else {
        return p.to_path_buf();
    };
    let stage_dir = if is_elevated() && !is_user_writable_path(p) {
        let Some(dir) = ensure_admin_cleanup_dir() else {
            return p.to_path_buf();
        };
        dir
    } else if let Some(grandparent) = p.parent().and_then(|d| d.parent()) {
        grandparent.to_path_buf()
    } else {
        return p.to_path_buf();
    };
    let n = COUNT.fetch_add(1, Ordering::Relaxed);
    let mut dst = std::ffi::OsString::from(format!("sweet-ime-removed-{}-{n}-", timestamp()));
    dst.push(name);
    let dst = stage_dir.join(dst);
    if std::fs::rename(p, &dst).is_ok() {
        dst
    } else {
        p.to_path_buf()
    }
}

fn remove_user_tree(path: &Path) {
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return;
    };
    if is_link(&meta) {
        let _ = std::fs::remove_file(path).or_else(|_| std::fs::remove_dir(path));
        return;
    }
    if !meta.file_type().is_dir() {
        let _ = std::fs::remove_file(path);
        return;
    }
    let Ok(rd) = std::fs::read_dir(path) else {
        return;
    };
    for e in rd.flatten() {
        remove_user_tree(&e.path());
    }
    let _ = std::fs::remove_dir(path);
}

/// Per-user settings, learning history and the downloaded model. Never touches
/// per-user directories directly under an elevated token when UAC split tokens
/// are in use.
pub fn remove_user_data() -> Result<()> {
    if is_elevated() {
        let ps = system_dir(r"System32\WindowsPowerShell\v1.0\powershell.exe");
        let script = "\
$ErrorActionPreference='Stop';\
function RmTree([string]$p){\
if(-not(Test-Path -LiteralPath $p)){return};\
$i=Get-Item -LiteralPath $p -Force;\
if($i.Attributes -band [IO.FileAttributes]::ReparsePoint){$i.Delete();return};\
if(-not $i.PSIsContainer){Remove-Item -LiteralPath $p -Force -EA SilentlyContinue;return};\
foreach($c in Get-ChildItem -LiteralPath $p -Force){RmTree $c.FullName};\
$i.Delete()};\
foreach($k in 'ApplicationData','LocalApplicationData'){\
$d=[Environment]::GetFolderPath($k);\
if($d){RmTree (Join-Path $d 'SweetIME')}}";
        match spawn_unelevated(
            &ps,
            &["-NoProfile", "-NonInteractive", "-Command", script],
            true,
        ) {
            Ok(()) => return Ok(()),
            Err(SpawnUnelevatedError::NoSplitToken) => {}
            Err(SpawnUnelevatedError::Other(e)) => {
                return Err(format!("設定と学習データの削除に失敗しました: {e}"));
            }
        }
    }
    for id in [
        &windows::Win32::UI::Shell::FOLDERID_RoamingAppData,
        &windows::Win32::UI::Shell::FOLDERID_LocalAppData,
    ] {
        if let Some(d) = known_folder(id) {
            remove_user_tree(&d.join("SweetIME"));
        }
    }
    Ok(())
}

/// Opens the settings app without elevation.
pub fn open_settings(target: &Path) {
    let exe = target.join("sweet-settings.exe");
    if is_elevated() && spawn_unelevated(&exe, &[], false).is_ok() {
        return;
    }
    let _ = Command::new(system_dir("explorer.exe")).arg(exe).spawn();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("sweet-setup-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn copy_replace_and_remove() {
        let target = temp("copy");
        let files = vec![
            Entry {
                name: "system.dict".into(),
                data: vec![1; 1000],
            },
            Entry {
                name: r"x64\sweet_tsf.dll".into(),
                data: vec![2; 10],
            },
        ];
        copy_files(&files, &target).unwrap();
        assert_eq!(
            std::fs::read(target.join(r"x64\sweet_tsf.dll")).unwrap(),
            vec![2; 10]
        );
        // Overwrite while the file is open (as a loaded DLL would be).
        let held = std::fs::File::open(target.join("system.dict")).unwrap();
        let files2 = vec![Entry {
            name: "system.dict".into(),
            data: vec![3; 5],
        }];
        copy_files(&files2, &target).unwrap();
        assert_eq!(
            std::fs::read(target.join("system.dict")).unwrap(),
            vec![3; 5]
        );
        drop(held);
        write_uninstaller(&target).unwrap();
        // An update names a new core; the previous one is removed.
        let core = |v: &str| Entry {
            name: format!(r"x64\sweet_tsf_core-{v}.dll"),
            data: vec![4; 8],
        };
        let txt = |v: &str| Entry {
            name: r"x64\core.txt".into(),
            data: format!("sweet_tsf_core-{v}.dll").into_bytes(),
        };
        copy_files(&[core("0.1.0"), txt("0.1.0")], &target).unwrap();
        copy_files(&[core("0.2.0"), txt("0.2.0")], &target).unwrap();
        assert!(!target.join(r"x64\sweet_tsf_core-0.1.0.dll").exists());
        assert!(target.join(r"x64\sweet_tsf_core-0.2.0.dll").exists());
        assert!(target.join("uninstall.exe").exists());
        assert!(remove_files(&target) || !target.join("system.dict").exists());
        assert!(!target.join("system.dict").exists());
    }

    #[test]
    fn stale_core_images_are_renamed_cores_in_the_install_folder() {
        let target = Path::new(r"C:\Program Files\SweetIME");
        let stale = |p: &str| is_stale_core_image(Path::new(p), target);
        assert!(stale(
            r"C:\Program Files\SweetIME\sweet-core-broker.exe.1797593628043.0.old"
        ));
        assert!(stale(
            r"\\?\c:\program files\sweetime\SWEET-CORE-SERVER.EXE.1.2.old"
        ));
        assert!(!stale(r"C:\Program Files\SweetIME\sweet-core-broker.exe"));
        assert!(!stale(r"C:\Program Files\SweetIME\sweet_tsf.dll.1.0.old"));
        assert!(!stale(r"C:\Other\sweet-core-broker.exe.1.0.old"));
    }

    #[test]
    fn core_process_names_include_renamed_images() {
        assert!(is_core_process_name("sweet-core-broker.exe"));
        assert!(is_core_process_name("SWEET-CORE-SERVER.EXE"));
        assert!(is_core_process_name(
            "sweet-core-broker.exe.1797593628043.0.old"
        ));
        assert!(!is_core_process_name("sweet-settings.exe"));
        assert!(!is_core_process_name("sweet-core"));
    }

    #[test]
    fn sign_in_command_follows_core_mode() {
        let target = temp("core-mode");
        std::fs::create_dir_all(&target).unwrap();
        assert!(core_command(&target).ends_with("sweet-core-server.exe\" --serve"));
        std::fs::write(target.join("core-mode.txt"), "wai\n").unwrap();
        assert!(core_command(&target).contains("sweet-core-broker.exe"));
        let _ = std::fs::remove_dir_all(&target);
    }

    #[test]
    fn shortcut_with_japanese_name() {
        let dir = temp("lnk");
        std::fs::create_dir_all(&dir).unwrap();
        let lnk = dir.join("Sweet IME の設定.lnk");
        save_shortcut(&lnk, &dir.join("sweet-settings.exe"), &dir).unwrap();
        assert!(lnk.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn remove_files_does_not_follow_directory_links() {
        let dir = temp("links");
        let target = temp("links-target");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("keep.txt"), b"keep").unwrap();
        let link = dir.join("link");
        // Creating links needs Developer Mode or elevation on Windows; skip
        // where it is not available.
        if std::os::windows::fs::symlink_dir(&target, &link).is_err() {
            let _ = std::fs::remove_dir_all(&dir);
            let _ = std::fs::remove_dir_all(&target);
            return;
        }
        std::fs::write(dir.join("file.txt"), b"x").unwrap();
        assert!(remove_files(&dir));
        assert!(target.join("keep.txt").exists());
        assert!(!dir.exists());
        let _ = std::fs::remove_dir_all(&target);
    }

    #[test]
    fn moves_a_loaded_dll_out_of_the_install_directory() {
        use windows::Win32::Foundation::FreeLibrary;
        use windows::Win32::System::LibraryLoader::LoadLibraryW;
        let dir = temp("in-use");
        std::fs::create_dir_all(&dir).unwrap();
        let dll = dir.join("loaded.dll");
        std::fs::copy(system_dir(r"System32\version.dll"), &dll).unwrap();
        let module = unsafe { LoadLibraryW(&HSTRING::from(dll.as_os_str())) }.unwrap();
        // A mapped image cannot be deleted, only renamed.
        assert!(std::fs::remove_file(&dll).is_err());
        let moved = move_aside(&dll);
        assert_ne!(moved, dll);
        assert!(!dll.exists() && moved.exists());
        std::fs::remove_dir(&dir).unwrap();
        unsafe {
            let _ = FreeLibrary(module);
        }
        std::fs::remove_file(&moved).unwrap();
    }

    #[test]
    fn old_backup_path_preserves_full_filename_without_clobbering_multi_dot() {
        let a = old_backup_path(Path::new(r"C:\SweetIME\sweet.tsf.dll"));
        let b = old_backup_path(Path::new(r"C:\SweetIME\sweet.tsf.dll"));
        let a_str = a.to_string_lossy();
        let b_str = b.to_string_lossy();
        assert!(a_str.starts_with(r"C:\SweetIME\sweet.tsf.dll."));
        assert!(a_str.ends_with(".old"));
        assert_ne!(a, b);
        assert!(b_str.starts_with(r"C:\SweetIME\sweet.tsf.dll."));

        let no_ext = old_backup_path(Path::new(r"C:\SweetIME\LICENSE"));
        assert!(
            no_ext
                .to_string_lossy()
                .starts_with(r"C:\SweetIME\LICENSE.")
        );
        assert!(no_ext.to_string_lossy().ends_with(".old"));
    }

    #[test]
    fn user_writable_path_check_catches_temp_and_appdata() {
        assert!(is_user_writable_path(&std::env::temp_dir().join("foo.log")));
        assert!(!is_user_writable_path(&target_dir().join("uninstall.exe")));
    }

    #[test]
    fn remove_files_rejects_root_directory_link() {
        let dir = temp("root-link");
        let victim = temp("root-link-victim");
        std::fs::create_dir_all(&victim).unwrap();
        std::fs::write(victim.join("keep.txt"), b"keep").unwrap();
        if std::os::windows::fs::symlink_dir(&victim, &dir).is_err() {
            let _ = std::fs::remove_dir_all(&victim);
            return;
        }
        assert!(remove_files(&dir));
        assert!(victim.join("keep.txt").exists());
        assert!(!dir.exists());
        let _ = std::fs::remove_dir_all(&victim);
    }
}
