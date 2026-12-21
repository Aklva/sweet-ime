//! Update check against GitHub Releases and installation on Windows, macOS,
//! and Linux installs from the release archive.
//!
//! Requests go through `curl`, which ships with Windows 10 and later and is
//! on the PATH of the Linux package.

use std::cmp::Ordering;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use sweet_engine::paths;
use sweet_ui::eframe::egui;

#[cfg(not(any(windows, target_os = "macos")))]
mod linux;
#[cfg(test)]
mod tests;
mod verify;

#[cfg(not(any(windows, target_os = "macos")))]
use linux::install_linux;
#[cfg(not(any(windows, target_os = "macos")))]
pub use linux::{
    NotifyChoice, linux_diagnostics, linux_install, notify, rehearse_linux_install, try_pkexec,
};
use verify::{Manifest, fetch_manifest, verify_asset};
#[cfg(windows)]
use verify::{expected_hash, sha256_reader};

const REPO: &str = "frost-1256/sweet-ime";
/// The largest GitHub Releases JSON payload the updater reads.
const MAX_API_BYTES: u64 = 8 * 1024 * 1024;
/// The largest installer or archive the updater downloads.
const MAX_INSTALLER_BYTES: u64 = 512 * 1024 * 1024;
/// The release asset that updates this platform.
pub fn installer() -> String {
    #[cfg(windows)]
    return "SweetIME-Setup.exe".into();
    #[cfg(target_os = "macos")]
    return "SweetIME-macOS.zip".into();
    #[cfg(not(any(windows, target_os = "macos")))]
    format!("SweetIME-Linux-{}.tar.gz", std::env::consts::ARCH)
}
/// The running version. Debug and Linux pre-release builds can pretend to be
/// another one with `SWEET_UPDATE_CURRENT` to try the update flow.
pub fn current() -> String {
    current_from(
        env!("CARGO_PKG_VERSION"),
        cfg!(debug_assertions),
        cfg!(target_os = "linux"),
        std::env::var("SWEET_UPDATE_CURRENT").ok().as_deref(),
    )
}

fn current_from(pkg: &str, debug: bool, linux: bool, override_ver: Option<&str>) -> String {
    if (debug || (linux && is_prerelease(pkg)))
        && let Some(v) = override_ver.map(str::trim).filter(|v| valid_tag(v))
    {
        return v.trim_start_matches('v').to_string();
    }
    pkg.to_string()
}

/// Whether this is a pre-release build, which shows debugging tools on Linux.
#[cfg(not(any(windows, target_os = "macos")))]
pub fn is_prerelease_build() -> bool {
    is_prerelease(env!("CARGO_PKG_VERSION"))
}

/// A published release.
#[derive(Clone, Debug)]
pub struct Release {
    /// The release tag, such as `v1.2.3`.
    pub tag: String,
    /// Version without the leading `v`.
    pub version: String,
    pub notes: String,
    pub page: String,
    pub installer: Option<Asset>,
}

#[derive(Clone, Debug)]
pub struct Asset {
    pub url: String,
    /// The release asset's file name, as listed in `SHA256SUMS`.
    pub name: String,
    pub size: u64,
    pub sha256: Option<String>,
}

/// `1.2.3` style version as numbers; a pre-release suffix is ignored.
fn parse_version(v: &str) -> Vec<u64> {
    let v = v.trim().trim_start_matches('v');
    let core = v.split(['-', '+']).next().unwrap_or("");
    core.split('.').map(|p| p.parse().unwrap_or(0)).collect()
}

/// Orders versions by Semantic Versioning precedence: `1.0.0-beta.2` <
/// `1.0.0-beta.10` < `1.0.0`. Build metadata after `+` is ignored.
fn compare_versions(a: &str, b: &str) -> Ordering {
    fn split(v: &str) -> (Vec<u64>, Option<&str>) {
        let v = v.trim().trim_start_matches('v');
        let v = v.split('+').next().unwrap_or("");
        match v.split_once('-') {
            Some((core, pre)) => (parse_version(core), Some(pre)),
            None => (parse_version(v), None),
        }
    }
    let ((mut x, pa), (mut y, pb)) = (split(a), split(b));
    let n = x.len().max(y.len());
    x.resize(n, 0);
    y.resize(n, 0);
    x.cmp(&y).then_with(|| match (pa, pb) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Greater,
        (Some(_), None) => Ordering::Less,
        (Some(p), Some(q)) => compare_prerelease(p, q),
    })
}

/// Dot-separated identifiers: numbers compare numerically and sort before
/// words, and a longer list wins when one is a prefix of the other.
fn compare_prerelease(a: &str, b: &str) -> Ordering {
    let (mut ia, mut ib) = (a.split('.'), b.split('.'));
    loop {
        let order = match (ia.next(), ib.next()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(x), Some(y)) => match (x.parse::<u64>(), y.parse::<u64>()) {
                (Ok(m), Ok(n)) => m.cmp(&n),
                (Ok(_), Err(_)) => Ordering::Less,
                (Err(_), Ok(_)) => Ordering::Greater,
                (Err(_), Err(_)) => x.cmp(y),
            },
        };
        if order != Ordering::Equal {
            return order;
        }
    }
}

/// Which releases the update check offers. Each channel includes the more
/// stable ones before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Channel {
    Stable,
    Beta,
    Alpha,
}

impl Channel {
    pub const ALL: [Channel; 3] = [Channel::Stable, Channel::Beta, Channel::Alpha];

    pub fn label(self) -> &'static str {
        match self {
            Channel::Stable => "正式版",
            Channel::Beta => "ベータ版",
            Channel::Alpha => "アルファ版",
        }
    }

    fn key(self) -> &'static str {
        match self {
            Channel::Stable => "stable",
            Channel::Beta => "beta",
            Channel::Alpha => "alpha",
        }
    }

    fn parse(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.key() == key)
    }

    /// The channel a version is published on: alpha pre-releases on alpha,
    /// other pre-releases (beta, rc) on beta.
    pub fn of(version: &str) -> Self {
        let version = version.trim().trim_start_matches('v');
        match version.split('+').next().unwrap_or("").split_once('-') {
            None => Channel::Stable,
            Some((_, pre)) if pre.starts_with("alpha") => Channel::Alpha,
            Some(_) => Channel::Beta,
        }
    }

    pub fn offers(self, version: &str) -> bool {
        Channel::of(version) <= self
    }
}

/// Whether `latest` is a newer version than `current`.
pub fn is_newer(latest: &str, current: &str) -> bool {
    compare_versions(latest, current) == Ordering::Greater
}

fn is_prerelease(version: &str) -> bool {
    version.split('+').next().unwrap_or_default().contains('-')
}

pub(crate) fn curl() -> std::process::Command {
    #[cfg(windows)]
    let mut command = crate::system::hidden_command(crate::system::windows_system_exe("curl.exe"));
    #[cfg(target_os = "macos")]
    let mut command = std::process::Command::new("/usr/bin/curl");
    #[cfg(not(any(windows, target_os = "macos")))]
    let mut command = crate::system::curl();
    sweet_engine::net::secure_curl(&mut command);
    command
}

pub(crate) fn drain_stderr(stderr: std::process::ChildStderr) -> String {
    use std::io::Read;
    const MAX_STDERR_BYTES: u64 = 8 * 1024;
    let mut buf = Vec::new();
    let _ = stderr.take(MAX_STDERR_BYTES).read_to_end(&mut buf);
    String::from_utf8_lossy(&buf).trim().to_string()
}

fn run(c: &mut std::process::Command) -> Result<Vec<u8>, String> {
    use std::io::Read;

    let mut child = c
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("curl を実行できません: {e}"))?;
    let stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let err_handle = std::thread::spawn(move || drain_stderr(stderr));
    let mut out = Vec::new();
    let read_res = stdout.take(MAX_API_BYTES + 1).read_to_end(&mut out);
    if out.len() as u64 > MAX_API_BYTES {
        let _ = child.kill();
        let _ = child.wait();
        let _ = err_handle.join();
        return Err("応答が大きすぎます".into());
    }
    let status = child
        .wait()
        .map_err(|e| format!("curl を実行できません: {e}"))?;
    let err = err_handle.join().unwrap_or_default();
    read_res.map_err(|e| format!("応答を読めません: {e}"))?;
    if !status.success() {
        return Err(format!("通信に失敗しました: {err}"));
    }
    Ok(out)
}

/// Parses the `releases/latest` API response.
fn parse_release(json: &[u8]) -> Result<Release, String> {
    let v: serde_json::Value =
        serde_json::from_slice(json).map_err(|e| format!("応答を読めません: {e}"))?;
    if v["draft"].as_bool().unwrap_or(false) || v["prerelease"].as_bool().unwrap_or(false) {
        return Err("正式版が見つかりませんでした".into());
    }
    let release = release_from(&v)?;
    if !Channel::Stable.offers(&release.version) {
        return Err("正式版が見つかりませんでした".into());
    }
    Ok(release)
}

/// The newest published release on `channel` in a `releases` API response,
/// preferring one with the installer of this platform.
fn newest_release(json: &[u8], channel: Channel) -> Result<Release, String> {
    let v: serde_json::Value =
        serde_json::from_slice(json).map_err(|e| format!("応答を読めません: {e}"))?;
    let releases: Vec<Release> = v
        .as_array()
        .ok_or("応答にリリースの一覧がありません")?
        .iter()
        .filter(|r| !r["draft"].as_bool().unwrap_or(false))
        .filter_map(|r| release_from(r).ok())
        .filter(|r| channel.offers(&r.version))
        .collect();
    let newest = |with_installer: bool| {
        releases
            .iter()
            .filter(|r| !with_installer || r.installer.is_some())
            .max_by(|a, b| compare_versions(&a.version, &b.version))
            .cloned()
    };
    newest(true)
        .or_else(|| newest(false))
        .ok_or_else(|| "リリースがありません".into())
}

fn release_from(v: &serde_json::Value) -> Result<Release, String> {
    let tag = v["tag_name"]
        .as_str()
        .ok_or("応答にバージョンがありません")?;
    if !valid_tag(tag) {
        return Err("リリースのタグが不正です".into());
    }
    let name = installer();
    let expected_url = format!("https://github.com/{REPO}/releases/download/{tag}/{name}");
    let installer = v["assets"].as_array().into_iter().flatten().find_map(|a| {
        let url = a["browser_download_url"].as_str()?;
        if a["name"].as_str()? != name || url != expected_url {
            return None;
        }
        Some(Asset {
            url: url.to_string(),
            name: name.clone(),
            size: a["size"].as_u64().unwrap_or(0),
            sha256: a["digest"]
                .as_str()
                .and_then(|d| d.strip_prefix("sha256:"))
                .map(str::to_ascii_lowercase),
        })
    });
    Ok(Release {
        tag: tag.to_string(),
        version: tag.trim_start_matches('v').to_string(),
        notes: v["body"].as_str().unwrap_or("").trim().to_string(),
        page: format!("https://github.com/{REPO}/releases/tag/{tag}"),
        installer,
    })
}

/// A release tag that is safe to put in a URL and a file name: `vX.Y.Z` with
/// an optional `-pre.release` suffix. The version is never used as a path
/// component any more, but the tag still builds the download URL.
fn valid_tag(tag: &str) -> bool {
    let rest = tag.strip_prefix('v').unwrap_or(tag);
    let (core, pre) = match rest.split_once('-') {
        Some((core, pre)) => (core, Some(pre)),
        None => (rest, None),
    };
    let mut parts = core.split('.');
    let (Some(major), Some(minor), Some(patch), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    let numeric = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    if !numeric(major) || !numeric(minor) || !numeric(patch) {
        return false;
    }
    pre.is_none_or(|pre| {
        !pre.is_empty()
            && pre
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'-')
    })
}

/// Fetches the newest release on `channel`.
pub fn fetch_latest(channel: Channel) -> Result<Release, String> {
    match channel {
        Channel::Stable => parse_release(&get(&format!(
            "https://api.github.com/repos/{REPO}/releases/latest"
        ))?),
        _ => newest_release(
            &get(&format!(
                "https://api.github.com/repos/{REPO}/releases?per_page=30"
            ))?,
            channel,
        ),
    }
}

fn get(url: &str) -> Result<Vec<u8>, String> {
    run(curl().args([
        "-q",
        "-fsSL",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--connect-timeout",
        "15",
        "--max-time",
        "20",
        "--max-redirs",
        "5",
        "--max-filesize",
        "8388608",
        "-H",
        "Accept: application/vnd.github+json",
        "-H",
        "User-Agent: sweet-ime-updater",
        "--",
        url,
    ]))
}

/// How many times [`get_release_file`] tries one file.
const RELEASE_FILE_ATTEMPTS: usize = 3;

/// Downloads a small release file (the signed manifest and its signatures).
/// The release host can be much slower than the API on some networks
/// (#342), so this allows more time than [`get`] and tries again after a
/// failure.
fn get_release_file(url: &str) -> Result<Vec<u8>, String> {
    retry(RELEASE_FILE_ATTEMPTS, Duration::from_secs(2), || {
        run(curl().args(release_file_args(url)))
    })
}

/// Calls `attempt` until it succeeds, at most `attempts` times, and returns
/// the last result. Each call starts from nothing: curl's own `--retry`
/// would append the retried body to the bytes already written to stdout.
fn retry<T>(
    attempts: usize,
    delay: Duration,
    mut attempt: impl FnMut() -> Result<T, String>,
) -> Result<T, String> {
    let mut result = attempt();
    for _ in 1..attempts {
        if result.is_ok() {
            break;
        }
        std::thread::sleep(delay);
        result = attempt();
    }
    result
}

fn release_file_args(url: &str) -> [&str; 18] {
    [
        "-q",
        "-fsSL",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--connect-timeout",
        "15",
        "--max-time",
        "120",
        "--max-redirs",
        "5",
        "--max-filesize",
        "1048576",
        "-H",
        "User-Agent: sweet-ime-updater",
        "--",
        url,
    ]
}

/// Opens the downloaded Windows installer with `FILE_SHARE_READ` only (blocking
/// write, delete, and rename by other processes), verifies its size and SHA-256
/// through that handle, and returns the handle so it stays locked across
/// `CreateProcess` in [`launch`].
#[cfg(windows)]
fn verify_and_lock_windows_asset(
    asset: &Asset,
    path: &Path,
    manifest: Option<&Manifest>,
) -> Result<std::fs::File, String> {
    use std::os::windows::fs::OpenOptionsExt;

    const FILE_SHARE_READ: u32 = 0x1;
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(path)
        .map_err(|e| format!("インストーラーを開けません: {e}"))?;
    let size = file.metadata().map(|m| m.len()).unwrap_or(0);
    if asset.size != 0 && size != asset.size {
        return Err(format!(
            "ダウンロードしたファイルのサイズが違います({size} / {} バイト)",
            asset.size
        ));
    }
    let want = expected_hash(asset, manifest)?;
    let got = sha256_reader(&mut file).map_err(|e| e.to_string())?;
    if got != want {
        return Err("ダウンロードしたファイルのハッシュが一致しません".into());
    }
    Ok(file)
}

/// Downloads the installer into the temporary directory and checks it.
fn download(asset: &Asset, dest: &Path, manifest: Option<&Manifest>) -> Result<PathBuf, String> {
    use std::io::{Read, Write};

    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("更新用フォルダーを作れません: {e}"))?;
    }
    let _ = std::fs::remove_file(dest);
    let max = if asset.size == 0 {
        MAX_INSTALLER_BYTES
    } else {
        asset.size.min(MAX_INSTALLER_BYTES)
    };
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(dest)
        .map_err(|e| format!("更新ファイルを作れません: {e}"))?;
    let mut child = curl()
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
            "900",
            "--max-redirs",
            "5",
            "--max-filesize",
        ])
        .arg(max.to_string())
        .args(["--", &asset.url])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| format!("curl を実行できません: {e}"))?;
    let mut stdout = child.stdout.take().expect("piped stdout");
    let stderr = child.stderr.take().expect("piped stderr");
    let err_handle = std::thread::spawn(move || drain_stderr(stderr));
    let mut buf = vec![0u8; 64 * 1024];
    let mut written: u64 = 0;
    let stream_err = loop {
        match stdout.read(&mut buf) {
            Ok(0) => break None,
            Ok(n) => {
                written = written.saturating_add(n as u64);
                if written > max {
                    break Some("ダウンロードしたファイルが大きすぎます".to_string());
                }
                if let Err(e) = file.write_all(&buf[..n]) {
                    break Some(format!("ダウンロードファイルを保存できません: {e}"));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => break Some(format!("ダウンロードに失敗しました: {e}")),
        }
    };
    drop(file);
    if let Some(err_msg) = stream_err {
        let _ = child.kill();
        let _ = child.wait();
        let _ = err_handle.join();
        let _ = std::fs::remove_file(dest);
        return Err(err_msg);
    }
    let status = child
        .wait()
        .map_err(|e| format!("curl を実行できません: {e}"))?;
    let stderr_msg = err_handle.join().unwrap_or_default();
    if !status.success() {
        let _ = std::fs::remove_file(dest);
        return Err(format!("通信に失敗しました: {stderr_msg}"));
    }
    if let Err(e) = verify_asset(asset, dest, manifest) {
        let _ = std::fs::remove_file(dest);
        return Err(e);
    }
    Ok(dest.to_path_buf())
}

#[cfg(windows)]
fn create_ready_event() -> Result<(windows::Win32::Foundation::HANDLE, String), String> {
    use std::hash::{BuildHasher, Hasher};
    use windows::Win32::Foundation::{CloseHandle, ERROR_ALREADY_EXISTS, GetLastError};
    use windows::Win32::System::Threading::CreateEventW;
    use windows::core::HSTRING;

    for _ in 0..8 {
        let random = std::collections::hash_map::RandomState::new()
            .build_hasher()
            .finish();
        let name = format!(
            "Local\\SweetImeUpdateReady-{}-{random:016x}",
            std::process::id()
        );
        let wide = HSTRING::from(&name);
        let handle = unsafe { CreateEventW(None, true, false, &wide) }
            .map_err(|e| format!("インストーラーを起動できません: {e}"))?;
        if unsafe { GetLastError() } == ERROR_ALREADY_EXISTS {
            unsafe {
                let _ = CloseHandle(handle);
            }
            continue;
        }
        return Ok((handle, name));
    }
    Err("インストーラーの準備イベントを作成できません".into())
}

/// Starts the downloaded installer in update mode. Keeps `lock` (`FILE_SHARE_READ`
/// only) held until the child signals `--ready-event` after locking itself and
/// verifying its own payload, preventing any TOCTOU swap before elevation.
#[cfg(windows)]
fn launch(installer: &Path, lock: std::fs::File, expected: &str) -> Result<(), String> {
    use std::time::Instant;
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows::Win32::System::Threading::WaitForSingleObject;

    struct EventHandle(windows::Win32::Foundation::HANDLE);
    impl Drop for EventHandle {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    let (event, event_name) = create_ready_event()?;
    let event = EventHandle(event);
    let mut child = std::process::Command::new(installer)
        .arg("--update")
        .arg("--expected-sha256")
        .arg(expected)
        .arg("--ready-event")
        .arg(&event_name)
        .spawn()
        .map_err(|e| format!("インストーラーを起動できません: {e}"))?;

    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        if unsafe { WaitForSingleObject(event.0, 50) } == WAIT_OBJECT_0 {
            drop(lock);
            return Ok(());
        }
        match child.try_wait() {
            Ok(Some(status)) => {
                return Err(format!("インストーラーが準備前に終了しました ({status})"));
            }
            Ok(None) if Instant::now() >= deadline => {
                if unsafe { WaitForSingleObject(event.0, 0) } == WAIT_OBJECT_0 {
                    drop(lock);
                    return Ok(());
                }
                let _ = child.kill();
                let _ = child.wait();
                return Err("インストーラーの起動がタイムアウトしました".into());
            }
            Ok(None) => {}
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("インストーラーの状態を確認できません: {e}"));
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn install_macos(asset: &Asset, archive: &Path, manifest: Option<&Manifest>) -> Result<(), String> {
    let archive = download(asset, archive, manifest)?;
    let output = std::process::Command::new("/bin/bash")
        .arg("-c")
        .arg(include_str!("../../../macos/install.sh"))
        .args(["sweet-ime-install", "--archive"])
        .arg(archive)
        .output()
        .map_err(|e| format!("インストーラーを起動できません: {e}"))?;
    if output.status.success() {
        Ok(())
    } else {
        let message = String::from_utf8_lossy(&output.stderr);
        Err(format!("アップデートに失敗しました: {}", message.trim()))
    }
}

// --- Remembered state (last check, skipped version) ---

#[derive(Default)]
pub struct Remembered {
    pub last_check: u64,
    pub skip: String,
    /// The channel the user chose.
    pub channel: Option<Channel>,
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// An unpredictable, per-update staging folder in the temporary directory.
/// The name must not be guessable: another local user on a shared `/tmp`
/// could otherwise pre-create it and redirect the download.
fn staging_dir() -> std::path::PathBuf {
    use std::hash::{BuildHasher, Hasher};
    let r1 = std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish();
    let r2 = std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish();
    std::env::temp_dir().join(format!("sweet-ime-update-{r1:016x}{r2:016x}"))
}

struct StagingDir {
    path: Option<PathBuf>,
}

impl StagingDir {
    fn create() -> std::io::Result<Self> {
        for _ in 0..8 {
            let dir = staging_dir();
            match create_staging_dir(&dir) {
                Ok(()) => return Ok(Self { path: Some(dir) }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "could not allocate a fresh staging folder",
        ))
    }

    fn path(&self) -> &Path {
        self.path.as_deref().expect("staging dir already kept")
    }

    #[cfg(windows)]
    fn keep(&mut self) {
        self.path = None;
    }
}

impl Drop for StagingDir {
    fn drop(&mut self) {
        if let Some(dir) = self.path.take() {
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

/// Creates the staging folder, failing if anything already exists at the
/// path. On Unix only the user can enter it.
fn create_staging_dir(dir: &std::path::Path) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        let mut builder = std::fs::DirBuilder::new();
        builder.mode(0o700);
        builder.create(dir)
    }
    #[cfg(not(unix))]
    {
        std::fs::DirBuilder::new().create(dir)
    }
}

impl Remembered {
    pub fn load() -> Self {
        let state = paths::load_update_state();
        Self {
            last_check: state.last_check,
            skip: state.skip,
            channel: state.channel.as_deref().and_then(Channel::parse),
        }
    }

    fn save(&self) {
        let state = sweet_engine::config_toml::UpdateState {
            last_check: self.last_check,
            skip: self.skip.clone(),
            channel: self.channel.map(|c| c.key().to_owned()),
        };
        let _ = paths::save_update_state(&state);
    }

    /// Whether a background check is due (at most about once a day).
    #[cfg(not(target_os = "macos"))]
    pub fn due(&self) -> bool {
        now().saturating_sub(self.last_check) >= Duration::from_secs(20 * 3600).as_secs()
    }

    /// The channel to check: by default the one of the running build, so a
    /// beta updates to the next beta and a release stays on releases.
    pub fn channel(&self) -> Channel {
        self.channel
            .unwrap_or_else(|| Channel::of(env!("CARGO_PKG_VERSION")))
    }

    /// Reloads, changes one field, and saves, so a long-running check or a
    /// notification cannot write back an older channel or skip value.
    fn update(&mut self, f: impl FnOnce(&mut Self)) {
        let mut current = Self::load();
        f(&mut current);
        current.save();
        *self = current;
    }

    pub fn checked(&mut self) {
        self.update(|r| r.last_check = now());
    }

    pub fn set_channel(&mut self, channel: Channel) {
        self.update(|r| r.channel = Some(channel));
    }

    #[cfg(not(target_os = "macos"))]
    pub fn skip(&mut self, version: &str) {
        self.update(|r| r.skip = version.to_string());
    }

    /// Forgets the last check and the skipped version for a test run.
    #[cfg(not(any(windows, target_os = "macos")))]
    pub fn reset_check(&mut self) {
        self.update(|r| {
            r.last_check = 0;
            r.skip.clear();
        });
    }
}

// --- UI state machine ---

pub enum State {
    Idle,
    Checking,
    UpToDate,
    Available(Release),
    Downloading(Release),
    /// The installer is running; the caller should close.
    #[cfg(windows)]
    Launched,
    #[cfg(not(windows))]
    Installed,
    Failed(String),
}

enum Event {
    Checked(Result<Release, String>),
    #[cfg(windows)]
    Launched(Result<(), String>),
    #[cfg(not(windows))]
    Installed(Result<(), String>),
}

pub struct Updater {
    pub state: State,
    /// The channel to check (see [`Remembered::channel`]).
    pub channel: Channel,
    rx: Option<Receiver<Event>>,
    download_path: Option<(PathBuf, u64)>,
    /// Set by the install worker once the signed manifest is verified.
    manifest_ready: Arc<AtomicBool>,
}

impl Updater {
    pub fn new() -> Self {
        Self {
            state: State::Idle,
            channel: Remembered::load().channel(),
            rx: None,
            download_path: None,
            manifest_ready: Arc::default(),
        }
    }

    /// Starts with a known release (from a check done before the window opened).
    #[cfg(not(target_os = "macos"))]
    pub fn with_release(r: Release) -> Self {
        Self {
            state: State::Available(r),
            channel: Remembered::load().channel(),
            rx: None,
            download_path: None,
            manifest_ready: Arc::default(),
        }
    }

    pub fn busy(&self) -> bool {
        matches!(self.state, State::Checking | State::Downloading(_))
    }

    pub fn check(&mut self, ctx: &egui::Context) {
        if self.busy() {
            return;
        }
        self.start_check(ctx);
    }

    pub fn select_channel(&mut self, channel: Channel, ctx: &egui::Context) {
        if matches!(self.state, State::Downloading(_)) {
            return;
        }
        self.channel = channel;
        Remembered::load().set_channel(channel);
        // Replacing the receiver discards any result from the old channel.
        self.start_check(ctx);
    }

    fn start_check(&mut self, ctx: &egui::Context) {
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        let channel = self.channel;
        std::thread::spawn(move || {
            let _ = tx.send(Event::Checked(fetch_latest(channel)));
            ctx.request_repaint();
        });
        self.rx = Some(rx);
        self.state = State::Checking;
    }

    /// Downloads and launches the installer of the available release.
    pub fn install(&mut self, ctx: &egui::Context) {
        let State::Available(r) = &self.state else {
            return;
        };
        let Some(asset) = r.installer.clone() else {
            self.state = State::Failed("このリリースにはインストーラーがありません".into());
            return;
        };
        let r = r.clone();
        let tag = r.tag.clone();
        let staging = match StagingDir::create() {
            Ok(dir) => dir,
            Err(e) => {
                self.state = State::Failed(format!("更新用フォルダーを作れません: {e}"));
                return;
            }
        };
        let dest = staging.path().join(installer());
        self.download_path = Some((dest.clone(), asset.size));
        let manifest_ready = Arc::new(AtomicBool::new(false));
        self.manifest_ready = manifest_ready.clone();
        let (tx, rx) = channel();
        let ctx2 = ctx.clone();
        std::thread::spawn(move || {
            #[cfg(windows)]
            let mut staging = staging;
            #[cfg(not(windows))]
            let _staging = staging;
            let manifest = fetch_manifest(&tag);
            manifest_ready.store(true, AtomicOrdering::Relaxed);
            #[cfg(windows)]
            {
                let res = manifest.and_then(|manifest| {
                    let path = download(&asset, &dest, manifest.as_ref())?;
                    let want = expected_hash(&asset, manifest.as_ref())?;
                    let lock = verify_and_lock_windows_asset(&asset, &path, manifest.as_ref())?;
                    launch(&path, lock, &want)
                });
                if res.is_ok() {
                    staging.keep();
                }
                let _ = tx.send(Event::Launched(res));
            }
            #[cfg(target_os = "macos")]
            let _ =
                tx.send(Event::Installed(manifest.and_then(|manifest| {
                    install_macos(&asset, &dest, manifest.as_ref())
                })));
            #[cfg(not(any(windows, target_os = "macos")))]
            let _ =
                tx.send(Event::Installed(manifest.and_then(|manifest| {
                    install_linux(&asset, &dest, manifest.as_ref())
                })));
            ctx2.request_repaint();
        });
        self.rx = Some(rx);
        self.state = State::Downloading(r);
    }

    /// Whether the signed manifest is still being fetched, before the
    /// download starts.
    pub fn fetching_manifest(&self) -> bool {
        matches!(self.state, State::Downloading(_))
            && !self.manifest_ready.load(AtomicOrdering::Relaxed)
    }

    /// Download progress as a fraction.
    pub fn progress(&self) -> Option<f32> {
        let (p, total) = self.download_path.as_ref()?;
        let have = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
        (*total > 0).then(|| (have as f32 / *total as f32).min(1.0))
    }

    /// Handles finished background work.
    pub fn poll(&mut self, ctx: &egui::Context) {
        let Some(rx) = &self.rx else { return };
        if matches!(self.state, State::Downloading(_)) {
            // Keep the progress bar moving.
            ctx.request_repaint_after(Duration::from_millis(200));
        }
        let ev = match rx.try_recv() {
            Ok(ev) => ev,
            Err(std::sync::mpsc::TryRecvError::Empty) => return,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.rx = None;
                self.state = State::Failed("アップデート処理が中断されました".into());
                return;
            }
        };
        self.rx = None;
        self.state = match ev {
            Event::Checked(Ok(r)) => {
                let mut m = Remembered::load();
                m.checked();
                if is_newer(&r.version, &current()) {
                    State::Available(r)
                } else {
                    State::UpToDate
                }
            }
            Event::Checked(Err(e)) => State::Failed(e),
            #[cfg(windows)]
            Event::Launched(Ok(())) => State::Launched,
            #[cfg(windows)]
            Event::Launched(Err(e)) => State::Failed(e),
            #[cfg(not(windows))]
            Event::Installed(Ok(())) => State::Installed,
            #[cfg(not(windows))]
            Event::Installed(Err(e)) => State::Failed(e),
        };
    }
}
