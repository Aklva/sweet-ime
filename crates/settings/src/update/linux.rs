//! Updating a Linux install from the release archive, and the desktop
//! notification for a new release.

use std::path::{Path, PathBuf};

use super::verify::{Manifest, expected_hash, fetch_manifest};
use super::{Asset, MAX_INSTALLER_BYTES, Release, StagingDir, current, download, installer};

/// Where a Linux install from the release archive lives, so an update can
/// run the new archive's install.sh with the same locations.
#[derive(Debug, PartialEq, Eq)]
pub struct LinuxInstall {
    /// `install.sh` options; empty for the default /usr/local install.
    pub(super) args: Vec<String>,
}

/// Finds how this copy of the settings app was installed. Copies from Nix
/// or a distribution package are updated by their package manager.
pub fn linux_install() -> Result<LinuxInstall, String> {
    const MANUAL: &str =
        "この環境では自動で更新できません。リリースページから新しいバージョンを入れてください。";
    let exe = std::env::current_exe()
        .and_then(std::fs::canonicalize)
        .map_err(|e| format!("設定アプリの場所がわかりません: {e}"))?;
    let record = match exe
        .parent()
        .and_then(Path::parent)
        .map(|prefix| prefix.join("share/sweet-ime/install.conf"))
    {
        Some(path) => match read_install_record(&path) {
            Ok(text) => Some(text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            // An unreadable or user-controlled record could redirect a
            // privileged install; do not guess the locations.
            Err(_) => return Err(MANUAL.into()),
        },
        None => None,
    };
    // nix/package.nix sets SWEET_IME_PACKAGE=nix when building.
    let nix_build = option_env!("SWEET_IME_PACKAGE") == Some("nix");
    linux_install_from(&exe, record.as_deref(), nix_build)
}

/// Reads the small install record through a nonblocking, no-follow, regular-file
/// handle in a root-controlled directory. A user-writable record or symlink
/// must not choose the addon destination for a privileged update.
fn read_install_record(path: &Path) -> std::io::Result<String> {
    use std::io::Read;
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    // Linux and Android both use this value for O_NONBLOCK.
    const O_NONBLOCK: i32 = 0o4000;
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    const O_NOFOLLOW: i32 = 0o100000;
    #[cfg(not(any(target_arch = "aarch64", target_arch = "arm")))]
    const O_NOFOLLOW: i32 = 0o400000;
    const MAX_RECORD_BYTES: u64 = 4096;

    if !path.parent().is_some_and(root_controlled) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "the install record directory is not root-controlled",
        ));
    }
    if !std::fs::symlink_metadata(path)?.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "the install record is not a regular file",
        ));
    }
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(O_NONBLOCK | O_NOFOLLOW)
        .open(path)?;
    let meta = file.metadata()?;
    if !meta.is_file() || meta.uid() != 0 || meta.mode() & 0o022 != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "the install record is not root-controlled",
        ));
    }
    let mut bytes = Vec::new();
    file.take(MAX_RECORD_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_RECORD_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "the install record is too large",
        ));
    }
    String::from_utf8(bytes).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "the install record is not UTF-8",
        )
    })
}

/// Whether `path` and every existing ancestor are non-symlink, root-owned
/// directories that other users cannot modify. Missing components are allowed:
/// their nearest existing parent is checked instead, while `.`/`..` components
/// are always rejected.
fn root_controlled(path: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    if !path.is_absolute()
        || path.components().any(|c| {
            matches!(
                c,
                std::path::Component::ParentDir | std::path::Component::CurDir
            )
        })
    {
        return false;
    }
    for ancestor in path.ancestors() {
        match std::fs::symlink_metadata(ancestor) {
            Ok(meta) => {
                if !meta.is_dir()
                    || meta.uid() != 0
                    || (meta.mode() & 0o022 != 0 && meta.mode() & 0o1002 != 0o1000)
                {
                    return false;
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => return false,
        }
    }
    true
}

pub(super) fn linux_install_from(
    exe: &Path,
    record: Option<&str>,
    nix_build: bool,
) -> Result<LinuxInstall, String> {
    const MANUAL: &str =
        "この環境では自動で更新できません。リリースページから新しいバージョンを入れてください。";
    if nix_build || exe.starts_with("/nix/store") {
        return Err("NixOS では、flake の sweet-ime 入力を更新して再ビルドすると新しいバージョンになります。".into());
    }
    let prefix = exe
        .parent()
        .filter(|bin| bin.file_name().is_some_and(|name| name == "bin"))
        .and_then(Path::parent)
        .ok_or(MANUAL)?;
    // install.sh records the locations it used. Older archives installed
    // to /usr/local without a record.
    let Some(record) = record else {
        return if prefix == Path::new("/usr/local") && root_controlled(prefix) {
            Ok(LinuxInstall { args: Vec::new() })
        } else {
            Err(MANUAL.into())
        };
    };
    let mut prefix_value: Option<&str> = None;
    let mut addon_value: Option<&str> = None;
    let mut ibus_component_value: Option<&str> = None;
    for line in record.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let value = value.trim();
        let raw_path = Path::new(value);
        if !value.starts_with('/')
            || raw_path.components().any(|c| {
                matches!(
                    c,
                    std::path::Component::ParentDir | std::path::Component::CurDir
                )
            })
        {
            return Err(MANUAL.into());
        }
        match key.trim() {
            "PREFIX" if prefix_value.is_none() => prefix_value = Some(value),
            "ADDON_DIR" if addon_value.is_none() => addon_value = Some(value),
            "IBUS_COMPONENT_DIR" if ibus_component_value.is_none() => {
                ibus_component_value = Some(value);
            }
            "PREFIX" | "ADDON_DIR" | "IBUS_COMPONENT_DIR" => {
                // install.sh takes the last value, so a duplicate would let it
                // install somewhere other than the copy this app checked.
                return Err(MANUAL.into());
            }
            _ => {}
        }
    }
    let Some(prefix_value) = prefix_value else {
        return Err(MANUAL.into());
    };
    // The record may name a symlink to the install root; compare the
    // resolved directories so a legitimate symlinked prefix still updates.
    let recorded_prefix =
        std::fs::canonicalize(prefix_value).unwrap_or_else(|_| PathBuf::from(prefix_value));
    let actual_prefix = std::fs::canonicalize(prefix).unwrap_or_else(|_| prefix.to_path_buf());
    if recorded_prefix != actual_prefix || !root_controlled(&actual_prefix) {
        return Err(MANUAL.into());
    }
    // Pass the resolved destinations, not the recorded spellings: a symlink
    // in the record must not be re-resolved after this check.
    let mut args = vec![
        "--prefix".to_string(),
        actual_prefix.to_string_lossy().into_owned(),
    ];
    for (flag, value) in [
        ("--addon-dir", addon_value),
        ("--ibus-component-dir", ibus_component_value),
    ] {
        let Some(value) = value else { continue };
        let path = std::fs::canonicalize(value).unwrap_or_else(|_| PathBuf::from(value));
        if !root_controlled(&path) {
            return Err(MANUAL.into());
        }
        args.extend([flag.to_string(), path.to_string_lossy().into_owned()]);
    }
    Ok(LinuxInstall { args })
}

/// Downloads the release archive, runs its install.sh as root through
/// polkit, and restarts an active fcitx5 instance so it loads the new addon.
pub(super) fn install_linux(
    asset: &Asset,
    archive: &Path,
    manifest: Option<&Manifest>,
) -> Result<(), String> {
    run_linux_install(asset, archive, false, manifest)
}

/// Does everything [`install_linux`] does up to polkit, but runs
/// `install.sh --help` instead of installing and leaves fcitx5 running.
pub fn rehearse_linux_install(asset: &Asset, tag: &str) -> Result<(), String> {
    let staging = StagingDir::create().map_err(|e| format!("更新用フォルダーを作れません: {e}"))?;
    let archive = staging.path().join(installer());
    let manifest = fetch_manifest(tag)?;
    run_linux_install(asset, &archive, true, manifest.as_ref())
}

fn run_linux_install(
    asset: &Asset,
    archive: &Path,
    rehearse: bool,
    manifest: Option<&Manifest>,
) -> Result<(), String> {
    let args = if rehearse {
        vec!["--help".to_string()]
    } else {
        linux_install()?.args
    };
    // Take the expected hash from the signed manifest or the API digest, not
    // from the downloaded file, so a file swapped after verification cannot
    // change what the root helper accepts.
    let expected = expected_hash(asset, manifest)?;
    download(asset, archive, manifest)?;
    // Copy, verify, and unpack the archive again as root. The downloaded
    // copy is in a directory this user can write to, so the privileged
    // step must not trust anything unpacked there.
    let helper = linux_update_helper();
    let output = crate::system::command("pkexec")
        .args(["/bin/sh", "-c", helper.as_str(), "sweet-ime-update"])
        .arg(archive)
        .arg(&expected)
        .args(&args)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("pkexec を実行できません(polkit が必要です): {e}"))?;
    match output.status.code() {
        Some(0) => {}
        // pkexec: the dialog was dismissed or authorization failed.
        Some(126 | 127) => {
            return Err("管理者の認証ができなかったため、更新を中止しました".into());
        }
        _ => {
            let message = String::from_utf8_lossy(&output.stderr);
            return Err(format!("アップデートに失敗しました: {}", message.trim()));
        }
    }
    if rehearse {
        return Ok(());
    }
    // Reload fcitx5 if it is already running. IBus users reload at sign-in.
    let fcitx_running = crate::system::command("dbus-send")
        .args([
            "--session",
            "--print-reply=literal",
            "--dest=org.freedesktop.DBus",
            "/org/freedesktop/DBus",
            "org.freedesktop.DBus.NameHasOwner",
            "string:org.fcitx.Fcitx5",
        ])
        .output()
        .is_ok_and(|output| {
            output.status.success() && output.stdout.trim_ascii() == b"boolean true"
        });
    if fcitx_running {
        let _ = crate::system::command("fcitx5")
            .args(["-r", "-d"])
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
    }
    Ok(())
}

/// The root-side half of a Linux update. It re-checks the archive hash,
/// unpacks it into a root-owned directory, and only then runs `install.sh`.
fn linux_update_helper() -> String {
    format!(
        r#"set -eu
PATH=/usr/bin:/bin
archive=$1
want=$2
shift 2
[ ! -L "$archive" ] && [ -f "$archive" ] || {{ echo "invalid update archive" >&2; exit 1; }}
dir=$(mktemp -d) || exit 1
trap 'rm -rf "$dir"' EXIT
head -c {limit} < "$archive" > "$dir/update.tar.gz" || exit 1
bytes=$(wc -c < "$dir/update.tar.gz")
[ "$bytes" -le {max_bytes} ] || {{ echo "update archive too large" >&2; exit 1; }}
got=$(sha256sum "$dir/update.tar.gz" | cut -d' ' -f1)
[ "$got" = "$want" ] || {{ echo "update archive hash mismatch" >&2; exit 1; }}
tar --no-same-owner --no-same-permissions -xzf "$dir/update.tar.gz" -C "$dir" || exit 1
script="$dir/sweet-ime-linux-{arch}/install.sh"
[ ! -L "$script" ] && [ -f "$script" ] || {{ echo "update archive has no install.sh" >&2; exit 1; }}
/bin/bash "$script" "$@"
"#,
        arch = std::env::consts::ARCH,
        limit = MAX_INSTALLER_BYTES + 1,
        max_bytes = MAX_INSTALLER_BYTES,
    )
}

/// Runs `true` through pkexec to check that polkit can authorize the user.
pub fn try_pkexec() -> Result<(), String> {
    let program = ["/usr/bin/true", "/bin/true"]
        .into_iter()
        .find(|path| Path::new(path).exists())
        .ok_or("true コマンドが見つかりません")?;
    let status = crate::system::command("pkexec")
        .arg(program)
        .stdin(std::process::Stdio::null())
        .status()
        .map_err(|e| format!("pkexec を実行できません: {e}"))?;
    match status.code() {
        Some(0) => Ok(()),
        Some(126) => Err("認証ダイアログが閉じられたか、認証に失敗しました(終了コード 126)".into()),
        Some(127) => Err("認証できませんでした。polkit の認証エージェントが動いていない可能性があります(終了コード 127)".into()),
        code => Err(format!("pkexec が失敗しました(終了コード {code:?})")),
    }
}

/// Checks what the Linux notification and update need, one line per item.
pub fn linux_diagnostics() -> Vec<(&'static str, Result<String, String>)> {
    let version = |program: &str| {
        crate::system::command(program)
            .arg("--version")
            .stdin(std::process::Stdio::null())
            .output()
            .map_err(|e| format!("見つかりません: {e}"))
            .and_then(|output| {
                let text = String::from_utf8_lossy(&output.stdout);
                let line = text.lines().next().unwrap_or("").trim().to_string();
                if output.status.success() {
                    Ok(line)
                } else {
                    Err(format!("--version が失敗しました: {line}"))
                }
            })
    };
    let install = linux_install().map(|install| {
        if install.args.is_empty() {
            "tar.gz 版(/usr/local、記録なし)".to_string()
        } else {
            format!("tar.gz 版(install.sh {})", install.args.join(" "))
        }
    });
    let temp = StagingDir::create()
        .map(|staging| {
            let dir = staging.path();
            dir.parent().unwrap_or(dir).display().to_string()
        })
        .map_err(|e| format!("作れません: {e}"));
    vec![
        ("自動更新", install),
        ("アセット", Ok(installer())),
        ("notify-send", version("notify-send")),
        ("pkexec", version("pkexec")),
        ("tar", version("tar")),
        ("curl", version("curl")),
        ("fcitx5", version("fcitx5")),
        ("一時フォルダー", temp),
    ]
}

#[derive(Debug, PartialEq, Eq)]
pub enum NotifyChoice {
    Open,
    Skip,
    Dismissed,
}

/// Shows a desktop notification about `r` and waits for the user's choice.
/// Returns `None` when no notification could be shown.
pub fn notify(r: &Release) -> Option<NotifyChoice> {
    let title = "Sweet IME のアップデート";
    let body = format!(
        "Sweet IME {} が公開されています(いまは {})。",
        r.version,
        current()
    );
    let base = || {
        let mut c = crate::system::command("notify-send");
        c.args(["--app-name=Sweet IME", "--icon=sweet-ime"]);
        c.stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        c
    };
    let open = if linux_install().is_ok() && r.installer.is_some() {
        "更新する"
    } else {
        "詳しく見る"
    };
    let output = base()
        .arg("--wait")
        .arg(format!("--action=open={open}"))
        .arg("--action=skip=このバージョンはスキップ")
        .args([title, body.as_str()])
        .output()
        .ok()?;
    if output.status.success() {
        return Some(match String::from_utf8_lossy(&output.stdout).trim() {
            "open" => NotifyChoice::Open,
            "skip" => NotifyChoice::Skip,
            _ => NotifyChoice::Dismissed,
        });
    }
    // libnotify before 0.7.9 has no actions.
    base()
        .args([title, body.as_str()])
        .status()
        .ok()
        .filter(|status| status.success())
        .map(|_| NotifyChoice::Dismissed)
}
