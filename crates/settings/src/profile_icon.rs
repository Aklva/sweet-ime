//! The Sweet IME icon in the language bar and the input switcher.
//!
//! Windows reads it from the language profile, which is registered for the
//! whole machine. The settings app writes the chosen icon to
//! `profile-icon.ico` in the install folder from a second, elevated run of
//! itself, then registers the text service again so the profile points at
//! that file. Without the file, the profile uses the icon in the TSF DLL.
//!
//! The elevated run reads only an `.ico` file in the exact layout
//! [`encode`] writes, and writes a copy it encoded again itself, so it never
//! hands the user's image file to the system as is.

use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};

use sweet_ui::eframe::egui;
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::Security::{GetTokenInformation, TOKEN_ELEVATION, TOKEN_QUERY, TokenElevation};
use windows::Win32::System::Threading::{
    GetCurrentProcess, GetExitCodeProcess, INFINITE, OpenProcessToken, WaitForSingleObject,
};
use windows::Win32::UI::Shell::{SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW, ShellExecuteExW};
use windows::Win32::UI::WindowsAndMessaging::SW_HIDE;
use windows::core::{HSTRING, PCWSTR, w};

/// The file in the install folder. `sweet-tsf-shim` looks for the same name.
const FILE_NAME: &str = "profile-icon.ico";
const SET_ARG: &str = "--set-profile-icon";
const RESET_ARG: &str = "--reset-profile-icon";
/// The sizes in the file: the language bar and the switcher pick by DPI.
const SIZES: [u32; 6] = [16, 20, 24, 32, 48, 64];
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Handles the elevated run. Returns the exit code when `args` asked for it.
pub fn run_elevated(args: &[String]) -> Option<i32> {
    let reset = args.iter().any(|a| a == RESET_ARG);
    let source = args
        .iter()
        .position(|a| a == SET_ARG)
        .map(|i| args.get(i + 1).map(PathBuf::from));
    if !reset && source.is_none() {
        return None;
    }
    let result = (|| -> Result<(), String> {
        if !is_elevated() {
            return Err("administrator rights are required".into());
        }
        let dir = install_dir().ok_or("Sweet IME is not installed here")?;
        let target = dir.join(FILE_NAME);
        if reset {
            match std::fs::remove_file(&target) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("{}: {e}", target.display())),
            }
        } else {
            let source = source.flatten().ok_or("no icon file")?;
            let bytes = read_limited(&source)?;
            let images = decode(&bytes).ok_or("not an icon written by Sweet IME")?;
            let temp = dir.join(format!("{FILE_NAME}.new"));
            std::fs::write(&temp, write(&images))
                .map_err(|e| format!("{}: {e}", temp.display()))?;
            std::fs::rename(&temp, &target).map_err(|e| {
                let _ = std::fs::remove_file(&temp);
                format!("{}: {e}", target.display())
            })?;
        }
        register(&dir)
    })();
    Some(match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("sweet-settings: {e}");
            1
        }
    })
}

/// True when this copy is installed, so the language profile can be changed.
pub fn available() -> bool {
    install_dir().is_some()
}

/// The folder of this program when it holds the installed TSF DLLs.
fn install_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?.to_path_buf();
    dir.join(r"x64\sweet_tsf.dll").is_file().then_some(dir)
}

fn read_limited(path: &Path) -> Result<Vec<u8>, String> {
    let len = std::fs::metadata(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    if len > max_file_len() as u64 {
        return Err("icon file is too large".into());
    }
    std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Registers both TSF DLLs again so the profile picks up the icon file.
fn register(dir: &Path) -> Result<(), String> {
    // The folders come from the system, not `SystemRoot`, which each user
    // can override for this elevated process.
    for (regsvr32, dll) in [
        (
            crate::system::windows_system_exe("regsvr32.exe"),
            r"x64\sweet_tsf.dll",
        ),
        (
            crate::system::windows_dir_exe(r"SysWOW64\regsvr32.exe"),
            r"x86\sweet_tsf.dll",
        ),
    ] {
        let dll = dir.join(dll);
        if !dll.is_file() {
            continue;
        }
        let status = Command::new(regsvr32)
            .arg("/s")
            .arg(&dll)
            .creation_flags(CREATE_NO_WINDOW)
            .status()
            .map_err(|e| format!("regsvr32: {e}"))?;
        if !status.success() {
            return Err(format!("regsvr32 {} failed ({status})", dll.display()));
        }
    }
    Ok(())
}

fn is_elevated() -> bool {
    unsafe {
        let mut token = HANDLE::default();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token).is_err() {
            return false;
        }
        let mut elevation = TOKEN_ELEVATION::default();
        let mut len = 0;
        let ok = GetTokenInformation(
            token,
            TokenElevation,
            Some(&mut elevation as *mut _ as *mut _),
            std::mem::size_of::<TOKEN_ELEVATION>() as u32,
            &mut len,
        )
        .is_ok();
        let _ = CloseHandle(token);
        ok && elevation.TokenIsElevated != 0
    }
}

/// How applying the icon ended, with the message to show on failure.
type Outcome = Result<(), String>;

/// Applying the icon in the background: Windows asks for administrator
/// rights first, and the window keeps drawing meanwhile.
#[derive(Default)]
pub struct ProfileIcon {
    pending: Option<Arc<Mutex<Option<Outcome>>>>,
}

impl ProfileIcon {
    pub fn busy(&self) -> bool {
        self.pending.is_some()
    }

    /// Starts using `icon` for the language profile, or the TSF DLL's own
    /// icon when `icon` is `None`.
    pub fn apply(&mut self, icon: Option<&egui::IconData>, ctx: &egui::Context) {
        if self.busy() {
            return;
        }
        let file = match icon {
            Some(icon) => match save_request(icon) {
                Ok(file) => Some(file),
                Err(e) => {
                    self.pending = Some(Arc::new(Mutex::new(Some(Err(e)))));
                    return;
                }
            },
            None => None,
        };
        let slot = Arc::new(Mutex::new(None));
        self.pending = Some(Arc::clone(&slot));
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result = run_as_admin(file.as_deref());
            if let Some(file) = file {
                let _ = std::fs::remove_file(file);
            }
            *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
            ctx.request_repaint();
        });
    }

    /// The finished result, once.
    pub fn poll(&mut self) -> Option<Outcome> {
        let done = self
            .pending
            .as_ref()?
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()?;
        self.pending = None;
        Some(done)
    }
}

fn save_request(icon: &egui::IconData) -> Result<PathBuf, String> {
    let dir = std::env::temp_dir();
    let file = dir.join(format!("sweet-ime-profile-icon-{}.ico", std::process::id()));
    std::fs::write(&file, encode(icon))
        .map_err(|e| format!("アイコンを書き出せませんでした: {e}"))?;
    Ok(file)
}

/// Runs this program elevated with the icon request and waits for it.
fn run_as_admin(file: Option<&Path>) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let params = match file {
        Some(file) => format!("{SET_ARG} \"{}\"", file.display()),
        None => RESET_ARG.to_owned(),
    };
    let exe = HSTRING::from(exe.as_os_str());
    let params = HSTRING::from(params);
    let mut info = SHELLEXECUTEINFOW {
        cbSize: std::mem::size_of::<SHELLEXECUTEINFOW>() as u32,
        fMask: SEE_MASK_NOCLOSEPROCESS,
        lpVerb: w!("runas"),
        lpFile: PCWSTR(exe.as_ptr()),
        lpParameters: PCWSTR(params.as_ptr()),
        nShow: SW_HIDE.0,
        ..Default::default()
    };
    unsafe { ShellExecuteExW(&mut info) }.map_err(|e| {
        if e.code() == windows::Win32::Foundation::ERROR_CANCELLED.to_hresult() {
            "管理者の許可がなかったため、変更しませんでした。".to_owned()
        } else {
            format!("管理者として実行できませんでした: {e}")
        }
    })?;
    if info.hProcess.is_invalid() {
        return Err("管理者として実行できませんでした。".into());
    }
    let mut code = 1u32;
    unsafe {
        WaitForSingleObject(info.hProcess, INFINITE);
        let _ = GetExitCodeProcess(info.hProcess, &mut code);
        let _ = CloseHandle(info.hProcess);
    }
    if code == 0 {
        Ok(())
    } else {
        Err(format!(
            "言語バーのアイコンを変更できませんでした (終了コード {code})。"
        ))
    }
}

/// One square image, in BGRA rows from top to bottom.
#[derive(Debug, PartialEq)]
struct Image {
    side: u32,
    bgra: Vec<u8>,
}

/// The `.ico` file for `icon`: each of [`SIZES`], centred on a transparent
/// square when the image is not square.
fn encode(icon: &egui::IconData) -> Vec<u8> {
    let images: Vec<Image> = SIZES
        .iter()
        .map(|&side| Image {
            side,
            bgra: resize_to_square(icon, side),
        })
        .collect();
    write(&images)
}

fn mask_row_len(side: u32) -> usize {
    (side as usize).div_ceil(32) * 4
}

fn entry_len(side: u32) -> usize {
    let side_px = side as usize;
    40 + side_px * side_px * 4 + mask_row_len(side) * side_px
}

fn max_file_len() -> usize {
    6 + SIZES.iter().map(|&s| 16 + entry_len(s)).sum::<usize>()
}

/// Writes 32-bit BMP icon entries with an empty AND mask.
fn write(images: &[Image]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&[0, 0, 1, 0]);
    out.extend_from_slice(&(images.len() as u16).to_le_bytes());
    let mut offset = 6 + 16 * images.len();
    for image in images {
        let len = entry_len(image.side);
        out.push(image.side as u8);
        out.push(image.side as u8);
        out.extend_from_slice(&[0, 0]); // colours, reserved
        out.extend_from_slice(&1u16.to_le_bytes()); // planes
        out.extend_from_slice(&32u16.to_le_bytes()); // bits per pixel
        out.extend_from_slice(&(len as u32).to_le_bytes());
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        offset += len;
    }
    for image in images {
        let side = image.side as usize;
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&(image.side as i32).to_le_bytes());
        out.extend_from_slice(&(2 * image.side as i32).to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&32u16.to_le_bytes());
        out.extend_from_slice(&[0; 24]); // compression, sizes, colours
        // BMP rows go from the bottom up.
        for row in image.bgra.chunks_exact(side * 4).rev() {
            out.extend_from_slice(row);
        }
        out.resize(out.len() + mask_row_len(image.side) * side, 0);
    }
    out
}

/// Reads a file only in the exact layout [`write`] produces, with the sizes
/// in [`SIZES`]. Anything else is `None`.
fn decode(bytes: &[u8]) -> Option<Vec<Image>> {
    let u16_at = |at: usize| Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
    if bytes.len() > max_file_len() || u16_at(0)? != 0 || u16_at(2)? != 1 {
        return None;
    }
    let count = u16_at(4)? as usize;
    if count == 0 || count > SIZES.len() {
        return None;
    }
    let mut images = Vec::with_capacity(count);
    let mut offset = 6 + 16 * count;
    for i in 0..count {
        let entry = 6 + 16 * i;
        let side = u32::from(*bytes.get(entry)?);
        if !SIZES.contains(&side)
            || u32::from(*bytes.get(entry + 1)?) != side
            || u16_at(entry + 2)? != 0
            || u16_at(entry + 4)? != 1
            || u16_at(entry + 6)? != 32
            || u32_at(entry + 8)? as usize != entry_len(side)
            || u32_at(entry + 12)? as usize != offset
        {
            return None;
        }
        let header = offset;
        if u32_at(header)? != 40
            || u32_at(header + 4)? != side
            || u32_at(header + 8)? != 2 * side
            || u16_at(header + 12)? != 1
            || u16_at(header + 14)? != 32
            || bytes.get(header + 16..header + 40)?.iter().any(|&b| b != 0)
        {
            return None;
        }
        let side_px = side as usize;
        let pixels = bytes.get(header + 40..header + 40 + side_px * side_px * 4)?;
        let bgra = pixels
            .chunks_exact(side_px * 4)
            .rev()
            .flatten()
            .copied()
            .collect();
        images.push(Image { side, bgra });
        offset += entry_len(side);
    }
    (offset == bytes.len()).then_some(images)
}

/// `icon` scaled to fit a `side` × `side` square, centred, as BGRA. Each
/// target pixel averages the source pixels it covers, weighted by alpha.
fn resize_to_square(icon: &egui::IconData, side: u32) -> Vec<u8> {
    let (w, h) = (icon.width.max(1) as f32, icon.height.max(1) as f32);
    let scale = side as f32 / w.max(h);
    let (dw, dh) = (w * scale, h * scale);
    let (x0, y0) = ((side as f32 - dw) / 2.0, (side as f32 - dh) / 2.0);
    let mut out = vec![0u8; (side * side * 4) as usize];
    if icon.rgba.len() != (icon.width * icon.height * 4) as usize {
        return out;
    }
    for ty in 0..side {
        for tx in 0..side {
            // The source rectangle this target pixel covers.
            let sx0 = ((tx as f32 - x0) / scale).max(0.0);
            let sx1 = ((tx as f32 + 1.0 - x0) / scale).min(w);
            let sy0 = ((ty as f32 - y0) / scale).max(0.0);
            let sy1 = ((ty as f32 + 1.0 - y0) / scale).min(h);
            if sx1 <= sx0 || sy1 <= sy0 {
                continue;
            }
            let mut sum = [0f32; 4];
            let mut area = 0f32;
            let mut sy = sy0;
            while sy < sy1 {
                let ny = (sy.floor() + 1.0).min(sy1);
                let mut sx = sx0;
                while sx < sx1 {
                    let nx = (sx.floor() + 1.0).min(sx1);
                    let weight = (nx - sx) * (ny - sy);
                    let i = ((sy as u32 * icon.width + sx as u32) * 4) as usize;
                    let px = &icon.rgba[i..i + 4];
                    let a = f32::from(px[3]) * weight;
                    sum[0] += f32::from(px[0]) * a;
                    sum[1] += f32::from(px[1]) * a;
                    sum[2] += f32::from(px[2]) * a;
                    sum[3] += a;
                    area += weight;
                    sx = nx;
                }
                sy = ny;
            }
            let o = ((ty * side + tx) * 4) as usize;
            // Pixels the image covers only in part fade out at the edge.
            let full = scale * scale;
            let alpha = sum[3] / (area.max(f32::EPSILON)) * (area * full).min(1.0);
            if sum[3] > 0.0 {
                out[o] = (sum[2] / sum[3]).round() as u8;
                out[o + 1] = (sum[1] / sum[3]).round() as u8;
                out[o + 2] = (sum[0] / sum[3]).round() as u8;
            }
            out[o + 3] = alpha.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn icon(width: u32, height: u32, rgba: [u8; 4]) -> egui::IconData {
        egui::IconData {
            rgba: rgba.repeat((width * height) as usize),
            width,
            height,
        }
    }

    #[test]
    fn written_icons_read_back_unchanged() {
        let bytes = encode(&sweet_ui::app_icon());
        let images = decode(&bytes).expect("decodes");
        assert_eq!(images.len(), SIZES.len());
        assert_eq!(write(&images), bytes);
        assert!(bytes.len() <= max_file_len());
    }

    #[test]
    fn windows_reads_the_written_file_as_an_icon() {
        use windows::Win32::UI::Shell::ExtractIconExW;
        use windows::Win32::UI::WindowsAndMessaging::{DestroyIcon, HICON};

        let file = std::env::temp_dir().join(format!(
            "sweet-ime-profile-icon-test-{}.ico",
            std::process::id()
        ));
        std::fs::write(&file, encode(&sweet_ui::app_icon())).unwrap();
        let path = HSTRING::from(file.as_os_str());
        let mut large = HICON::default();
        let mut small = HICON::default();
        let count = unsafe {
            ExtractIconExW(
                PCWSTR(path.as_ptr()),
                0,
                Some(&mut large),
                Some(&mut small),
                1,
            )
        };
        let _ = std::fs::remove_file(&file);
        assert!(count >= 1);
        assert!(!large.is_invalid() && !small.is_invalid());
        unsafe {
            let _ = DestroyIcon(large);
            let _ = DestroyIcon(small);
        }
    }

    #[test]
    fn other_files_are_rejected() {
        let bytes = encode(&icon(8, 8, [1, 2, 3, 255]));
        assert!(decode(&bytes[..bytes.len() - 1]).is_none());
        let mut longer = bytes.clone();
        longer.push(0);
        assert!(decode(&longer).is_none());
        let mut odd_size = bytes.clone();
        odd_size[6] = 17;
        assert!(decode(&odd_size).is_none());
        let mut compressed = bytes.clone();
        let first = 6 + 16 * SIZES.len();
        compressed[first + 16] = 1;
        assert!(decode(&compressed).is_none());
        assert!(decode(b"\x89PNG\r\n\x1a\n").is_none());
    }

    #[test]
    fn opaque_square_stays_opaque_and_keeps_its_colour() {
        let out = resize_to_square(&icon(64, 64, [200, 100, 50, 255]), 16);
        for px in out.as_chunks::<4>().0 {
            assert_eq!(*px, [50, 100, 200, 255]);
        }
    }

    #[test]
    fn wide_image_is_centred_with_transparent_bands() {
        let out = resize_to_square(&icon(64, 32, [255, 255, 255, 255]), 16);
        let alpha = |x: usize, y: usize| out[(y * 16 + x) * 4 + 3];
        assert_eq!(alpha(8, 0), 0);
        assert_eq!(alpha(8, 15), 0);
        assert_eq!(alpha(8, 8), 255);
    }
}
