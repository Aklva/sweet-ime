//! The settings window's large icon, which the taskbar and Alt+Tab show.
//!
//! winit sets only the small icon (`ICON_SMALL`) for a window icon, so
//! without this the taskbar keeps the icon embedded in the exe after the user
//! picks another app icon.

use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use sweet_ui::eframe::{self, egui};
use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateIcon, DestroyIcon, HICON, ICON_BIG, SendMessageW, WM_SETICON,
};

pub(super) struct TaskbarIcon {
    hwnd: Option<HWND>,
    icon: Option<HICON>,
}

impl TaskbarIcon {
    pub(super) fn new(cc: &eframe::CreationContext<'_>, icon: &egui::IconData) -> Self {
        let hwnd = cc.window_handle().ok().and_then(|handle| {
            let RawWindowHandle::Win32(raw) = handle.as_raw() else {
                return None;
            };
            Some(HWND(raw.hwnd.get() as *mut _))
        });
        let mut this = Self { hwnd, icon: None };
        this.set(icon);
        this
    }

    pub(super) fn set(&mut self, icon: &egui::IconData) {
        let Some(hwnd) = self.hwnd else {
            return;
        };
        let Some(new) = create_icon(icon) else {
            return;
        };
        unsafe {
            SendMessageW(
                hwnd,
                WM_SETICON,
                Some(WPARAM(ICON_BIG as usize)),
                Some(LPARAM(new.0 as isize)),
            );
        }
        if let Some(old) = self.icon.replace(new) {
            unsafe {
                let _ = DestroyIcon(old);
            }
        }
    }
}

impl Drop for TaskbarIcon {
    fn drop(&mut self) {
        if let Some(icon) = self.icon.take() {
            unsafe {
                let _ = DestroyIcon(icon);
            }
        }
    }
}

/// A 32-bit icon with alpha from egui's RGBA pixels.
fn create_icon(icon: &egui::IconData) -> Option<HICON> {
    let (width, height) = (icon.width as usize, icon.height as usize);
    if width == 0 || height == 0 || icon.rgba.len() != width * height * 4 {
        return None;
    }
    let bgra: Vec<u8> = icon
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[2], p[1], p[0], p[3]])
        .collect();
    // The AND mask is ignored for 32-bit icons with alpha, but must exist:
    // one bit per pixel, rows padded to 16 bits.
    let mask = vec![0u8; width.div_ceil(16) * 2 * height];
    unsafe {
        CreateIcon(
            None,
            width as i32,
            height as i32,
            1,
            32,
            mask.as_ptr(),
            bgra.as_ptr(),
        )
    }
    .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn creates_an_icon_from_rgba() {
        let icon = egui::IconData {
            rgba: vec![255; 32 * 32 * 4],
            width: 32,
            height: 32,
        };
        let handle = create_icon(&icon).expect("icon");
        unsafe { DestroyIcon(handle).unwrap() };
    }

    #[test]
    fn rejects_mismatched_pixels() {
        let icon = egui::IconData {
            rgba: vec![0; 10],
            width: 32,
            height: 32,
        };
        assert!(create_icon(&icon).is_none());
    }
}
