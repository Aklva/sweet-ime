//! Small "あ" / "英" / "A" badge shown near the caret when the input mode changes,
//! also used for short notices ("報告済み").
//!
//! A click-through layered popup: the bitmap is drawn once per show with
//! GDI (text coverage) plus an anti-aliased rounded rectangle, then faded
//! out with the layered window's constant alpha.

use std::cell::RefCell;
use std::sync::Once;
use std::time::Instant;

use windows::Win32::Foundation::{
    COLORREF, E_FAIL, HWND, LPARAM, LRESULT, POINT, RECT, SIZE, WPARAM,
};
use windows::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, ANTIALIASED_QUALITY, BI_RGB, BITMAPINFO, BITMAPINFOHEADER,
    BLENDFUNCTION, CLIP_DEFAULT_PRECIS, CreateCompatibleDC, CreateDIBSection, CreateFontW,
    DEFAULT_CHARSET, DIB_RGB_COLORS, DT_CENTER, DT_SINGLELINE, DT_VCENTER, DeleteDC, DeleteObject,
    DrawTextW, FW_NORMAL, GdiFlush, GetMonitorInfoW, HGDIOBJ, MONITOR_DEFAULTTONEAREST,
    MONITORINFO, MonitorFromPoint, OUT_DEFAULT_PRECIS, SelectObject, SetBkMode, SetTextColor,
    TRANSPARENT,
};
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, HWND_TOPMOST, IsWindow, KillTimer,
    MA_NOACTIVATE, RegisterClassExW, SW_HIDE, SW_SHOWNOACTIVATE, SWP_NOACTIVATE, SetTimer,
    SetWindowPos, ShowWindow, ULW_ALPHA, UpdateLayeredWindow, WM_MOUSEACTIVATE, WM_NCDESTROY,
    WM_TIMER, WNDCLASSEXW, WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST,
    WS_EX_TRANSPARENT, WS_POPUP,
};
use windows_core::{PCWSTR, Result, w};

const CLASS_NAME: PCWSTR = w!("SweetImeModeIndicator");
const TIMER_HOLD: usize = 1;
const TIMER_FADE: usize = 2;
const HOLD_MS: u32 = 900;
const FADE_MS: f32 = 250.0;
// Layout in DIPs.
const SIZE_DIP: f32 = 28.0;
const RADIUS_DIP: f32 = 6.0;
const GAP_DIP: f32 = 4.0;
const TEXT_GAMMA: f32 = 1.8;

thread_local! {
    /// Fade start per indicator window.
    static FADES: RefCell<Vec<(isize, Instant)>> = const { RefCell::new(Vec::new()) };
}

pub struct ModeIndicator {
    hwnd: HWND,
    /// The window the badge was created for, if any.
    owner: Option<HWND>,
}

fn register_class() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(wndproc),
            hInstance: crate::dll_instance(),
            lpszClassName: CLASS_NAME,
            ..Default::default()
        };
        RegisterClassExW(&wc);
    });
}

fn blend(alpha: u8) -> BLENDFUNCTION {
    BLENDFUNCTION {
        BlendOp: AC_SRC_OVER as u8,
        BlendFlags: 0,
        SourceConstantAlpha: alpha,
        AlphaFormat: AC_SRC_ALPHA as u8,
    }
}

impl ModeIndicator {
    /// Creates the badge owned by `owner`. In immersive hosts such as
    /// Sticky Notes, only a window owned from the start shows above the
    /// app; if the owner is refused, the badge is created without one.
    pub fn new(owner: Option<HWND>) -> Result<Self> {
        register_class();
        let create = |owner: Option<HWND>| unsafe {
            CreateWindowExW(
                WS_EX_TOPMOST
                    | WS_EX_TOOLWINDOW
                    | WS_EX_NOACTIVATE
                    | WS_EX_LAYERED
                    | WS_EX_TRANSPARENT,
                CLASS_NAME,
                PCWSTR::null(),
                WS_POPUP,
                0,
                0,
                1,
                1,
                owner,
                None,
                Some(crate::dll_instance()),
                None,
            )
        };
        let hwnd = match create(owner) {
            Ok(hwnd) => hwnd,
            Err(e) if owner.is_some() => {
                crate::debug_log!(
                    "mode badge: CreateWindowExW with owner {} failed: {e}",
                    crate::window_text(owner)
                );
                create(None)?
            }
            Err(e) => return Err(e),
        };
        Ok(Self { hwnd, owner })
    }

    /// The window the badge was created for.
    pub fn owner(&self) -> Option<HWND> {
        self.owner
    }

    pub fn is_alive(&self) -> bool {
        unsafe { IsWindow(Some(self.hwnd)).as_bool() }
    }

    pub fn raw(&self) -> HWND {
        self.hwnd
    }

    /// Shows `text` in the badge below `caret` (screen coordinates) for a
    /// moment. A red corner dot marks private mode.
    pub fn show(&self, text: &str, caret: RECT, private: bool) {
        let hwnd = self.hwnd;
        unsafe {
            // Move first so the DPI is the one of the caret's monitor.
            let _ = SetWindowPos(
                hwnd,
                Some(HWND_TOPMOST),
                caret.left,
                caret.bottom,
                1,
                1,
                SWP_NOACTIVATE,
            );
            let dpi = GetDpiForWindow(hwnd);
            let scale = if dpi == 0 { 1.0 } else { dpi as f32 / 96.0 };
            let size = (SIZE_DIP * scale).round() as i32;
            // One character fits the square; longer notices widen it.
            let chars = text.chars().count() as f32;
            let width = if chars <= 1.0 {
                size
            } else {
                (size as f32 * (0.56 * chars + 0.6)).round() as i32
            };
            let gap = (GAP_DIP * scale).round() as i32;
            let pt = POINT {
                x: caret.left,
                y: caret.bottom,
            };
            let mut mi = MONITORINFO {
                cbSize: std::mem::size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            let work = if GetMonitorInfoW(MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST), &mut mi)
                .as_bool()
            {
                mi.rcWork
            } else {
                RECT {
                    left: i32::MIN / 2,
                    top: i32::MIN / 2,
                    right: i32::MAX / 2,
                    bottom: i32::MAX / 2,
                }
            };
            let x = caret.left.min(work.right - width).max(work.left);
            let mut y = caret.bottom + gap;
            if y + size > work.bottom {
                y = caret.top - gap - size;
            }
            if let Err(e) = draw(hwnd, POINT { x, y }, (width, size), scale, text, private) {
                crate::debug_log!("mode badge: draw failed: {e}");
                return;
            }
            crate::debug_log!("mode badge: shown at ({x}, {y}) {width}x{size}");
            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            let _ = KillTimer(Some(hwnd), TIMER_FADE);
            SetTimer(Some(hwnd), TIMER_HOLD, HOLD_MS, None);
        }
    }
}

pub(crate) fn hide_hwnd(hwnd: HWND) {
    unsafe {
        if IsWindow(Some(hwnd)).as_bool() {
            let _ = KillTimer(Some(hwnd), TIMER_HOLD);
            let _ = KillTimer(Some(hwnd), TIMER_FADE);
            let _ = ShowWindow(hwnd, SW_HIDE);
        }
    }
}

impl Drop for ModeIndicator {
    fn drop(&mut self) {
        FADES.with(|f| f.borrow_mut().retain(|(h, _)| *h != self.hwnd.0 as isize));
        unsafe {
            let _ = DestroyWindow(self.hwnd);
        }
    }
}

/// Coverage of a rounded rectangle (`w` by `h`, radius `r`, inset by
/// `inset`) at pixel (x, y), anti-aliased over one pixel.
fn rounded_coverage(x: i32, y: i32, (w, h): (f32, f32), r: f32, inset: f32) -> f32 {
    let r = (r - inset).max(0.0);
    let px = (x as f32 + 0.5 - w / 2.0).abs() - (w / 2.0 - inset - r);
    let py = (y as f32 + 0.5 - h / 2.0).abs() - (h / 2.0 - inset - r);
    let outside = (px.max(0.0).powi(2) + py.max(0.0).powi(2)).sqrt();
    let d = outside + px.max(py).min(0.0) - r;
    (0.5 - d).clamp(0.0, 1.0)
}

/// Composites the rounded badge background, border, and GDI glyph coverage
/// into a premultiplied 32-bit BGRA bitmap.
fn paint_badge(
    px: &mut [u32],
    width: i32,
    size: i32,
    scale: f32,
    bg: [f32; 3],
    border: [f32; 3],
    fg: [f32; 3],
) {
    let dims = (width as f32, size as f32);
    let border_w = scale.max(1.0);
    let radius = RADIUS_DIP * scale;
    for y in 0..size {
        for x in 0..width {
            let i = (y * width + x) as usize;
            let p = px[i];
            // GDI coverage is gamma-boosted, which makes light-on-dark text
            // look bold; undo some of it.
            let cov = ((((p >> 16) & 0xFF).max((p >> 8) & 0xFF).max(p & 0xFF)) as f32 / 255.0)
                .powf(TEXT_GAMMA);
            let shape = rounded_coverage(x, y, dims, radius, 0.0);
            if shape <= 0.0 {
                px[i] = 0;
                continue;
            }
            let inner = rounded_coverage(x, y, dims, radius, border_w);
            let mut c = [0.0f32; 3];
            for k in 0..3 {
                // Algebraically equivalent to
                // `((bg[k] * inner + border[k] * (shape - inner)) / shape * (1.0 - cov) + fg[k] * cov) * shape`,
                // without dividing by `shape`. Auto-vectorization converts
                // `if shape <= 0.0` to a mask, so dividing by `shape` would
                // still execute `0.0 / 0.0` in masked lanes and raise
                // STATUS_FLOAT_INVALID_OPERATION in hosts that unmask SSE FP
                // exceptions.
                let base = bg[k] * inner + border[k] * (shape - inner);
                c[k] = (base * (1.0 - cov) + fg[k] * cov * shape).clamp(0.0, 255.0);
            }
            let a = (shape * 255.0).round() as u32;
            px[i] = (a << 24)
                | ((c[0].round() as u32) << 16)
                | ((c[1].round() as u32) << 8)
                | c[2].round() as u32;
        }
    }
}

/// Renders the badge into a premultiplied 32-bit bitmap and puts it on the
/// layered window at `pos`.
fn draw(
    hwnd: HWND,
    pos: POINT,
    (width, size): (i32, i32),
    scale: f32,
    text: &str,
    private: bool,
) -> Result<()> {
    let c = crate::theme_colors();
    let f = |v: sweet_engine::theme::Rgb| [v.0 as f32, v.1 as f32, v.2 as f32];
    let bg = f(c.bg);
    // Private mode gets a red outline and corner dot; the glyph stays themed.
    let border = if private {
        [
            crate::pixels::PRIVATE_RED.0,
            crate::pixels::PRIVATE_RED.1,
            crate::pixels::PRIVATE_RED.2,
        ]
    } else {
        f(c.badge_border)
    };
    let fg = f(c.text);
    unsafe {
        let dc = CreateCompatibleDC(None);
        if dc.is_invalid() {
            return Err(E_FAIL.into());
        }
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: width,
                biHeight: -size, // top-down
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
        let bmp = match CreateDIBSection(Some(dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0) {
            Ok(b) => b,
            Err(e) => {
                let _ = DeleteDC(dc);
                return Err(e);
            }
        };
        if bits.is_null() {
            let _ = DeleteObject(HGDIOBJ(bmp.0));
            let _ = DeleteDC(dc);
            return Err(E_FAIL.into());
        }
        let old_bmp = SelectObject(dc, HGDIOBJ(bmp.0));
        // Text coverage: white on black (GDI has no alpha).
        let font = CreateFontW(
            -((size as f32 * 0.56).round() as i32),
            0,
            0,
            0,
            FW_NORMAL.0 as i32,
            0,
            0,
            0,
            DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS,
            CLIP_DEFAULT_PRECIS,
            ANTIALIASED_QUALITY,
            0,
            w!("Yu Gothic UI Semilight"),
        );
        let old_font = if !font.is_invalid() {
            SelectObject(dc, HGDIOBJ(font.0))
        } else {
            HGDIOBJ::default()
        };
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, COLORREF(0xFF_FF_FF));
        let mut rc = RECT {
            left: 0,
            top: 0,
            right: width,
            bottom: size,
        };
        let mut wtext: Vec<u16> = text.encode_utf16().collect();
        DrawTextW(
            dc,
            &mut wtext,
            &mut rc,
            DT_CENTER | DT_VCENTER | DT_SINGLELINE,
        );
        let _ = GdiFlush();
        let px = std::slice::from_raw_parts_mut(bits as *mut u32, (width * size) as usize);
        paint_badge(px, width, size, scale, bg, border, fg);
        if private {
            // A red corner dot marks private mode; the glyph stays readable.
            let dot = (2.6 * scale).max(2.0);
            let inset = 2.0 * scale;
            let center = (width as f32 - dot - inset, dot + inset);
            crate::pixels::paint_private_dot(px, width, size, center, dot, true);
        }
        let r = UpdateLayeredWindow(
            hwnd,
            None,
            Some(&pos),
            Some(&SIZE {
                cx: width,
                cy: size,
            }),
            Some(dc),
            Some(&POINT { x: 0, y: 0 }),
            COLORREF(0),
            Some(&blend(255)),
            ULW_ALPHA,
        );
        if !font.is_invalid() {
            SelectObject(dc, old_font);
            let _ = DeleteObject(HGDIOBJ(font.0));
        }
        SelectObject(dc, old_bmp);
        let _ = DeleteObject(HGDIOBJ(bmp.0));
        let _ = DeleteDC(dc);
        r
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    // A panic must not unwind into the host application (that aborts it).
    std::panic::catch_unwind(|| unsafe { wndproc_inner(hwnd, msg, wparam, lparam) })
        .unwrap_or(LRESULT(0))
}

unsafe fn wndproc_inner(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    unsafe {
        match msg {
            WM_NCDESTROY => {
                FADES.with(|f| {
                    if let Ok(mut f) = f.try_borrow_mut() {
                        f.retain(|(h, _)| *h != hwnd.0 as isize);
                    }
                });
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
            WM_TIMER if wparam.0 == TIMER_HOLD => {
                let _ = KillTimer(Some(hwnd), TIMER_HOLD);
                FADES.with(|f| {
                    let mut f = f.borrow_mut();
                    f.retain(|(h, _)| *h != hwnd.0 as isize);
                    f.push((hwnd.0 as isize, Instant::now()));
                });
                SetTimer(Some(hwnd), TIMER_FADE, 15, None);
                LRESULT(0)
            }
            WM_TIMER if wparam.0 == TIMER_FADE => {
                let start = FADES.with(|f| {
                    f.borrow()
                        .iter()
                        .find(|(h, _)| *h == hwnd.0 as isize)
                        .map(|x| x.1)
                });
                let t = start.map_or(1.0, |s| s.elapsed().as_secs_f32() * 1000.0 / FADE_MS);
                if t >= 1.0 {
                    let _ = KillTimer(Some(hwnd), TIMER_FADE);
                    let _ = ShowWindow(hwnd, SW_HIDE);
                } else {
                    let a = ((1.0 - t) * 255.0) as u8;
                    let _ = UpdateLayeredWindow(
                        hwnd,
                        None,
                        None,
                        None,
                        None,
                        None,
                        COLORREF(0),
                        Some(&blend(a)),
                        ULW_ALPHA,
                    );
                }
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::paint_badge;

    #[test]
    fn badge_corners_are_clear_and_center_is_opaque() {
        let (w, h) = (32, 32);
        let mut px = vec![0u32; (w * h) as usize];
        // Put a white glyph pixel at the center.
        px[(16 * w + 16) as usize] = 0x00_FF_FF_FF;
        let bg = [32.0, 32.0, 32.0];
        let border = [96.0, 96.0, 96.0];
        let fg = [240.0, 240.0, 240.0];

        crate::pixels::tests::with_unmasked_fp_exceptions(|| {
            paint_badge(&mut px, w, h, 1.0, bg, border, fg);
        });

        assert_eq!(px[0], 0, "outside rounded corner stays transparent");
        assert_eq!(px[(16 * w + 16) as usize], 0xFF_F0_F0_F0);
        assert_eq!(px[(16 * w + 10) as usize], 0xFF_20_20_20);
    }
}
