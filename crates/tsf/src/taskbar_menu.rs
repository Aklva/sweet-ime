//! Fluent taskbar context menu rendered with Direct2D / DirectWrite and
//! Windows 11 acrylic blur, centered horizontally on the cursor.

use std::cell::{Cell, RefCell};
use std::sync::Once;
use std::time::Instant;

use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D_SIZE_U, D2D1_ALPHA_MODE_IGNORE, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F,
    D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_CAP_STYLE_ROUND, D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT,
    D2D1_ELLIPSE, D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_LINE_JOIN_ROUND,
    D2D1_RENDER_TARGET_PROPERTIES, D2D1_RENDER_TARGET_TYPE_SOFTWARE, D2D1_ROUNDED_RECT,
    D2D1_STROKE_STYLE_PROPERTIES, D2D1_TEXT_ANTIALIAS_MODE_CLEARTYPE,
    D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE, D2D1CreateFactory, ID2D1Factory, ID2D1RenderTarget,
    ID2D1StrokeStyle,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD,
    DWRITE_PARAGRAPH_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_CENTER,
    DWRITE_TEXT_ALIGNMENT_TRAILING, DWRITE_TEXT_METRICS, DWRITE_WORD_WRAPPING_NO_WRAP,
    DWriteCreateFactory, IDWriteFactory, IDWriteTextLayout,
};
use windows::Win32::Graphics::Dwm::{
    DWMWA_BORDER_COLOR, DWMWA_USE_IMMERSIVE_DARK_MODE, DWMWA_WINDOW_CORNER_PREFERENCE,
    DWMWCP_ROUND, DwmSetWindowAttribute,
};
use windows::Win32::Graphics::Gdi::{
    BeginPaint, EndPaint, GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromPoint,
    PAINTSTRUCT,
};
use windows::Win32::UI::Controls::WM_MOUSELEAVE;
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, SetActiveWindow, TME_LEAVE, TRACKMOUSEEVENT, TrackMouseEvent, VK_DOWN,
    VK_ESCAPE, VK_LBUTTON, VK_MBUTTON, VK_RBUTTON, VK_RETURN, VK_SPACE, VK_UP,
};
use windows::Win32::UI::WindowsAndMessaging::{
    CS_HREDRAW, CS_VREDRAW, CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW,
    GetCursorPos, GetForegroundWindow, GetMessageW, GetWindowRect, HWND_TOPMOST, IDC_ARROW,
    IsWindow, KillTimer, LoadCursorW, MSG, PostQuitMessage, RegisterClassExW, SW_HIDE,
    SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SWP_SHOWWINDOW, SetForegroundWindow,
    SetTimer, SetWindowPos, ShowWindow, TranslateMessage, WM_ACTIVATE, WM_CANCELMODE, WM_CLOSE,
    WM_DESTROY, WM_KEYDOWN, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_PAINT, WM_TIMER,
    WNDCLASSEXW, WS_EX_LAYERED, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_POPUP,
};
use windows_core::{Interface, PCWSTR, Result, w};
use windows_numerics::Vector2;

use crate::acrylic::BlurQueue;
use crate::candidate_window::{
    Backdrop, LayeredBitmap, Palette, RainbowBorder, create_backdrop, create_text_format,
    draw_rainbow_border, make_rainbow_border, palette, rgb, wide,
};
use crate::langbar::{MENU_ABOUT, MENU_DIRECT, MENU_PRIVATE, MENU_ROMAN, MENU_SETTINGS};
use crate::pixels::PRIVATE_RED;

const CLASS_NAME: PCWSTR = w!("SweetImeTaskbarMenu");
const TIMER_ANIM: usize = 1;
const FRAME_MS: u32 = 16;

// Layout in DIPs.
const PAD: f32 = 6.0;
const GAMING_PAD: f32 = 6.0;
const ROW_H: f32 = 36.0;
const SEP_H: f32 = 11.0;
const MIN_W: f32 = 236.0;
const MAX_W: f32 = 320.0;
const FONT_SIZE: f32 = 14.0;
const BADGE_FONT_SIZE: f32 = 11.5;
const LEFT_COL_W: f32 = 36.0;
const RIGHT_PAD: f32 = 12.0;
const GAP_FROM_CURSOR: f32 = 8.0;
const EDGE_MARGIN: f32 = 6.0;
const FADE_MS: f32 = 90.0;
const SLIDE_MS: f32 = 70.0;

pub(crate) struct MenuConfig<'a> {
    pub open: bool,
    pub private: bool,
    pub gaming_mode: bool,
    pub window_fade: bool,
    pub font_family: &'a str,
}

#[derive(Clone, Copy)]
enum ActionIcon {
    Sliders,
    Info,
}

enum RowKind {
    Radio {
        id: u32,
        label: &'static str,
        badge: &'static str,
        selected: bool,
    },
    Toggle {
        id: u32,
        label: &'static str,
        checked: bool,
    },
    Action {
        id: u32,
        label: &'static str,
        icon: ActionIcon,
        hint: Option<&'static str>,
    },
    Separator,
}

impl RowKind {
    fn id(&self) -> Option<u32> {
        match *self {
            Self::Radio { id, .. } | Self::Toggle { id, .. } | Self::Action { id, .. } => Some(id),
            Self::Separator => None,
        }
    }

    fn label(&self) -> Option<&'static str> {
        match *self {
            Self::Radio { label, .. } | Self::Toggle { label, .. } | Self::Action { label, .. } => {
                Some(label)
            }
            Self::Separator => None,
        }
    }

    fn label_weight(&self) -> windows::Win32::Graphics::DirectWrite::DWRITE_FONT_WEIGHT {
        match self {
            Self::Radio { selected: true, .. } => DWRITE_FONT_WEIGHT_SEMI_BOLD,
            _ => DWRITE_FONT_WEIGHT_NORMAL,
        }
    }

    fn right_reserved(&self) -> f32 {
        match self {
            Self::Radio { .. } => 36.0,
            Self::Toggle { .. } => 48.0,
            Self::Action { hint: Some(_), .. } => 56.0,
            Self::Action { hint: None, .. } => 24.0,
            Self::Separator => 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct RowRect {
    id: Option<u32>,
    top: f32,
    bottom: f32,
}

fn build_rows(open: bool, private: bool) -> Vec<RowKind> {
    vec![
        RowKind::Radio {
            id: MENU_ROMAN,
            label: "ローマ字",
            badge: "あ",
            selected: open,
        },
        RowKind::Radio {
            id: MENU_DIRECT,
            label: "直接入力",
            badge: "A",
            selected: !open,
        },
        RowKind::Separator,
        RowKind::Toggle {
            id: MENU_PRIVATE,
            label: "プライベートモード",
            checked: private,
        },
        RowKind::Separator,
        RowKind::Action {
            id: MENU_SETTINGS,
            label: "設定",
            icon: ActionIcon::Sliders,
            hint: None,
        },
        RowKind::Action {
            id: MENU_ABOUT,
            label: "Sweet IME について",
            icon: ActionIcon::Info,
            hint: Some(concat!("v", env!("CARGO_PKG_VERSION"))),
        },
    ]
}

fn layout_rows(rows: &[RowKind], pad: f32) -> (Vec<RowRect>, f32) {
    let mut out = Vec::with_capacity(rows.len());
    let mut y = pad;
    for row in rows {
        let h = match row {
            RowKind::Separator => SEP_H,
            _ => ROW_H,
        };
        out.push(RowRect {
            id: row.id(),
            top: y,
            bottom: y + h,
        });
        y += h;
    }
    (out, y + pad)
}

fn hit_test(rects: &[RowRect], pad: f32, width: f32, x_dip: f32, y_dip: f32) -> Option<usize> {
    if x_dip < pad || x_dip >= width - pad {
        return None;
    }
    rects
        .iter()
        .position(|r| r.id.is_some() && y_dip >= r.top && y_dip < r.bottom)
}

fn step_actionable(rects: &[RowRect], current: Option<usize>, delta: i32) -> Option<usize> {
    let actionable: Vec<usize> = rects
        .iter()
        .enumerate()
        .filter_map(|(i, r)| r.id.map(|_| i))
        .collect();
    if actionable.is_empty() {
        return None;
    }
    let Some(cur) = current else {
        return if delta >= 0 {
            actionable.first().copied()
        } else {
            actionable.last().copied()
        };
    };
    let pos = actionable.iter().position(|&i| i == cur);
    let next = match pos {
        Some(p) => {
            let len = actionable.len() as isize;
            ((p as isize + delta.signum() as isize).rem_euclid(len)) as usize
        }
        None if delta >= 0 => 0,
        None => actionable.len() - 1,
    };
    Some(actionable[next])
}

fn place_centered(cursor: POINT, work: RECT, w_px: i32, h_px: i32, scale: f32) -> (i32, i32) {
    let margin = (EDGE_MARGIN * scale).round() as i32;
    let gap = (GAP_FROM_CURSOR * scale).round() as i32;
    let min_x = work.left + margin;
    let max_x = (work.right - margin - w_px).max(min_x);
    let x = (cursor.x - w_px / 2).clamp(min_x, max_x);

    let min_y = work.top + margin;
    let max_y = (work.bottom - margin - h_px).max(min_y);
    let above_y = (cursor.y - gap - h_px).min(max_y);
    let below_y = (cursor.y + gap).max(min_y);
    let y = if above_y >= min_y {
        above_y
    } else if below_y + h_px <= work.bottom - margin {
        below_y
    } else {
        above_y.clamp(min_y, max_y)
    };
    (x, y)
}

unsafe fn monitor_work_area(pt: POINT) -> RECT {
    let mut mi = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    let mon = unsafe { MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST) };
    if unsafe { GetMonitorInfoW(mon, &mut mi).as_bool() } {
        return mi.rcWork;
    }
    RECT {
        left: i32::MIN / 2,
        top: i32::MIN / 2,
        right: i32::MAX / 2,
        bottom: i32::MAX / 2,
    }
}

struct ActiveMenu {
    hwnd: HWND,
    backdrop: Option<Backdrop>,
    d2d: ID2D1Factory,
    pal: Palette,
    has_dwm_border: bool,
    gaming_mode: bool,
    fade_enabled: bool,
    rainbow_border: Option<RainbowBorder>,
    stroke_round: ID2D1StrokeStyle,
    rows: Vec<RowKind>,
    rects: Vec<RowRect>,
    labels: Vec<Option<(IDWriteTextLayout, f32)>>,
    hints: Vec<Option<(IDWriteTextLayout, DWRITE_TEXT_METRICS)>>,
    badges: Vec<Option<(IDWriteTextLayout, DWRITE_TEXT_METRICS)>>,
    scale: f32,
    width_dip: f32,
    height_dip: f32,
    hovered: Option<usize>,
    pressed: Option<usize>,
    highlight_visible: bool,
    highlight_from_y: f32,
    highlight_to_y: f32,
    highlight_anim: Instant,
    shown_at: Instant,
    tracking_mouse: bool,
    armed: bool,
    activated: bool,
    waiting_rbutton_release: bool,
    prev_mouse_down: bool,
    chosen: Option<u32>,
    closed_by_us: bool,
    done: bool,
}

impl ActiveMenu {
    fn new(
        hwnd: HWND,
        d2d: ID2D1Factory,
        dwrite: IDWriteFactory,
        pal: Palette,
        scale: f32,
        config: &MenuConfig<'_>,
    ) -> Result<Self> {
        let regular_format = create_text_format(
            &dwrite,
            config.font_family,
            FONT_SIZE,
            DWRITE_FONT_WEIGHT_NORMAL,
        )?;
        let bold_format = create_text_format(
            &dwrite,
            config.font_family,
            FONT_SIZE,
            DWRITE_FONT_WEIGHT_SEMI_BOLD,
        )?;
        let small_format = create_text_format(
            &dwrite,
            "Segoe UI Variable Text",
            BADGE_FONT_SIZE,
            DWRITE_FONT_WEIGHT_NORMAL,
        )?;
        let badge_format = create_text_format(
            &dwrite,
            config.font_family,
            BADGE_FONT_SIZE,
            DWRITE_FONT_WEIGHT_SEMI_BOLD,
        )?;
        unsafe {
            let _ = small_format.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_TRAILING);
            let _ = small_format.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
            let _ = badge_format.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER);
            let _ = badge_format.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER);
        }
        let stroke_round = unsafe {
            let props = D2D1_STROKE_STYLE_PROPERTIES {
                startCap: D2D1_CAP_STYLE_ROUND,
                endCap: D2D1_CAP_STYLE_ROUND,
                lineJoin: D2D1_LINE_JOIN_ROUND,
                ..Default::default()
            };
            d2d.CreateStrokeStyle(&props, None)?
        };

        let pad = PAD + if config.gaming_mode { GAMING_PAD } else { 0.0 };
        let rows = build_rows(config.open, config.private);
        let (rects, height_dip) = layout_rows(&rows, pad);

        let mut needed_w = MIN_W;
        for row in &rows {
            if let Some(text) = row.label() {
                let fmt = if row.label_weight() == DWRITE_FONT_WEIGHT_SEMI_BOLD {
                    &bold_format
                } else {
                    &regular_format
                };
                if let Ok(layout) =
                    unsafe { dwrite.CreateTextLayout(&wide(text), fmt, MAX_W, ROW_H) }
                {
                    let _ = unsafe { layout.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP) };
                    let mut m = DWRITE_TEXT_METRICS::default();
                    let _ = unsafe { layout.GetMetrics(&mut m) };
                    let w = pad * 2.0
                        + LEFT_COL_W
                        + m.widthIncludingTrailingWhitespace
                        + row.right_reserved()
                        + RIGHT_PAD;
                    needed_w = needed_w.max(w);
                }
            }
        }
        let width_dip = needed_w.clamp(MIN_W, MAX_W).ceil();

        let labels: Vec<_> = rows
            .iter()
            .map(|row| {
                let text = row.label()?;
                let max_text_w =
                    (width_dip - pad * 2.0 - LEFT_COL_W - row.right_reserved() - RIGHT_PAD)
                        .max(1.0);
                let fmt = if row.label_weight() == DWRITE_FONT_WEIGHT_SEMI_BOLD {
                    &bold_format
                } else {
                    &regular_format
                };
                let layout = unsafe {
                    dwrite
                        .CreateTextLayout(&wide(text), fmt, max_text_w, ROW_H)
                        .ok()?
                };
                let _ = unsafe { layout.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP) };
                let mut m = DWRITE_TEXT_METRICS::default();
                let _ = unsafe { layout.GetMetrics(&mut m) };
                Some((layout, m.height.min(ROW_H)))
            })
            .collect();

        let hints: Vec<_> = rows
            .iter()
            .map(|row| match row {
                RowKind::Action {
                    hint: Some(hint), ..
                } => {
                    let layout = unsafe {
                        dwrite
                            .CreateTextLayout(&wide(hint), &small_format, 64.0, ROW_H)
                            .ok()?
                    };
                    let mut m = DWRITE_TEXT_METRICS::default();
                    let _ = unsafe { layout.GetMetrics(&mut m) };
                    Some((layout, m))
                }
                _ => None,
            })
            .collect();

        let badges: Vec<_> = rows
            .iter()
            .map(|row| match row {
                RowKind::Radio { badge, .. } => {
                    let layout = unsafe {
                        dwrite
                            .CreateTextLayout(&wide(badge), &badge_format, 22.0, 19.0)
                            .ok()?
                    };
                    let mut m = DWRITE_TEXT_METRICS::default();
                    let _ = unsafe { layout.GetMetrics(&mut m) };
                    Some((layout, m))
                }
                _ => None,
            })
            .collect();

        let now = Instant::now();
        let shown_at = if config.window_fade {
            now
        } else {
            now.checked_sub(std::time::Duration::from_secs(1))
                .unwrap_or(now)
        };

        Ok(Self {
            hwnd,
            backdrop: None,
            d2d,
            pal,
            has_dwm_border: true,
            gaming_mode: config.gaming_mode,
            fade_enabled: config.window_fade,
            rainbow_border: None,
            stroke_round,
            rows,
            rects,
            labels,
            hints,
            badges,
            scale,
            width_dip,
            height_dip,
            hovered: None,
            pressed: None,
            highlight_visible: false,
            highlight_from_y: 0.0,
            highlight_to_y: 0.0,
            highlight_anim: now,
            shown_at,
            tracking_mouse: false,
            armed: false,
            activated: false,
            waiting_rbutton_release: false,
            prev_mouse_down: false,
            chosen: None,
            closed_by_us: false,
            done: false,
        })
    }

    fn pad(&self) -> f32 {
        PAD + if self.gaming_mode { GAMING_PAD } else { 0.0 }
    }

    fn highlight_y(&self) -> f32 {
        let t = (self.highlight_anim.elapsed().as_secs_f32() * 1000.0 / SLIDE_MS).min(1.0);
        let e = 1.0 - (1.0 - t).powi(3);
        self.highlight_from_y + (self.highlight_to_y - self.highlight_from_y) * e
    }

    fn fade_factor(&self) -> f32 {
        if !self.fade_enabled {
            return 1.0;
        }
        let t = (self.shown_at.elapsed().as_secs_f32() * 1000.0 / FADE_MS).min(1.0);
        1.0 - (1.0 - t).powi(3)
    }

    fn animating(&self) -> bool {
        self.gaming_mode
            || (self.highlight_visible
                && self.highlight_anim.elapsed().as_secs_f32() * 1000.0 < SLIDE_MS)
            || (self.fade_enabled && self.shown_at.elapsed().as_secs_f32() * 1000.0 < FADE_MS)
    }

    fn set_hover(&mut self, index: Option<usize>) -> bool {
        if self.hovered == index {
            return false;
        }
        let current_y = if self.highlight_visible {
            Some(self.highlight_y())
        } else {
            None
        };
        self.hovered = index;
        if let Some(idx) = index {
            let target_y = self.rects[idx].top;
            self.highlight_from_y = current_y.unwrap_or(target_y);
            self.highlight_to_y = target_y;
            self.highlight_anim = Instant::now();
            self.highlight_visible = true;
        } else {
            self.highlight_visible = false;
        }
        true
    }

    fn commit(&mut self, idx: usize) {
        if let Some(id) = self.rects.get(idx).and_then(|r| r.id) {
            self.chosen = Some(id);
            self.closed_by_us = true;
            self.done = true;
        }
    }

    fn dismiss(&mut self, by_us: bool) {
        self.closed_by_us = by_us;
        self.done = true;
    }

    fn render(&mut self) -> Result<()> {
        let w_px = (self.width_dip * self.scale).round().max(1.0) as u32;
        let h_px = (self.height_dip * self.scale).round().max(1.0) as u32;
        let size = D2D_SIZE_U {
            width: w_px,
            height: h_px,
        };
        let per_pixel_alpha = self.pal.bg_alpha < 1.0;
        let bitmap = LayeredBitmap::new(size)?;
        let rc = RECT {
            left: 0,
            top: 0,
            right: w_px as i32,
            bottom: h_px as i32,
        };
        let props = D2D1_RENDER_TARGET_PROPERTIES {
            r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
            pixelFormat: D2D1_PIXEL_FORMAT {
                format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM,
                alphaMode: if per_pixel_alpha {
                    D2D1_ALPHA_MODE_PREMULTIPLIED
                } else {
                    D2D1_ALPHA_MODE_IGNORE
                },
            },
            ..Default::default()
        };
        let target = unsafe { self.d2d.CreateDCRenderTarget(&props)? };
        unsafe { target.BindDC(bitmap.dc(), &rc)? };
        let rt: ID2D1RenderTarget = target.cast()?;
        // Each frame draws into a new target, and Direct2D brushes belong to
        // the target that created them.
        self.rainbow_border = if self.gaming_mode {
            make_rainbow_border(&rt).ok()
        } else {
            None
        };
        let frame = MenuFrame {
            pal: self.pal,
            stroke_round: &self.stroke_round,
            rows: &self.rows,
            rects: &self.rects,
            labels: &self.labels,
            hints: &self.hints,
            badges: &self.badges,
            width: self.width_dip,
            height: self.height_dip,
            pad: self.pad(),
            scale: self.scale,
            per_pixel_alpha,
            has_dwm_border: self.has_dwm_border,
            highlight_y: self.highlight_visible.then(|| self.highlight_y()),
            rainbow_border: self.rainbow_border.as_ref(),
            elapsed: self.shown_at.elapsed().as_secs_f32(),
        };
        render_menu_surface(&rt, &frame)?;
        let fade = self.fade_factor();
        let alpha = if per_pixel_alpha {
            (255.0 * fade).round().clamp(0.0, 255.0) as u8
        } else {
            (255.0 * self.pal.bg_alpha * fade).round().clamp(0.0, 255.0) as u8
        };
        bitmap.present(self.hwnd, alpha, per_pixel_alpha)
    }
}

fn accent_knob_color(c: D2D1_COLOR_F) -> D2D1_COLOR_F {
    let lin = |v: f32| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let lum = 0.2126 * lin(c.r) + 0.7152 * lin(c.g) + 0.0722 * lin(c.b);
    if lum >= 0.179 {
        rgb(0x14, 0x14, 0x18, 1.0)
    } else {
        rgb(0xff, 0xff, 0xff, 1.0)
    }
}

/// Everything one frame of the menu draws, laid out in DIPs.
struct MenuFrame<'a> {
    pal: Palette,
    stroke_round: &'a ID2D1StrokeStyle,
    rows: &'a [RowKind],
    rects: &'a [RowRect],
    labels: &'a [Option<(IDWriteTextLayout, f32)>],
    hints: &'a [Option<(IDWriteTextLayout, DWRITE_TEXT_METRICS)>],
    badges: &'a [Option<(IDWriteTextLayout, DWRITE_TEXT_METRICS)>],
    width: f32,
    height: f32,
    pad: f32,
    /// Device pixels per DIP.
    scale: f32,
    /// The surface has its own alpha channel (grayscale text antialiasing).
    per_pixel_alpha: bool,
    has_dwm_border: bool,
    /// Top of the hover highlight, when it shows.
    highlight_y: Option<f32>,
    rainbow_border: Option<&'a RainbowBorder>,
    /// Seconds since the menu opened, for the rainbow border.
    elapsed: f32,
}

fn render_menu_surface(rt: &ID2D1RenderTarget, frame: &MenuFrame) -> Result<()> {
    let MenuFrame {
        pal,
        stroke_round,
        rows,
        rects,
        labels,
        hints,
        badges,
        width,
        height,
        pad,
        scale,
        per_pixel_alpha,
        has_dwm_border,
        highlight_y,
        rainbow_border,
        elapsed,
    } = *frame;
    let dpi = 96.0 * scale;
    unsafe {
        rt.SetDpi(dpi, dpi);
        rt.SetTextAntialiasMode(if per_pixel_alpha {
            D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE
        } else {
            D2D1_TEXT_ANTIALIAS_MODE_CLEARTYPE
        });
        let text_brush = rt.CreateSolidColorBrush(&pal.text, None)?;
        let sub_brush = rt.CreateSolidColorBrush(&pal.sub, None)?;
        let sub_muted = rt.CreateSolidColorBrush(&D2D1_COLOR_F { a: 0.65, ..pal.sub }, None)?;
        let sep_brush = rt.CreateSolidColorBrush(&D2D1_COLOR_F { a: 0.22, ..pal.sub }, None)?;
        let hover_brush = rt.CreateSolidColorBrush(&pal.hover, None)?;
        let accent_brush = rt.CreateSolidColorBrush(&pal.accent, None)?;
        let accent_soft = rt.CreateSolidColorBrush(
            &D2D1_COLOR_F {
                a: 0.16,
                ..pal.accent
            },
            None,
        )?;
        let accent_ring = rt.CreateSolidColorBrush(
            &D2D1_COLOR_F {
                a: 0.45,
                ..pal.accent
            },
            None,
        )?;
        let chip_off_brush =
            rt.CreateSolidColorBrush(&D2D1_COLOR_F { a: 0.08, ..pal.sub }, None)?;
        let red_col = rgb(
            PRIVATE_RED.0 as u8,
            PRIVATE_RED.1 as u8,
            PRIVATE_RED.2 as u8,
            1.0,
        );
        let red_brush = rt.CreateSolidColorBrush(&red_col, None)?;
        let red_halo = rt.CreateSolidColorBrush(&D2D1_COLOR_F { a: 0.20, ..red_col }, None)?;
        let accent_knob_brush = rt.CreateSolidColorBrush(&accent_knob_color(pal.accent), None)?;
        let bg_brush = rt.CreateSolidColorBrush(&pal.bg, None)?;
        let off_fill = rt.CreateSolidColorBrush(&D2D1_COLOR_F { a: 0.12, ..pal.sub }, None)?;
        let border = if !has_dwm_border {
            Some(rt.CreateSolidColorBrush(&D2D1_COLOR_F { a: 0.25, ..pal.sub }, None)?)
        } else {
            None
        };

        rt.BeginDraw();
        let mut bg = pal.bg;
        if per_pixel_alpha {
            bg.a = pal.bg_alpha;
        }
        rt.Clear(Some(&bg));

        if let Some(top) = highlight_y {
            let pill = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: pad,
                    top: top + 2.0,
                    right: (width - pad).max(pad),
                    bottom: top + ROW_H - 2.0,
                },
                radiusX: 5.0,
                radiusY: 5.0,
            };
            rt.FillRoundedRectangle(&pill, &hover_brush);
            let bar = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: pad,
                    top: top + 9.0,
                    right: pad + 3.0,
                    bottom: top + ROW_H - 9.0,
                },
                radiusX: 1.5,
                radiusY: 1.5,
            };
            rt.FillRoundedRectangle(&bar, &accent_brush);
        }

        let icon_cx = pad + LEFT_COL_W / 2.0 + 1.0;
        let text_x = pad + LEFT_COL_W;
        let right_edge = width - pad - RIGHT_PAD;

        for (i, (row, rect)) in rows.iter().zip(rects.iter()).enumerate() {
            let cy = (rect.top + rect.bottom) / 2.0;
            match row {
                RowKind::Separator => {
                    rt.DrawLine(
                        Vector2 {
                            x: pad + 10.0,
                            y: cy,
                        },
                        Vector2 {
                            x: (width - pad - 10.0).max(pad + 10.0),
                            y: cy,
                        },
                        &sep_brush,
                        1.0,
                        None,
                    );
                    continue;
                }
                RowKind::Radio { selected, .. } => {
                    let outer = D2D1_ELLIPSE {
                        point: Vector2 { x: icon_cx, y: cy },
                        radiusX: 6.2,
                        radiusY: 6.2,
                    };
                    if *selected {
                        rt.DrawEllipse(&outer, &accent_brush, 1.5, None);
                        let inner = D2D1_ELLIPSE {
                            point: Vector2 { x: icon_cx, y: cy },
                            radiusX: 3.0,
                            radiusY: 3.0,
                        };
                        rt.FillEllipse(&inner, &accent_brush);
                    } else {
                        rt.DrawEllipse(&outer, &sub_muted, 1.4, None);
                    }
                    if let Some((badge_layout, _)) = &badges[i] {
                        let chip = D2D1_ROUNDED_RECT {
                            rect: D2D_RECT_F {
                                left: right_edge - 22.0,
                                top: cy - 9.5,
                                right: right_edge,
                                bottom: cy + 9.5,
                            },
                            radiusX: 4.5,
                            radiusY: 4.5,
                        };
                        if *selected {
                            rt.FillRoundedRectangle(&chip, &accent_soft);
                            rt.DrawRoundedRectangle(&chip, &accent_ring, 1.0, None);
                        } else {
                            rt.FillRoundedRectangle(&chip, &chip_off_brush);
                        }
                        rt.DrawTextLayout(
                            Vector2 {
                                x: right_edge - 22.0,
                                y: cy - 9.5,
                            },
                            badge_layout,
                            if *selected { &accent_brush } else { &sub_brush },
                            D2D1_DRAW_TEXT_OPTIONS_CLIP,
                        );
                    }
                }
                RowKind::Toggle { checked, .. } => {
                    if *checked {
                        rt.FillEllipse(
                            &D2D1_ELLIPSE {
                                point: Vector2 { x: icon_cx, y: cy },
                                radiusX: 6.2,
                                radiusY: 6.2,
                            },
                            &red_halo,
                        );
                        rt.FillEllipse(
                            &D2D1_ELLIPSE {
                                point: Vector2 { x: icon_cx, y: cy },
                                radiusX: 3.8,
                                radiusY: 3.8,
                            },
                            &red_brush,
                        );
                    } else {
                        rt.DrawEllipse(
                            &D2D1_ELLIPSE {
                                point: Vector2 { x: icon_cx, y: cy },
                                radiusX: 4.6,
                                radiusY: 4.6,
                            },
                            &sub_muted,
                            1.4,
                            None,
                        );
                    }
                    let pill = D2D1_ROUNDED_RECT {
                        rect: D2D_RECT_F {
                            left: right_edge - 34.0,
                            top: cy - 9.0,
                            right: right_edge,
                            bottom: cy + 9.0,
                        },
                        radiusX: 9.0,
                        radiusY: 9.0,
                    };
                    if *checked {
                        rt.FillRoundedRectangle(&pill, &accent_brush);
                        rt.FillEllipse(
                            &D2D1_ELLIPSE {
                                point: Vector2 {
                                    x: right_edge - 9.0,
                                    y: cy,
                                },
                                radiusX: 6.0,
                                radiusY: 6.0,
                            },
                            &accent_knob_brush,
                        );
                    } else {
                        rt.FillRoundedRectangle(&pill, &off_fill);
                        rt.DrawRoundedRectangle(&pill, &sub_muted, 1.3, None);
                        rt.FillEllipse(
                            &D2D1_ELLIPSE {
                                point: Vector2 {
                                    x: right_edge - 25.0,
                                    y: cy,
                                },
                                radiusX: 5.4,
                                radiusY: 5.4,
                            },
                            &sub_brush,
                        );
                    }
                }
                RowKind::Action { icon, .. } => {
                    match icon {
                        ActionIcon::Sliders => {
                            let y1 = cy - 3.2;
                            let y2 = cy + 3.2;
                            rt.DrawLine(
                                Vector2 {
                                    x: icon_cx - 5.5,
                                    y: y1,
                                },
                                Vector2 {
                                    x: icon_cx + 5.5,
                                    y: y1,
                                },
                                &sub_brush,
                                1.4,
                                stroke_round,
                            );
                            rt.DrawLine(
                                Vector2 {
                                    x: icon_cx - 5.5,
                                    y: y2,
                                },
                                Vector2 {
                                    x: icon_cx + 5.5,
                                    y: y2,
                                },
                                &sub_brush,
                                1.4,
                                stroke_round,
                            );
                            let k1 = D2D1_ELLIPSE {
                                point: Vector2 {
                                    x: icon_cx - 2.0,
                                    y: y1,
                                },
                                radiusX: 2.0,
                                radiusY: 2.0,
                            };
                            let k2 = D2D1_ELLIPSE {
                                point: Vector2 {
                                    x: icon_cx + 2.0,
                                    y: y2,
                                },
                                radiusX: 2.0,
                                radiusY: 2.0,
                            };
                            rt.FillEllipse(&k1, &bg_brush);
                            rt.DrawEllipse(&k1, &sub_brush, 1.4, None);
                            rt.FillEllipse(&k2, &bg_brush);
                            rt.DrawEllipse(&k2, &sub_brush, 1.4, None);
                        }
                        ActionIcon::Info => {
                            rt.DrawEllipse(
                                &D2D1_ELLIPSE {
                                    point: Vector2 { x: icon_cx, y: cy },
                                    radiusX: 6.0,
                                    radiusY: 6.0,
                                },
                                &sub_brush,
                                1.4,
                                None,
                            );
                            rt.DrawLine(
                                Vector2 {
                                    x: icon_cx,
                                    y: cy - 0.5,
                                },
                                Vector2 {
                                    x: icon_cx,
                                    y: cy + 3.0,
                                },
                                &sub_brush,
                                1.5,
                                stroke_round,
                            );
                            rt.FillEllipse(
                                &D2D1_ELLIPSE {
                                    point: Vector2 {
                                        x: icon_cx,
                                        y: cy - 3.0,
                                    },
                                    radiusX: 0.9,
                                    radiusY: 0.9,
                                },
                                &sub_brush,
                            );
                        }
                    }
                    if let Some((hint_layout, _)) = &hints[i] {
                        rt.DrawTextLayout(
                            Vector2 {
                                x: right_edge - 64.0,
                                y: rect.top,
                            },
                            hint_layout,
                            &sub_muted,
                            D2D1_DRAW_TEXT_OPTIONS_CLIP,
                        );
                    } else {
                        // Crisp right chevron for the Settings action.
                        let rx = right_edge - 2.0;
                        rt.DrawLine(
                            Vector2 {
                                x: rx - 4.0,
                                y: cy - 4.0,
                            },
                            Vector2 { x: rx, y: cy },
                            &sub_muted,
                            1.4,
                            stroke_round,
                        );
                        rt.DrawLine(
                            Vector2 { x: rx, y: cy },
                            Vector2 {
                                x: rx - 4.0,
                                y: cy + 4.0,
                            },
                            &sub_muted,
                            1.4,
                            stroke_round,
                        );
                    }
                }
            }
            if let Some((layout, h)) = &labels[i] {
                rt.DrawTextLayout(
                    Vector2 {
                        x: text_x,
                        y: rect.top + (ROW_H - h) / 2.0,
                    },
                    layout,
                    &text_brush,
                    D2D1_DRAW_TEXT_OPTIONS_CLIP | D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT,
                );
            }
        }

        if let Some(border) = &border {
            rt.DrawRoundedRectangle(
                &D2D1_ROUNDED_RECT {
                    rect: D2D_RECT_F {
                        left: 0.5,
                        top: 0.5,
                        right: width - 0.5,
                        bottom: height - 0.5,
                    },
                    radiusX: 7.5,
                    radiusY: 7.5,
                },
                border,
                1.0,
                None,
            );
        }

        if let Some(brushes) = rainbow_border {
            draw_rainbow_border(rt, brushes, width, height, elapsed);
        }

        rt.EndDraw(None, None)
    }
}

thread_local! {
    static MENU_OPEN: Cell<bool> = const { Cell::new(false) };
    static ACTIVE: RefCell<Option<ActiveMenu>> = const { RefCell::new(None) };
}

struct OpenGuard;

impl Drop for OpenGuard {
    fn drop(&mut self) {
        MENU_OPEN.with(|open| open.set(false));
    }
}

fn register_class() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        // Omit CS_DROPSHADOW so legacy SysShadow does not darken translucent
        // / acrylic backgrounds; DWMWCP_ROUND provides the native shadow.
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_HREDRAW | CS_VREDRAW,
            lpfnWndProc: Some(wndproc),
            hInstance: crate::dll_instance(),
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            lpszClassName: CLASS_NAME,
            ..Default::default()
        };
        RegisterClassExW(&wc);
    });
}

fn with_active<R>(hwnd: HWND, f: impl FnOnce(&mut ActiveMenu) -> R) -> Option<R> {
    ACTIVE.with(|slot| {
        let mut borrow = slot.try_borrow_mut().ok()?;
        let active = borrow.as_mut()?;
        if active.hwnd != hwnd {
            return None;
        }
        Some(f(active))
    })
}

fn repaint_now(hwnd: HWND) {
    let _ = with_active(hwnd, |m| {
        if let Err(e) = m.render() {
            crate::debug_log!("taskbar menu: render failed: {e}");
        }
    });
}

fn any_mouse_button_down() -> bool {
    unsafe {
        (GetAsyncKeyState(VK_LBUTTON.0 as i32) < 0)
            || (GetAsyncKeyState(VK_RBUTTON.0 as i32) < 0)
            || (GetAsyncKeyState(VK_MBUTTON.0 as i32) < 0)
    }
}

fn cursor_outside_window(hwnd: HWND) -> bool {
    let mut pt = POINT::default();
    let mut rc = RECT::default();
    unsafe {
        if GetCursorPos(&mut pt).is_err() || GetWindowRect(hwnd, &mut rc).is_err() {
            return false;
        }
    }
    pt.x < rc.left || pt.x >= rc.right || pt.y < rc.top || pt.y >= rc.bottom
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    std::panic::catch_unwind(|| unsafe { wndproc_inner(hwnd, msg, wparam, lparam) })
        .unwrap_or(LRESULT(0))
}

unsafe fn wndproc_inner(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    match msg {
        WM_MOUSEMOVE => {
            let x = (lparam.0 & 0xFFFF) as i16 as f32;
            let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
            let need_track = with_active(hwnd, |m| {
                let first = !m.tracking_mouse;
                m.tracking_mouse = true;
                let idx = hit_test(&m.rects, m.pad(), m.width_dip, x / m.scale, y / m.scale);
                let changed = m.set_hover(idx);
                (first, changed)
            });
            if let Some((true, _)) = need_track {
                let mut tme = TRACKMOUSEEVENT {
                    cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32,
                    dwFlags: TME_LEAVE,
                    hwndTrack: hwnd,
                    dwHoverTime: 0,
                };
                unsafe {
                    let _ = TrackMouseEvent(&mut tme);
                }
            }
            if let Some((_, true)) = need_track {
                repaint_now(hwnd);
            }
            LRESULT(0)
        }
        WM_MOUSELEAVE => {
            let changed = with_active(hwnd, |m| {
                m.tracking_mouse = false;
                m.set_hover(None)
            });
            if changed == Some(true) {
                repaint_now(hwnd);
            }
            LRESULT(0)
        }
        WM_LBUTTONDOWN => {
            let x = (lparam.0 & 0xFFFF) as i16 as f32;
            let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
            let action = with_active(hwnd, |m| {
                let x_dip = x / m.scale;
                let y_dip = y / m.scale;
                if x_dip < 0.0 || y_dip < 0.0 || x_dip >= m.width_dip || y_dip >= m.height_dip {
                    m.dismiss(false);
                    return false;
                }
                let idx = hit_test(&m.rects, m.pad(), m.width_dip, x_dip, y_dip);
                m.pressed = idx;
                m.set_hover(idx)
            });
            if action == Some(true) {
                repaint_now(hwnd);
            }
            LRESULT(0)
        }
        WM_LBUTTONUP => {
            let x = (lparam.0 & 0xFFFF) as i16 as f32;
            let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
            let _ = with_active(hwnd, |m| {
                let idx = hit_test(&m.rects, m.pad(), m.width_dip, x / m.scale, y / m.scale);
                let pressed = m.pressed.take();
                if let (Some(a), Some(b)) = (pressed, idx)
                    && a == b
                {
                    m.commit(a);
                }
            });
            LRESULT(0)
        }
        WM_KEYDOWN => {
            let vk = wparam.0 as u16;
            let repaint = with_active(hwnd, |m| {
                if vk == VK_ESCAPE.0 {
                    m.dismiss(true);
                    false
                } else if vk == VK_UP.0 {
                    let next = step_actionable(&m.rects, m.hovered, -1);
                    m.set_hover(next)
                } else if vk == VK_DOWN.0 {
                    let next = step_actionable(&m.rects, m.hovered, 1);
                    m.set_hover(next)
                } else if vk == VK_RETURN.0 || vk == VK_SPACE.0 {
                    let target = m.hovered.or_else(|| step_actionable(&m.rects, None, 1));
                    if let Some(idx) = target {
                        m.commit(idx);
                    }
                    false
                } else {
                    false
                }
            });
            if repaint == Some(true) {
                repaint_now(hwnd);
            }
            LRESULT(0)
        }
        WM_ACTIVATE => {
            if (wparam.0 & 0xFFFF) == 0 {
                // Hiding the popup after a choice deactivates it; keep the
                // reason it closed.
                let _ = with_active(hwnd, |m| {
                    if m.armed && !m.done {
                        m.dismiss(false);
                    }
                });
            }
            // The default handling gives the activated popup keyboard focus.
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_CANCELMODE | WM_CLOSE | WM_DESTROY => {
            let _ = with_active(hwnd, |m| m.dismiss(false));
            unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
        }
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            unsafe {
                BeginPaint(hwnd, &mut ps);
            }
            repaint_now(hwnd);
            unsafe {
                let _ = EndPaint(hwnd, &ps);
            }
            LRESULT(0)
        }
        WM_TIMER if wparam.0 == TIMER_ANIM => {
            let should_repaint = with_active(hwnd, |m| {
                if m.waiting_rbutton_release {
                    if unsafe { GetAsyncKeyState(VK_RBUTTON.0 as i32) } >= 0 {
                        m.waiting_rbutton_release = false;
                        m.prev_mouse_down = any_mouse_button_down();
                    }
                } else if m.armed && (!m.activated || cursor_outside_window(hwnd)) {
                    let down = any_mouse_button_down();
                    if down && !m.prev_mouse_down && cursor_outside_window(hwnd) {
                        m.dismiss(false);
                        return false;
                    }
                    m.prev_mouse_down = down;
                }
                m.animating()
            });
            if should_repaint == Some(true) {
                repaint_now(hwnd);
            }
            LRESULT(0)
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

/// Shows the rich Fluent taskbar popup menu horizontally centered on the cursor
/// and returns the chosen menu command ID, if any.
pub(crate) fn show(
    owner: Option<HWND>,
    fallback_pt: POINT,
    config: &MenuConfig<'_>,
) -> Option<u32> {
    if MENU_OPEN.with(|open| open.replace(true)) {
        return None;
    }
    let _open_guard = OpenGuard;

    register_class();
    let d2d: ID2D1Factory =
        unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None) }.ok()?;
    let dwrite: IDWriteFactory = unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }.ok()?;
    let pal = palette();

    let mut cursor = POINT::default();
    if unsafe { GetCursorPos(&mut cursor) }.is_err() {
        cursor = fallback_pt;
    }

    let mut owners = Vec::new();
    if let Some(owner) = owner {
        owners.push(Some(owner));
    }
    owners.push(None);
    owners.dedup();
    let mut created = None;
    for candidate in owners {
        if let Ok(hwnd) = unsafe {
            CreateWindowExW(
                WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_LAYERED,
                CLASS_NAME,
                PCWSTR::null(),
                WS_POPUP,
                cursor.x,
                cursor.y,
                1,
                1,
                candidate,
                None,
                Some(crate::dll_instance()),
                None,
            )
        } {
            created = Some((hwnd, candidate));
            break;
        }
    }
    let (hwnd, owner_used) = created?;

    unsafe {
        let _ = SetWindowPos(
            hwnd,
            Some(HWND_TOPMOST),
            cursor.x,
            cursor.y,
            1,
            1,
            SWP_NOACTIVATE | SWP_NOSIZE | SWP_NOZORDER,
        );
    }
    let dpi = unsafe { GetDpiForWindow(hwnd) };
    let scale = if dpi == 0 { 1.0 } else { dpi as f32 / 96.0 };

    let Ok(mut active) = ActiveMenu::new(hwnd, d2d, dwrite, pal, scale, config) else {
        unsafe {
            let _ = DestroyWindow(hwnd);
        }
        return None;
    };

    let w_px = (active.width_dip * scale).round().max(1.0) as i32;
    let h_px = (active.height_dip * scale).round().max(1.0) as i32;
    let work = unsafe { monitor_work_area(cursor) };
    let (x, y) = place_centered(cursor, work, w_px, h_px, scale);

    unsafe {
        let corner = DWMWCP_ROUND;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            (&raw const corner).cast(),
            4,
        );
        let dark_mode = i32::from(pal.dark);
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            (&raw const dark_mode).cast(),
            4,
        );
        let border = pal.border;
        active.has_dwm_border =
            DwmSetWindowAttribute(hwnd, DWMWA_BORDER_COLOR, (&raw const border).cast(), 4).is_ok();
    }

    let mut blur_queue = None;
    if let Some((dark, blur)) = pal.acrylic {
        blur_queue = BlurQueue::acquire().ok().flatten();
        active.backdrop = create_backdrop(owner_used, dark, blur)
            .inspect_err(|e| crate::debug_log!("taskbar menu acrylic: {e}"))
            .ok();
    }

    let prev_fg = unsafe { GetForegroundWindow() };
    active.waiting_rbutton_release = unsafe { GetAsyncKeyState(VK_RBUTTON.0 as i32) } < 0;
    active.prev_mouse_down = any_mouse_button_down();

    struct ActiveCleanupGuard {
        hwnd: HWND,
        backdrop_hwnd: Option<HWND>,
        blur_queue: Option<std::rc::Rc<BlurQueue>>,
    }

    impl Drop for ActiveCleanupGuard {
        fn drop(&mut self) {
            unsafe {
                let _ = KillTimer(Some(self.hwnd), TIMER_ANIM);
                if let Some(bd) = self.backdrop_hwnd {
                    let _ = ShowWindow(bd, SW_HIDE);
                }
                let _ = ShowWindow(self.hwnd, SW_HIDE);
            }
            ACTIVE.with(|slot| {
                if let Ok(mut b) = slot.try_borrow_mut() {
                    *b = None;
                }
            });
            unsafe {
                let _ = DestroyWindow(self.hwnd);
            }
            drop(self.blur_queue.take());
        }
    }

    let backdrop_hwnd = active.backdrop.as_ref().map(Backdrop::hwnd);
    ACTIVE.with(|slot| *slot.borrow_mut() = Some(active));
    let _cleanup = ActiveCleanupGuard {
        hwnd,
        backdrop_hwnd,
        blur_queue,
    };

    unsafe {
        let _ = SetWindowPos(
            hwnd,
            Some(HWND_TOPMOST),
            x,
            y,
            w_px,
            h_px,
            SWP_NOACTIVATE | SWP_SHOWWINDOW,
        );
        if let Some(bd) = backdrop_hwnd {
            let _ = SetWindowPos(
                bd,
                Some(hwnd),
                x,
                y,
                w_px,
                h_px,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            );
        }
    }
    repaint_now(hwnd);

    let activated = unsafe { SetForegroundWindow(hwnd).as_bool() };
    unsafe {
        let _ = SetActiveWindow(hwnd);
        if let Some(bd) = backdrop_hwnd {
            let _ = SetWindowPos(
                bd,
                Some(hwnd),
                0,
                0,
                0,
                0,
                SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE,
            );
        }
        SetTimer(Some(hwnd), TIMER_ANIM, FRAME_MS, None);
    }
    let _ = with_active(hwnd, |m| {
        m.activated = activated;
        m.armed = true;
    });

    let mut msg = MSG::default();
    loop {
        if with_active(hwnd, |m| m.done).unwrap_or(true) {
            break;
        }
        let ret = unsafe { GetMessageW(&mut msg, None, 0, 0) };
        if ret.0 <= 0 {
            if ret.0 == 0 {
                unsafe { PostQuitMessage(msg.wParam.0 as i32) };
            }
            break;
        }
        unsafe {
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }

    let (chosen, closed_by_us) = ACTIVE.with(|slot| {
        let taken = slot.borrow_mut().take();
        taken.map_or((None, false), |m| (m.chosen, m.closed_by_us))
    });
    drop(_cleanup);

    if closed_by_us
        && !matches!(chosen, Some(MENU_SETTINGS) | Some(MENU_ABOUT))
        && !prev_fg.is_invalid()
        && prev_fg != hwnd
        && unsafe { IsWindow(Some(prev_fg)).as_bool() }
    {
        let _ = unsafe { SetForegroundWindow(prev_fg) };
    }

    chosen
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Foundation::COLORREF;
    use windows::Win32::Graphics::Gdi::{
        BITMAP, GdiFlush, GetCurrentObject, GetObjectW, OBJ_BITMAP,
    };

    #[test]
    fn place_centered_centers_on_cursor_above_taskbar() {
        let work = RECT {
            left: 0,
            top: 0,
            right: 1920,
            bottom: 1032,
        };
        let (w, h) = (260, 230);

        // Bottom taskbar: centered on cursor.x and cleared of the taskbar.
        let (x, y) = place_centered(POINT { x: 1700, y: 1056 }, work, w, h, 1.0);
        assert_eq!(x, 1700 - w / 2);
        assert!(y + h <= work.bottom - 6);

        // Right edge clamps cleanly with a 6px margin.
        let (x, _) = place_centered(POINT { x: 1900, y: 1056 }, work, w, h, 1.0);
        assert_eq!(x, 1920 - 6 - w);

        // Left edge clamps cleanly with a 6px margin.
        let (x, _) = place_centered(POINT { x: 20, y: 1056 }, work, w, h, 1.0);
        assert_eq!(x, 6);

        // Top taskbar: flips below the work-area top edge.
        let top_work = RECT {
            left: 0,
            top: 48,
            right: 1920,
            bottom: 1080,
        };
        let (x, y) = place_centered(POINT { x: 900, y: 20 }, top_work, w, h, 1.0);
        assert_eq!(x, 900 - w / 2);
        assert_eq!(y, 48 + 6);
    }

    #[test]
    fn layout_hit_test_and_keyboard_stepping_skip_separators() {
        let rows = build_rows(true, false);
        let (rects, total_h) = layout_rows(&rows, PAD);
        assert_eq!(rects.len(), 7);
        assert!(total_h > ROW_H * 5.0 + SEP_H * 2.0);
        assert_eq!(rects[2].id, None);
        assert_eq!(rects[4].id, None);

        let w = 260.0;
        // Outside horizontal padding -> None.
        assert_eq!(hit_test(&rects, PAD, w, 2.0, rects[0].top + 5.0), None);
        // Inside separator -> None.
        assert_eq!(hit_test(&rects, PAD, w, 40.0, rects[2].top + 2.0), None);
        // Inside Roman row -> Some(0), Direct row -> Some(1), Private -> Some(3).
        assert_eq!(hit_test(&rects, PAD, w, 40.0, rects[0].top + 5.0), Some(0));
        assert_eq!(hit_test(&rects, PAD, w, 40.0, rects[1].top + 5.0), Some(1));
        assert_eq!(hit_test(&rects, PAD, w, 40.0, rects[3].top + 5.0), Some(3));

        // Keyboard navigation wraps and skips separators at indices 2 and 4.
        assert_eq!(step_actionable(&rects, None, 1), Some(0));
        assert_eq!(step_actionable(&rects, None, -1), Some(6));
        assert_eq!(step_actionable(&rects, Some(1), 1), Some(3));
        assert_eq!(step_actionable(&rects, Some(3), -1), Some(1));
        assert_eq!(step_actionable(&rects, Some(3), 1), Some(5));
        assert_eq!(step_actionable(&rects, Some(6), 1), Some(0));
        assert_eq!(step_actionable(&rects, Some(0), -1), Some(6));
    }

    #[test]
    fn renders_menu_bitmap_with_private_toggle_and_modes() {
        let d2d: ID2D1Factory =
            unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None) }.unwrap();
        let dwrite: IDWriteFactory =
            unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }.unwrap();
        let regular_format =
            create_text_format(&dwrite, "", FONT_SIZE, DWRITE_FONT_WEIGHT_NORMAL).unwrap();
        let small_format = create_text_format(
            &dwrite,
            "Segoe UI Variable Text",
            BADGE_FONT_SIZE,
            DWRITE_FONT_WEIGHT_NORMAL,
        )
        .unwrap();
        let badge_format =
            create_text_format(&dwrite, "", BADGE_FONT_SIZE, DWRITE_FONT_WEIGHT_SEMI_BOLD).unwrap();
        let stroke_round = unsafe {
            let props = D2D1_STROKE_STYLE_PROPERTIES {
                startCap: D2D1_CAP_STYLE_ROUND,
                endCap: D2D1_CAP_STYLE_ROUND,
                lineJoin: D2D1_LINE_JOIN_ROUND,
                ..Default::default()
            };
            d2d.CreateStrokeStyle(&props, None).unwrap()
        };

        for (open, private) in [(true, false), (false, true)] {
            let rows = build_rows(open, private);
            let (rects, height) = layout_rows(&rows, PAD);
            let width = 260.0f32;
            let labels: Vec<_> = rows
                .iter()
                .map(|row| {
                    let text = row.label()?;
                    let layout = unsafe {
                        dwrite
                            .CreateTextLayout(&wide(text), &regular_format, 180.0, ROW_H)
                            .ok()?
                    };
                    Some((layout, 20.0))
                })
                .collect();
            let hints: Vec<_> = rows
                .iter()
                .map(|row| match row {
                    RowKind::Action { hint: Some(h), .. } => Some((
                        unsafe {
                            dwrite
                                .CreateTextLayout(&wide(h), &small_format, 64.0, ROW_H)
                                .ok()?
                        },
                        DWRITE_TEXT_METRICS::default(),
                    )),
                    _ => None,
                })
                .collect();
            let badges: Vec<_> = rows
                .iter()
                .map(|row| match row {
                    RowKind::Radio { badge, .. } => Some((
                        unsafe {
                            dwrite
                                .CreateTextLayout(&wide(badge), &badge_format, 22.0, 19.0)
                                .ok()?
                        },
                        DWRITE_TEXT_METRICS::default(),
                    )),
                    _ => None,
                })
                .collect();

            let size = D2D_SIZE_U {
                width: width as u32,
                height: height as u32,
            };
            let bitmap = LayeredBitmap::new(size).unwrap();
            let props = D2D1_RENDER_TARGET_PROPERTIES {
                r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
                pixelFormat: D2D1_PIXEL_FORMAT {
                    format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM,
                    alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
                },
                ..Default::default()
            };
            let target = unsafe { d2d.CreateDCRenderTarget(&props).unwrap() };
            let rc = RECT {
                left: 0,
                top: 0,
                right: size.width as i32,
                bottom: size.height as i32,
            };
            unsafe { target.BindDC(bitmap.dc(), &rc).unwrap() };
            let rt: ID2D1RenderTarget = target.cast().unwrap();
            let pal = Palette {
                bg: rgb(0x2c, 0x2c, 0x2c, 1.0),
                bg_alpha: 0.85,
                acrylic: None,
                text: rgb(0xff, 0xff, 0xff, 1.0),
                sub: rgb(0xc5, 0xc5, 0xc5, 1.0),
                hover: rgb(0xff, 0xff, 0xff, 0.08),
                accent: rgb(0x60, 0xcd, 0xff, 1.0),
                border: COLORREF(0x404040),
                separator: rgb(0x40, 0x40, 0x40, 0.5),
                dark: true,
            };
            let frame = MenuFrame {
                pal,
                stroke_round: &stroke_round,
                rows: &rows,
                rects: &rects,
                labels: &labels,
                hints: &hints,
                badges: &badges,
                width,
                height,
                pad: PAD,
                scale: 1.0,
                per_pixel_alpha: true,
                has_dwm_border: false,
                highlight_y: Some(rects[0].top),
                rainbow_border: None,
                elapsed: 0.0,
            };
            render_menu_surface(&rt, &frame).unwrap();

            // Read the DIB section's bits directly: GetDIBits must not be
            // given a bitmap that is selected into a DC, as this one is.
            drop(target);
            let pixels: Vec<u32> = unsafe {
                let _ = GdiFlush();
                let hbmp = GetCurrentObject(bitmap.dc(), OBJ_BITMAP);
                let mut info = BITMAP::default();
                let read = GetObjectW(
                    hbmp,
                    std::mem::size_of::<BITMAP>() as i32,
                    Some((&mut info as *mut BITMAP).cast()),
                );
                assert_ne!(read, 0);
                assert!(!info.bmBits.is_null(), "the menu bitmap is a DIB section");
                assert_eq!(info.bmBitsPixel, 32);
                let stride = info.bmWidthBytes as usize / 4;
                let rows = std::slice::from_raw_parts(
                    info.bmBits as *const u32,
                    stride * info.bmHeight.unsigned_abs() as usize,
                );
                rows.chunks(stride)
                    .take(size.height as usize)
                    .flat_map(|row| &row[..size.width as usize])
                    .copied()
                    .collect()
            };
            assert!(
                pixels.iter().any(|&p| p != 0),
                "rendered surface has pixels"
            );
            if private {
                let has_red = pixels.iter().any(|&p| {
                    let r = (p >> 16) & 0xFF;
                    let g = (p >> 8) & 0xFF;
                    let b = p & 0xFF;
                    r > 170 && r > g + 70 && r > b + 70
                });
                assert!(has_red, "private mode draws muted red status dot");
            }
        }
    }

    #[test]
    fn taskbar_menu_class_omits_legacy_drop_shadow() {
        use windows::Win32::System::LibraryLoader::GetModuleHandleW;
        use windows::Win32::UI::WindowsAndMessaging::{CS_DROPSHADOW, GetClassInfoExW};

        register_class();
        let instance = crate::dll_instance();
        let instance = if instance.is_invalid() {
            unsafe { GetModuleHandleW(None).unwrap().into() }
        } else {
            instance
        };
        let mut wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            ..Default::default()
        };
        unsafe {
            GetClassInfoExW(Some(instance), CLASS_NAME, &mut wc).unwrap();
        }
        assert_eq!(wc.style.0 & CS_DROPSHADOW.0, 0);
    }
}
