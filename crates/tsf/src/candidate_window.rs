//! Fluent-style candidate window drawn with Direct2D / DirectWrite.
//!
//! The window never takes activation; it is a top-most tool popup with
//! DWM rounded corners, follows the configured theme (by default the system light/dark
//! theme and accent color), fades in and animates the selection highlight.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};
use std::time::Instant;

use sweet_engine::theme::{AcrylicBlur, Rgb};
use sweet_engine::{CandidateFontWeight, CandidateList, ListKind};
use windows::Win32::Foundation::{
    COLORREF, E_FAIL, ERROR_SUCCESS, GetLastError, HWND, LPARAM, LRESULT, POINT, RECT, SIZE,
    SetLastError, WPARAM,
};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D_SIZE_U, D2D1_ALPHA_MODE_IGNORE, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F,
    D2D1_GRADIENT_STOP, D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_ANTIALIAS_MODE_PER_PRIMITIVE, D2D1_DRAW_TEXT_OPTIONS_CLIP,
    D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT, D2D1_EXTEND_MODE_WRAP,
    D2D1_FACTORY_TYPE_SINGLE_THREADED, D2D1_GAMMA_2_2, D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES,
    D2D1_RENDER_TARGET_PROPERTIES, D2D1_RENDER_TARGET_TYPE_SOFTWARE, D2D1_ROUNDED_RECT,
    D2D1CreateFactory, ID2D1DCRenderTarget, ID2D1Factory, ID2D1LinearGradientBrush,
    ID2D1RenderTarget, ID2D1SolidColorBrush, ID2D1StrokeStyle,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL,
    DWRITE_FONT_WEIGHT, DWRITE_FONT_WEIGHT_BOLD, DWRITE_FONT_WEIGHT_LIGHT,
    DWRITE_FONT_WEIGHT_MEDIUM, DWRITE_FONT_WEIGHT_NORMAL, DWRITE_FONT_WEIGHT_SEMI_BOLD,
    DWRITE_TEXT_METRICS, DWRITE_TRIMMING, DWRITE_TRIMMING_GRANULARITY_CHARACTER,
    DWRITE_WORD_WRAPPING_NO_WRAP, DWriteCreateFactory, IDWriteFactory, IDWriteFontCollection,
    IDWriteTextFormat, IDWriteTextLayout,
};
use windows::Win32::Graphics::Dwm::{
    DWMWA_BORDER_COLOR, DWMWA_COLOR_NONE, DWMWA_USE_IMMERSIVE_DARK_MODE,
    DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND, DwmExtendFrameIntoClientArea,
    DwmSetWindowAttribute,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{
    AC_SRC_ALPHA, AC_SRC_OVER, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, BLENDFUNCTION, BeginPaint,
    CreateCompatibleDC, CreateDIBSection, DIB_RGB_COLORS, DeleteDC, DeleteObject, EndPaint,
    GetMonitorInfoW, HBITMAP, HDC, HGDIOBJ, MONITOR_DEFAULTTONEAREST, MONITORINFO,
    MonitorFromPoint, PAINTSTRUCT, SelectObject,
};
use windows::Win32::System::Registry::{
    HKEY_CURRENT_USER, RRF_RT_REG_BINARY, RRF_RT_REG_DWORD, RegGetValueW,
};
use windows::Win32::UI::Controls::MARGINS;
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::WindowsAndMessaging::{
    CS_HREDRAW, CS_VREDRAW, CreateWindowExW, DefWindowProcW, DestroyWindow, GA_ROOT,
    GWLP_HWNDPARENT, GWLP_USERDATA, GetAncestor, GetWindowLongPtrW, HTTRANSPARENT, HWND_TOPMOST,
    IDC_ARROW, KillTimer, LoadCursorW, MA_NOACTIVATE, PostMessageW, RegisterClassExW, SW_HIDE,
    SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW, SetTimer, SetWindowLongPtrW,
    SetWindowPos, ShowWindow, ULW_ALPHA, ULW_OPAQUE, UpdateLayeredWindow, WM_APP, WM_LBUTTONUP,
    WM_MOUSEACTIVATE, WM_NCDESTROY, WM_NCHITTEST, WM_PAINT, WM_TIMER, WNDCLASSEXW, WS_EX_LAYERED,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};
use windows_core::{Error, HSTRING, Interface, PCWSTR, Result, w};

use crate::acrylic::{BlurComposition, BlurQueue};

const CLASS_NAME: PCWSTR = w!("SweetImeCandidateWindow");
const BACKDROP_CLASS: PCWSTR = w!("SweetImeCandidateBackdrop");
const TIMER_ID: usize = 1;
/// Delayed hide, so that a list that disappears for a keystroke or two
/// while typing doesn't blink.
const HIDE_TIMER_ID: usize = 2;
const HIDE_DELAY_MS: u32 = 160;
/// Another look for the composition's position (see [`relayout_after`]).
const RELAYOUT_TIMER_ID: usize = 3;
const RAINBOW_TIMER_ID: usize = 4;
const RAINBOW_FRAME_MS: u32 = 33;
/// Showing again this soon after hiding skips the fade-in.
const REFADE_AFTER_MS: u128 = 600;

// Layout in DIPs.
const PAD: f32 = 4.0;
const GAMING_PAD: f32 = 6.0;
const ROW_H: f32 = 32.0;
/// The `candidate_row_gap` setting that keeps rows exactly `ROW_H` apart.
/// The selection pill already leaves 2 DIPs above and below, so this
/// default keeps the long-standing look.
const DEFAULT_ROW_GAP: f32 = 2.0;

/// How the settings ask the candidate list to look.
#[derive(Clone, Copy, Debug, Default)]
pub struct ListLook<'a> {
    /// The rainbow border (`gaming_mode`), drawn only with a list.
    pub gaming_mode: bool,
    /// Fade the window in and out (`window_fade`).
    pub window_fade: bool,
    /// The candidate font; empty for the default.
    pub font_family: &'a str,
    pub rows: RowStyle,
}

/// How the candidate rows are spaced and divided.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RowStyle {
    /// The `candidate_row_gap` setting in DIPs.
    pub gap: f32,
    /// The `candidate_separator` setting: a line between rows.
    pub separator: bool,
    /// The `candidate_accent_bar` setting: a bar on the selected row.
    pub accent_bar: bool,
    /// The `candidate_accent_bar_width` setting in DIPs.
    pub accent_bar_width: f32,
    /// The `candidate_font_weight` setting.
    pub font_weight: CandidateFontWeight,
}

impl Default for RowStyle {
    fn default() -> Self {
        Self {
            gap: DEFAULT_ROW_GAP,
            separator: false,
            accent_bar: true,
            accent_bar_width: 3.0,
            font_weight: CandidateFontWeight::Current,
        }
    }
}

fn dwrite_weight(weight: CandidateFontWeight) -> DWRITE_FONT_WEIGHT {
    match weight {
        CandidateFontWeight::Current | CandidateFontWeight::Normal => DWRITE_FONT_WEIGHT_NORMAL,
        CandidateFontWeight::Light => DWRITE_FONT_WEIGHT_LIGHT,
        CandidateFontWeight::Medium => DWRITE_FONT_WEIGHT_MEDIUM,
        CandidateFontWeight::Semibold => DWRITE_FONT_WEIGHT_SEMI_BOLD,
        CandidateFontWeight::Bold => DWRITE_FONT_WEIGHT_BOLD,
    }
}
const INDEX_W: f32 = 28.0;
/// How far a line between rows stays from the sides of the list.
const SEPARATOR_INSET: f32 = 8.0;
const TEXT_PAD_R: f32 = 16.0;
const FOOTER_H: f32 = 24.0;
const INPUT_H: f32 = 22.0;
const INPUT_PAD: f32 = 12.0;
const INPUT_MAX_W: f32 = 360.0;
const FONT_SIZE: f32 = 16.0;
const MIN_W: f32 = 140.0;
const FADE_MS: f32 = 90.0;
const FADE_OUT_MS: f32 = 90.0;
const SLIDE_MS: f32 = 70.0;
const RESIZE_MS: f32 = 110.0;

pub(crate) fn create_text_format(
    dwrite: &IDWriteFactory,
    family: &str,
    size: f32,
    weight: DWRITE_FONT_WEIGHT,
) -> Result<IDWriteTextFormat> {
    let locale = w!("ja-jp");
    let create = |name: PCWSTR, collection: Option<&IDWriteFontCollection>| unsafe {
        dwrite.CreateTextFormat(
            name,
            collection,
            weight,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL,
            size,
            locale,
        )
    };
    if !family.is_empty() {
        let name = HSTRING::from(family);
        let mut collection = None;
        unsafe {
            if dwrite
                .GetSystemFontCollection(&mut collection, false)
                .is_ok()
                && let Some(collection) = collection.as_ref()
            {
                let mut index = 0;
                let mut exists = false.into();
                if collection
                    .FindFamilyName(&name, &mut index, &mut exists)
                    .is_ok()
                    && exists.as_bool()
                    && let Ok(format) = create(PCWSTR(name.as_ptr()), Some(collection))
                {
                    return Ok(format);
                }
            }
        }
    }
    create(w!("Yu Gothic UI"), None)
}

fn candidate_format(
    dwrite: &IDWriteFactory,
    family: &str,
    weight: CandidateFontWeight,
) -> Result<IDWriteTextFormat> {
    create_text_format(dwrite, family, FONT_SIZE, dwrite_weight(weight))
}

/// The 12 DIP format for the index column and footer. `Current` keeps the
/// long-standing semi-bold look; an explicit weight applies to this text too.
fn small_format(dwrite: &IDWriteFactory, weight: CandidateFontWeight) -> Result<IDWriteTextFormat> {
    let weight = match weight {
        CandidateFontWeight::Current => DWRITE_FONT_WEIGHT_SEMI_BOLD,
        other => dwrite_weight(other),
    };
    unsafe {
        dwrite.CreateTextFormat(
            &HSTRING::from("Segoe UI Variable Text"),
            None,
            weight,
            DWRITE_FONT_STYLE_NORMAL,
            DWRITE_FONT_STRETCH_NORMAL,
            12.0,
            &HSTRING::from("ja-jp"),
        )
    }
}

fn index_layouts(
    dwrite: &IDWriteFactory,
    small: &IDWriteTextFormat,
) -> [Option<(IDWriteTextLayout, f32)>; 9] {
    std::array::from_fn(|i| {
        let layout =
            unsafe { dwrite.CreateTextLayout(&wide(&(i + 1).to_string()), small, INDEX_W, ROW_H) }
                .ok()?;
        let mut metrics = DWRITE_TEXT_METRICS::default();
        let _ = unsafe { layout.GetMetrics(&mut metrics) };
        Some((layout, metrics.height))
    })
}

#[derive(Clone, Copy)]
pub(crate) struct Palette {
    pub(crate) bg: D2D1_COLOR_F,
    pub(crate) bg_alpha: f32,
    pub(crate) acrylic: Option<(bool, AcrylicBlur)>,
    pub(crate) text: D2D1_COLOR_F,
    pub(crate) sub: D2D1_COLOR_F,
    pub(crate) hover: D2D1_COLOR_F,
    pub(crate) accent: D2D1_COLOR_F,
    pub(crate) border: COLORREF,
    /// Lines between candidate rows: the border color at half strength.
    pub(crate) separator: D2D1_COLOR_F,
    pub(crate) dark: bool,
}

/// `v as f32 / 255.0` for every channel value, computed at compile time.
///
/// Dividing at run time let the compiler pack the three channels into one
/// SIMD division whose unused lanes compute 0 / 0. Most hosts mask that
/// invalid-operation exception, but a host that unmasks it (AFXW) crashed
/// in its UI thread (#298). A lookup does no floating-point arithmetic and
/// keeps the colors bit for bit.
const CHANNEL: [f32; 256] = {
    let mut table = [0.0; 256];
    let mut i = 0;
    while i < table.len() {
        table[i] = i as f32 / 255.0;
        i += 1;
    }
    table
};

pub(crate) fn rgb(r: u8, g: u8, b: u8, a: f32) -> D2D1_COLOR_F {
    D2D1_COLOR_F {
        r: CHANNEL[r as usize],
        g: CHANNEL[g as usize],
        b: CHANNEL[b as usize],
        a,
    }
}

pub(crate) fn read_dword(path: PCWSTR, name: PCWSTR) -> Option<u32> {
    let mut v = 0u32;
    let mut size = 4u32;
    let r = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            path,
            name,
            RRF_RT_REG_DWORD,
            None,
            Some(&mut v as *mut u32 as *mut _),
            Some(&mut size),
        )
    };
    r.is_ok().then_some(v)
}

/// The Windows app theme (`AppsUseLightTheme`); light when unset.
pub(crate) fn system_light() -> bool {
    read_dword(
        w!("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize"),
        w!("AppsUseLightTheme"),
    )
    .unwrap_or(1)
        != 0
}

fn windows_accent(dark: bool) -> Option<D2D1_COLOR_F> {
    // AccentPalette stores 8 RGBA entries (Light3, Light2, Light1, Base, Dark1, ...).
    // Windows 11 uses Light2 (index 1) on dark surfaces and Dark1 (index 4) on light surfaces.
    let mut palette = [0u8; 32];
    let mut size = palette.len() as u32;
    let status = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            w!("Software\\Microsoft\\Windows\\CurrentVersion\\Explorer\\Accent"),
            w!("AccentPalette"),
            RRF_RT_REG_BINARY,
            None,
            Some(palette.as_mut_ptr().cast()),
            Some(&mut size),
        )
    };
    if status.is_ok() && size >= 20 {
        let offset = if dark { 4 } else { 16 };
        return Some(rgb(
            palette[offset],
            palette[offset + 1],
            palette[offset + 2],
            1.0,
        ));
    }

    // Fallback to DWM AccentColor (stored as 0xAABBGGRR).
    let v = read_dword(w!("Software\\Microsoft\\Windows\\DWM"), w!("AccentColor"))?;
    let (r, g, b) = (
        (v & 0xff) as u8,
        ((v >> 8) & 0xff) as u8,
        ((v >> 16) & 0xff) as u8,
    );
    Some(if dark {
        let l = |c: u8| c + ((255 - c) as f32 * 0.45) as u8;
        rgb(l(r), l(g), l(b), 1.0)
    } else {
        rgb(r, g, b, 1.0)
    })
}

pub(crate) fn palette() -> Palette {
    let theme = crate::theme();
    let custom = (theme == sweet_engine::Theme::Custom).then(sweet_engine::paths::load_user_theme);
    let c = custom.map_or_else(|| theme.colors(system_light()), |theme| theme.colors());
    let col = |v: Rgb, a: f32| rgb(v.0, v.1, v.2, a);
    let accent = match c.accent {
        Some(v) => col(v, 1.0),
        None => windows_accent(c.dark).unwrap_or_else(|| {
            if c.dark {
                rgb(0x60, 0xcd, 0xff, 1.0)
            } else {
                rgb(0x00, 0x5f, 0xb8, 1.0)
            }
        }),
    };
    let b = c.border;
    Palette {
        bg: col(c.bg, 1.0),
        bg_alpha: c.bg_alpha.clamp(sweet_engine::theme::MIN_BG_ALPHA, 1.0),
        acrylic: custom
            .filter(|theme| theme.acrylic && c.bg_alpha < 1.0)
            .map(|theme| (c.dark, theme.acrylic_blur)),
        text: col(c.text, 1.0),
        sub: col(c.sub, 1.0),
        hover: col(c.hover, c.hover_alpha),
        accent,
        // COLORREF is 0x00BBGGRR.
        border: COLORREF(u32::from(b.0) | u32::from(b.1) << 8 | u32::from(b.2) << 16),
        separator: col(b, 0.5),
        dark: c.dark,
    }
}

/// The candidate window's brushes, kept with the colors they were set to.
/// Clones share the same brushes.
#[derive(Clone)]
struct CachedBrushes {
    text: ID2D1SolidColorBrush,
    sub: ID2D1SolidColorBrush,
    hover: ID2D1SolidColorBrush,
    accent: ID2D1SolidColorBrush,
    separator: ID2D1SolidColorBrush,
    text_color: D2D1_COLOR_F,
    sub_color: D2D1_COLOR_F,
    hover_color: D2D1_COLOR_F,
    accent_color: D2D1_COLOR_F,
    separator_color: D2D1_COLOR_F,
}

impl CachedBrushes {
    fn new(rt: &ID2D1RenderTarget, pal: &Palette) -> Result<Self> {
        unsafe {
            Ok(Self {
                text: rt.CreateSolidColorBrush(&pal.text, None)?,
                sub: rt.CreateSolidColorBrush(&pal.sub, None)?,
                hover: rt.CreateSolidColorBrush(&pal.hover, None)?,
                accent: rt.CreateSolidColorBrush(&pal.accent, None)?,
                separator: rt.CreateSolidColorBrush(&pal.separator, None)?,
                text_color: pal.text,
                sub_color: pal.sub,
                hover_color: pal.hover,
                accent_color: pal.accent,
                separator_color: pal.separator,
            })
        }
    }

    /// Sets the colors that changed since the last frame.
    fn sync(&mut self, pal: &Palette) {
        unsafe {
            if !color_eq(self.text_color, pal.text) {
                self.text.SetColor(&pal.text);
                self.text_color = pal.text;
            }
            if !color_eq(self.sub_color, pal.sub) {
                self.sub.SetColor(&pal.sub);
                self.sub_color = pal.sub;
            }
            if !color_eq(self.hover_color, pal.hover) {
                self.hover.SetColor(&pal.hover);
                self.hover_color = pal.hover;
            }
            if !color_eq(self.accent_color, pal.accent) {
                self.accent.SetColor(&pal.accent);
                self.accent_color = pal.accent;
            }
            if !color_eq(self.separator_color, pal.separator) {
                self.separator.SetColor(&pal.separator);
                self.separator_color = pal.separator;
            }
        }
    }
}

fn color_eq(a: D2D1_COLOR_F, b: D2D1_COLOR_F) -> bool {
    a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a
}

struct State {
    backdrop: Option<Backdrop>,
    d2d: ID2D1Factory,
    dwrite: IDWriteFactory,
    target: Option<(ID2D1DCRenderTarget, LayeredBitmap)>,
    brushes: Option<CachedBrushes>,
    per_pixel_alpha: bool,
    last_border: Option<u32>,
    format: IDWriteTextFormat,
    font_family: String,
    font_weight: CandidateFontWeight,
    small: IDWriteTextFormat,
    index_layouts: [Option<(IDWriteTextLayout, f32)>; 9],
    footer_cache: Option<FooterCacheEntry>,
    pal: Palette,
    gaming_mode: bool,
    fade_enabled: bool,
    rows_style: RowStyle,
    rainbow_border: Option<RainbowBorder>,
    items: Vec<String>,
    rows: Vec<Option<(IDWriteTextLayout, f32)>>,
    row_text_limit: f32,
    input: Option<(IDWriteTextLayout, DWRITE_TEXT_METRICS)>,
    selected: usize,
    page_start: usize,
    page_len: usize,
    total: usize,
    /// Showing predictions while typing (no selection; Tab enters the list).
    suggest: bool,
    scale: f32,
    width: f32,
    /// Animated highlight row (fractional) and animation start.
    anim_from: f32,
    anim_start: Instant,
    /// Animated window size (logical DIPs) and animation start.
    size_from: (f32, f32),
    size_to: (f32, f32),
    size_anim_start: Instant,
    placement: Option<Placement>,
    /// Last window rect applied via SetWindowPos (x, y, w, h in physical px).
    last_rect: Option<(i32, i32, i32, i32)>,
    /// Where `show` last placed the list and the backdrop successfully, so a
    /// failed placement is tried again at the same caret.
    placed_rect: Option<(i32, i32, i32, i32)>,
    backdrop_rect: Option<(i32, i32, i32, i32)>,
    shown_at: Instant,
    hidden_at: Option<Instant>,
    fading_out: Option<(Instant, f32)>,
    visible: bool,
    /// Called with the absolute candidate index when a row is clicked.
    on_click: Option<std::rc::Rc<dyn Fn(usize)>>,
    on_background_result: Option<std::rc::Rc<dyn Fn(BackgroundResult)>>,
    /// Called when a [`relayout_after`] timer fires.
    on_relayout: Option<std::rc::Rc<dyn Fn()>>,
    /// Where the list was last shown (screen rectangle of the text).
    last_anchor: Option<RECT>,
}

/// Calls the window's relayout handler after `ms` (from the window's
/// thread), to look for the composition's position again.
pub fn relayout_after(hwnd: isize, ms: u32) {
    let live = LIVE_STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .hwnds
        .contains(&hwnd);
    if live {
        unsafe {
            SetTimer(Some(HWND(hwnd as *mut _)), RELAYOUT_TIMER_ID, ms, None);
        }
    }
}

pub(crate) fn hide_hwnd(hwnd: isize) {
    if hwnd != 0 {
        hide_now(HWND(hwnd as *mut _));
    }
}

/// Results from the live-conversion worker, keyed by window handle.
pub enum BackgroundResult {
    Live(String, String, sweet_engine::Conversion),
    Simeji(sweet_engine::simeji::Response),
}

struct LiveState {
    hwnds: Vec<isize>,
    mailbox: Vec<(isize, BackgroundResult)>,
}

static LIVE_STATE: std::sync::Mutex<LiveState> = std::sync::Mutex::new(LiveState {
    hwnds: Vec::new(),
    mailbox: Vec::new(),
});

/// Delivers a live conversion result to the window `hwnd` (any thread).
pub fn post_live(
    hwnd: isize,
    reading: String,
    left_context: String,
    refinement: sweet_engine::Conversion,
) {
    post_result(
        hwnd,
        BackgroundResult::Live(reading, left_context, refinement),
    );
}

pub fn post_result(hwnd: isize, result: BackgroundResult) {
    let mut live = LIVE_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if !live.hwnds.contains(&hwnd) {
        return;
    }
    let same_kind =
        |item: &BackgroundResult| std::mem::discriminant(item) == std::mem::discriminant(&result);
    if live.mailbox.iter().any(|(h, item)| {
        *h == hwnd && matches!((item, &result), (BackgroundResult::Simeji(old), BackgroundResult::Simeji(new)) if old.id > new.id)
    }) {
        return;
    }
    live.mailbox
        .retain(|(h, item)| *h != hwnd || !same_kind(item));
    unsafe {
        if PostMessageW(
            Some(HWND(hwnd as *mut _)),
            WM_APP_LIVE,
            WPARAM(0),
            LPARAM(0),
        )
        .is_ok()
        {
            live.mailbox.push((hwnd, result));
        }
    }
}

/// Distance from one row's top to the next for a `candidate_row_gap` setting.
fn row_pitch(row_gap: f32) -> f32 {
    ROW_H + row_gap - DEFAULT_ROW_GAP
}

/// Height of `len` rows: the gap is only added between rows.
fn rows_height(len: usize, row_gap: f32) -> f32 {
    if len == 0 {
        0.0
    } else {
        ROW_H + row_pitch(row_gap) * (len - 1) as f32
    }
}

struct CandidateRows {
    top: f32,
    bottom: f32,
    pitch: f32,
}

impl CandidateRows {
    fn new(top: f32, padding: f32, client_height: f32, row_gap: f32) -> Self {
        Self {
            top,
            bottom: (client_height - padding - FOOTER_H).max(top),
            pitch: row_pitch(row_gap),
        }
    }

    fn row_top(&self, row: f32) -> f32 {
        self.top + row * self.pitch
    }

    fn hit_test(&self, y: f32, len: usize) -> Option<usize> {
        if y < self.top || y >= self.bottom {
            return None;
        }
        let row = ((y - self.top) / self.pitch) as usize;
        (row < len).then_some(row)
    }
}

impl State {
    fn padding(&self) -> f32 {
        PAD + if self.gaming_mode { GAMING_PAD } else { 0.0 }
    }

    fn window_width(&self) -> f32 {
        let input_width = self.input.as_ref().map_or(0.0, |(_, m)| {
            (m.widthIncludingTrailingWhitespace.min(INPUT_MAX_W) + 2.0 * (PAD + INPUT_PAD)).ceil()
        });
        self.width.max(input_width) + 2.0 * (self.padding() - PAD)
    }

    fn rows_top(&self) -> f32 {
        self.padding() + if self.input.is_some() { INPUT_H } else { 0.0 }
    }

    fn candidate_rows(&self, client_height: f32) -> CandidateRows {
        CandidateRows::new(
            self.rows_top(),
            self.padding(),
            client_height,
            self.rows_style.gap,
        )
    }

    fn target_height(&self) -> f32 {
        let padding = self.padding();
        self.rows_top()
            + padding
            + if self.page_len > 0 {
                rows_height(self.page_len, self.rows_style.gap) + FOOTER_H
            } else {
                0.0
            }
    }

    fn animated_size(&self) -> (f32, f32) {
        interpolate_size(
            self.size_from,
            self.size_to,
            self.size_anim_start.elapsed().as_secs_f32() * 1000.0,
        )
    }

    fn is_resizing(&self) -> bool {
        let dx = (self.size_to.0 - self.size_from.0).abs();
        let dy = (self.size_to.1 - self.size_from.1).abs();
        (dx > 0.5 || dy > 0.5) && self.size_anim_start.elapsed().as_secs_f32() * 1000.0 < RESIZE_MS
    }

    fn highlight_row(&self) -> f32 {
        let target = (self.selected - self.page_start) as f32;
        let t = (self.anim_start.elapsed().as_secs_f32() * 1000.0 / SLIDE_MS).min(1.0);
        let e = 1.0 - (1.0 - t).powi(3); // ease-out cubic
        self.anim_from + (target - self.anim_from) * e
    }

    fn fade_factor(&self) -> f32 {
        if let Some((start, from)) = self.fading_out {
            let t = (start.elapsed().as_secs_f32() * 1000.0 / FADE_OUT_MS).min(1.0);
            let e = 1.0 - (1.0 - t).powi(3);
            return (from * (1.0 - e)).clamp(0.0, 1.0);
        }
        if !self.fade_enabled {
            return 1.0;
        }
        let t = (self.shown_at.elapsed().as_secs_f32() * 1000.0 / FADE_MS).min(1.0);
        1.0 - (1.0 - t).powi(3)
    }

    fn animating(&self) -> bool {
        if self.fading_out.is_some() {
            return true;
        }
        self.is_resizing()
            || self.anim_start.elapsed().as_secs_f32() * 1000.0 < SLIDE_MS
            || (self.fade_enabled && self.shown_at.elapsed().as_secs_f32() * 1000.0 < FADE_MS)
    }

    fn pending_size(&self) -> bool {
        let target_w = (self.size_to.0 * self.scale).round().max(1.0) as i32;
        let target_h = (self.size_to.1 * self.scale).round().max(1.0) as i32;
        self.visible
            && self
                .placed_rect
                .is_none_or(|(_, _, w, h)| w != target_w || h != target_h)
    }
}

fn interpolate_size(from: (f32, f32), to: (f32, f32), elapsed_ms: f32) -> (f32, f32) {
    let t = (elapsed_ms / RESIZE_MS).clamp(0.0, 1.0);
    let e = 1.0 - (1.0 - t).powi(3); // ease-out cubic
    (from.0 + (to.0 - from.0) * e, from.1 + (to.1 - from.1) * e)
}

#[derive(Clone, Copy)]
struct Placement {
    x: i32,
    anchor_left: i32,
    edge: i32,
    above: bool,
    work_top: i32,
}

impl Placement {
    fn rect(self, w: i32, h: i32) -> (i32, i32, i32, i32) {
        let y = if self.above { self.edge - h } else { self.edge };
        (self.x, y.max(self.work_top), w, h)
    }
}

fn choose_placement(
    anchor: RECT,
    work: RECT,
    w: i32,
    h: i32,
    previous: Option<Placement>,
) -> Placement {
    let below = work.bottom - anchor.bottom - 4;
    let above = anchor.top - work.top - 4;
    let place_above = match previous {
        Some(p) if p.above && (above >= h || below < h) => true,
        Some(p) if !p.above && (below >= h || above < h) => false,
        _ => below < h && (above >= h || above > below),
    };
    // The left edge sits at the caret, as on Linux. Beside the right edge,
    // growing may need more room to the left. Keep that position while the
    // caret stays put and the popup shrinks again.
    let x = previous
        .filter(|p| p.anchor_left == anchor.left)
        .map_or(anchor.left, |p| p.x.min(anchor.left));
    Placement {
        x: x.clamp(work.left, (work.right - w).max(work.left)),
        anchor_left: anchor.left,
        edge: if place_above {
            anchor.top - 4
        } else {
            anchor.bottom + 4
        },
        above: place_above,
        work_top: work.top,
    }
}

unsafe fn monitor_work_area(anchor: RECT) -> RECT {
    let mut mi = MONITORINFO {
        cbSize: std::mem::size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    let mon = unsafe {
        MonitorFromPoint(
            POINT {
                x: anchor.left,
                y: anchor.bottom,
            },
            MONITOR_DEFAULTTONEAREST,
        )
    };
    if unsafe { GetMonitorInfoW(mon, &mut mi).as_bool() } {
        return mi.rcWork;
    }
    // An unavailable work area should not constrain a valid host anchor.
    RECT {
        left: i32::MIN / 2,
        top: i32::MIN / 2,
        right: i32::MAX / 2,
        bottom: i32::MAX / 2,
    }
}

type FooterCacheEntry = ((bool, usize, usize), IDWriteTextLayout, f32, f32);
type WindowStates = Vec<(isize, Box<State>)>;

thread_local! {
    // The window lives on the host's UI thread; state is per-thread.
    // Never dropped with the thread: when a host exits with a candidate
    // window left, the destructor runs during process shutdown, and
    // releasing Direct2D objects there raises an exception in dxgi.
    static STATES: std::mem::ManuallyDrop<RefCell<WindowStates>> =
        const { std::mem::ManuallyDrop::new(RefCell::new(Vec::new())) };
}

fn with_state<R>(hwnd: HWND, f: impl FnOnce(&mut State) -> R) -> Option<R> {
    STATES.with(|s| {
        let mut s = s.try_borrow_mut().ok()?;
        s.iter_mut()
            .find(|(h, _)| *h == hwnd.0 as isize)
            .map(|(_, st)| f(st))
    })
}

pub(crate) fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

pub struct CandidateWindow {
    alive: Arc<AtomicBool>,
    hwnd: HWND,
    owner: std::cell::Cell<isize>,
    blur_queue: RefCell<Option<Rc<BlurQueue>>>,
}

fn register_class() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        // Omit CS_DROPSHADOW: Windows' legacy SysShadow layered window paints a
        // solid black interior directly behind the popup, which bleeds through
        // semi-transparent / acrylic backgrounds and lags behind
        // UpdateLayeredWindow resizes. DWMWCP_ROUND provides the native shadow.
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
        RegisterClassExW(&WNDCLASSEXW {
            cbSize: wc.cbSize,
            lpfnWndProc: Some(backdrop_proc),
            hInstance: wc.hInstance,
            lpszClassName: BACKDROP_CLASS,
            ..Default::default()
        });
    });
}

struct HwndGuard(Option<HWND>);

impl Drop for HwndGuard {
    fn drop(&mut self) {
        if let Some(hwnd) = self.0.take() {
            unsafe {
                let _ = DestroyWindow(hwnd);
            }
        }
    }
}

unsafe fn reclaim_alive_userdata(hwnd: HWND) {
    let ptr = unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0) } as usize as *const AtomicBool;
    if !ptr.is_null() {
        let alive = unsafe { Arc::from_raw(ptr) };
        alive.store(false, Ordering::Release);
    }
}

unsafe extern "system" fn backdrop_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    std::panic::catch_unwind(|| unsafe {
        match msg {
            WM_NCDESTROY => {
                reclaim_alive_userdata(hwnd);
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
            WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    })
    .unwrap_or(LRESULT(0))
}

// DWM backdrops require a redirected window. Keep the material directly below
// the layered candidate surface, which is also used in immersive hosts.
pub(crate) struct Backdrop {
    alive: Arc<AtomicBool>,
    hwnd: HWND,
    appearance: (bool, AcrylicBlur),
    composition: Option<BlurComposition>,
}

impl Backdrop {
    pub(crate) fn hwnd(&self) -> HWND {
        self.hwnd
    }
}

impl Drop for Backdrop {
    fn drop(&mut self) {
        drop(self.composition.take());
        unsafe {
            if self.alive.load(Ordering::Acquire) {
                let _ = DestroyWindow(self.hwnd);
            }
        }
    }
}

pub(crate) fn create_backdrop(
    owner: Option<HWND>,
    dark: bool,
    blur: AcrylicBlur,
) -> Result<Backdrop> {
    register_class();
    unsafe {
        let hwnd = CreateWindowExW(
            WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT,
            BACKDROP_CLASS,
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
        .inspect_err(|error| {
            crate::debug_log!(
                "acrylic: create backdrop window for {}: {error}",
                crate::window_text(owner)
            );
        })?;
        let mut guard = HwndGuard(Some(hwnd));
        let margins = MARGINS {
            cxLeftWidth: -1,
            cxRightWidth: -1,
            cyTopHeight: -1,
            cyBottomHeight: -1,
        };
        let dark_mode = i32::from(dark);
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            (&raw const dark_mode).cast(),
            4,
        );
        let corner = DWMWCP_ROUND;
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            (&raw const corner).cast(),
            4,
        );
        let no_border = DWMWA_COLOR_NONE;
        let _ = DwmSetWindowAttribute(hwnd, DWMWA_BORDER_COLOR, (&raw const no_border).cast(), 4);
        let alive = Arc::new(AtomicBool::new(true));
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, Arc::into_raw(alive.clone()) as _);
        guard.0 = None;
        let mut backdrop = Backdrop {
            alive,
            hwnd,
            appearance: (dark, blur),
            composition: None,
        };
        DwmExtendFrameIntoClientArea(hwnd, &margins)
            .inspect_err(|error| crate::debug_log!("acrylic: extend window frame: {error}"))?;
        let deviation = match blur {
            AcrylicBlur::Fine => 4.0,
            AcrylicBlur::Standard => 24.0,
            AcrylicBlur::Coarse => 48.0,
        };
        // Desktop Acrylic can substitute a solid fill. Let the candidate
        // window use its plain opacity if custom blur is unavailable.
        backdrop.composition = Some(crate::acrylic::custom_blur(hwnd, deviation)?);
        Ok(backdrop)
    }
}

fn position_backdrop(hwnd: HWND, rect: (i32, i32, i32, i32)) {
    let (x, y, w, h) = rect;
    if let Some(backdrop) = with_state(hwnd, |st| st.backdrop.as_ref().map(|b| b.hwnd)).flatten() {
        let placed = unsafe {
            SetWindowPos(
                backdrop,
                Some(hwnd),
                x,
                y,
                w,
                h,
                SWP_NOACTIVATE | SWP_SHOWWINDOW,
            )
            .is_ok()
        };
        if !placed {
            unsafe {
                let _ = ShowWindow(backdrop, SW_HIDE);
            }
        }
        with_state(hwnd, |st| st.backdrop_rect = placed.then_some(rect));
    }
}

fn destroy_backdrop(hwnd: HWND) {
    drop(with_state(hwnd, |st| {
        st.backdrop_rect = None;
        st.backdrop.take()
    }));
}

fn root_owner(owner: HWND) -> HWND {
    let root = unsafe { GetAncestor(owner, GA_ROOT) };
    if root.is_invalid() { owner } else { root }
}

impl CandidateWindow {
    /// Creates the window owned by `owner` (the application window the
    /// text is in). Owned windows stay above their owner, including in
    /// immersive hosts such as Windows Search, where an unowned topmost
    /// window would end up behind the host's UI.
    pub fn new(owner: Option<HWND>) -> Result<Self> {
        register_class();
        // UWP apps such as Sticky Notes run in an app container, where the
        // top-level window of the text may belong to another process and
        // cannot own our window (access denied). Fall back to the text's own
        // window, then to no owner.
        let mut owners = vec![];
        if let Some(owner) = owner {
            owners.push(Some(root_owner(owner)));
            owners.push(Some(owner));
        }
        owners.push(None);
        owners.dedup();
        let mut created = None;
        let mut error = None;
        for candidate in owners {
            match unsafe {
                CreateWindowExW(
                    WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_LAYERED,
                    CLASS_NAME,
                    PCWSTR::null(),
                    WS_POPUP,
                    0,
                    0,
                    1,
                    1,
                    candidate,
                    None,
                    Some(crate::dll_instance()),
                    None,
                )
            } {
                Ok(hwnd) => {
                    crate::debug_log!(
                        "candidate window: CreateWindowExW with owner {}",
                        crate::window_text(candidate)
                    );
                    created = Some((hwnd, candidate));
                    break;
                }
                Err(e) => {
                    crate::debug_log!(
                        "candidate window: CreateWindowExW with owner {} failed: {e}",
                        crate::window_text(candidate)
                    );
                    error = Some(e);
                }
            }
        }
        let Some((hwnd, owner)) = created else {
            return Err(error.unwrap_or_else(windows_core::Error::from_thread));
        };
        let mut guard = HwndGuard(Some(hwnd));
        unsafe {
            let pref = DWMWCP_ROUND;
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                &pref as *const _ as *const _,
                4,
            );
            let d2d: ID2D1Factory = D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)?;
            let dwrite: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED)?;
            let format = candidate_format(&dwrite, "", CandidateFontWeight::Current)?;
            let small = small_format(&dwrite, CandidateFontWeight::Current)?;
            let index_layouts = index_layouts(&dwrite, &small);
            let state = State {
                backdrop: None,
                d2d,
                dwrite,
                target: None,
                brushes: None,
                per_pixel_alpha: false,
                last_border: None,
                format,
                font_family: String::new(),
                font_weight: CandidateFontWeight::Current,
                small,
                index_layouts,
                footer_cache: None,
                pal: palette(),
                gaming_mode: false,
                fade_enabled: true,
                rows_style: RowStyle::default(),
                rainbow_border: None,
                items: Vec::new(),
                rows: Vec::new(),
                row_text_limit: 0.0,
                input: None,
                selected: 0,
                page_start: 0,
                page_len: 0,
                total: 0,
                suggest: false,
                scale: 1.0,
                width: MIN_W,
                anim_from: 0.0,
                anim_start: Instant::now(),
                size_from: (MIN_W, 0.0),
                size_to: (MIN_W, 0.0),
                size_anim_start: Instant::now(),
                placement: None,
                last_rect: None,
                placed_rect: None,
                backdrop_rect: None,
                shown_at: Instant::now(),
                hidden_at: None,
                fading_out: None,
                visible: false,
                on_click: None,
                on_background_result: None,
                on_relayout: None,
                last_anchor: None,
            };
            let alive = Arc::new(AtomicBool::new(true));
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, Arc::into_raw(alive.clone()) as _);
            guard.0 = None;
            STATES.with(|s| s.borrow_mut().push((hwnd.0 as isize, Box::new(state))));
            LIVE_STATE
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .hwnds
                .push(hwnd.0 as isize);
            Ok(Self {
                alive,
                hwnd,
                owner: std::cell::Cell::new(owner.map_or(0, |h| h.0 as isize)),
                blur_queue: RefCell::new(None),
            })
        }
    }

    /// Changes the owner window (e.g. focus moved to another window of the
    /// same thread).
    pub fn set_owner(&self, owner: HWND) {
        let current = self.owner.get();
        if current == owner.0 as isize {
            return;
        }
        let root = root_owner(owner);
        if current == root.0 as isize {
            return;
        }
        for candidate in [root, owner] {
            unsafe {
                SetLastError(ERROR_SUCCESS);
                let previous = SetWindowLongPtrW(self.hwnd, GWLP_HWNDPARENT, candidate.0 as _);
                if previous == 0 && GetLastError() != ERROR_SUCCESS {
                    if candidate == owner {
                        return;
                    }
                    continue;
                }
            }
            self.owner.set(candidate.0 as isize);
            with_state(self.hwnd, |st| st.placement = None);
            if let Some(backdrop) =
                with_state(self.hwnd, |st| st.backdrop.as_ref().map(|b| b.hwnd)).flatten()
            {
                unsafe { SetWindowLongPtrW(backdrop, GWLP_HWNDPARENT, candidate.0 as _) };
            }
            return;
        }
    }

    /// Shows the candidate list and/or typed input next to the focused text.
    pub fn show(
        &self,
        list: Option<&CandidateList>,
        input: Option<&str>,
        anchor: RECT,
        look: &ListLook,
    ) {
        let ListLook {
            gaming_mode,
            window_fade,
            font_family,
            rows: rows_style,
        } = *look;
        let gaming_mode = gaming_mode && list.is_some();
        let hwnd = self.hwnd;
        unsafe {
            let _ = KillTimer(Some(hwnd), RELAYOUT_TIMER_ID);
        }
        let geom = with_state(hwnd, |st| unsafe {
            let previous = st.placement.filter(|_| {
                // Typing moves the caret along the line; keep the side
                // (above or below) while it stays on the same line.
                st.visible
                    && st
                        .last_anchor
                        .is_some_and(|last| (last.top, last.bottom) == (anchor.top, anchor.bottom))
            });
            st.last_anchor = Some(anchor);
            let dpi = GetDpiForWindow(hwnd);
            st.scale = if dpi == 0 { 1.0 } else { dpi as f32 / 96.0 };
            let work = monitor_work_area(anchor);
            let width_limit = (work.right.saturating_sub(work.left) as f32 / st.scale).max(1.0);
            let (page_start, items, selected, total, suggest) =
                list.map_or((0, &[][..], 0, 0, false), |list| {
                    let start = list.page_start();
                    let end = (start + list.page_size).min(list.items.len());
                    (
                        start,
                        &list.items[start..end],
                        list.selected,
                        list.items.len(),
                        list.kind == ListKind::Suggestion,
                    )
                });
            let was_visible = st.visible;
            let prev_size = if was_visible {
                st.animated_size()
            } else {
                (0.0, 0.0)
            };
            if !was_visible || st.gaming_mode != gaming_mode {
                if gaming_mode {
                    SetTimer(Some(hwnd), RAINBOW_TIMER_ID, RAINBOW_FRAME_MS, None);
                } else {
                    let _ = KillTimer(Some(hwnd), RAINBOW_TIMER_ID);
                    st.rainbow_border = None;
                }
                st.gaming_mode = gaming_mode;
            }
            let prev_row = if was_visible && st.page_len > 0 && st.page_start == page_start {
                st.highlight_row()
            } else {
                (selected - page_start) as f32
            };
            let mut font_changed = false;
            let weight_changed = st.font_weight != rows_style.font_weight;
            if (st.font_family != font_family || weight_changed)
                && let Ok(format) =
                    candidate_format(&st.dwrite, font_family, rows_style.font_weight)
            {
                st.font_family = font_family.to_owned();
                st.font_weight = rows_style.font_weight;
                st.format = format;
                font_changed = true;
            }
            if weight_changed && let Ok(small) = small_format(&st.dwrite, rows_style.font_weight) {
                st.small = small;
                st.index_layouts = index_layouts(&st.dwrite, &st.small);
                st.footer_cache = None;
            }
            let row_text_limit = (width_limit - st.padding() * 2.0 - INDEX_W - TEXT_PAD_R).max(1.0);
            if font_changed
                || st.items != items
                || st.row_text_limit != row_text_limit
                || st.rows.iter().any(Option::is_none)
            {
                st.items = items.to_vec();
                st.row_text_limit = row_text_limit;
                let mut max_width: f32 = 0.0;
                let ellipsis = st.dwrite.CreateEllipsisTrimmingSign(&st.format).ok();
                let trim = DWRITE_TRIMMING {
                    granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER,
                    ..Default::default()
                };
                st.rows = items
                    .iter()
                    .map(|item| {
                        let layout = st
                            .dwrite
                            .CreateTextLayout(&wide(item), &st.format, row_text_limit, ROW_H)
                            .ok()?;
                        layout.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP).ok()?;
                        if let Some(ellipsis) = &ellipsis {
                            layout.SetTrimming(&trim, ellipsis).ok()?;
                        }
                        let mut metrics = DWRITE_TEXT_METRICS::default();
                        let _ = layout.GetMetrics(&mut metrics);
                        max_width = max_width.max(metrics.widthIncludingTrailingWhitespace);
                        Some((layout, metrics.height.min(ROW_H)))
                    })
                    .collect();
                st.width = (PAD * 2.0 + INDEX_W + max_width + TEXT_PAD_R)
                    .max(MIN_W)
                    .ceil();
            }
            st.input = input.and_then(|text| {
                let layout = st
                    .dwrite
                    .CreateTextLayout(
                        &wide(text),
                        &st.small,
                        (width_limit - 2.0 * (st.padding() + INPUT_PAD)).clamp(1.0, INPUT_MAX_W),
                        INPUT_H,
                    )
                    .ok()?;
                layout.SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP).ok()?;
                let ellipsis = st.dwrite.CreateEllipsisTrimmingSign(&st.small).ok()?;
                let trim = DWRITE_TRIMMING {
                    granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER,
                    ..Default::default()
                };
                layout.SetTrimming(&trim, &ellipsis).ok()?;
                let mut metrics = DWRITE_TEXT_METRICS::default();
                layout.GetMetrics(&mut metrics).ok()?;
                Some((layout, metrics))
            });
            st.page_start = page_start;
            st.page_len = items.len();
            st.selected = selected;
            st.total = total;
            st.suggest = suggest;
            // Slide the highlight only when it moves, so that typing does
            // not keep the window animating.
            st.anim_from = prev_row;
            st.anim_start = if (prev_row - (selected - page_start) as f32).abs() > 0.001 {
                Instant::now()
            } else {
                Instant::now()
                    .checked_sub(std::time::Duration::from_secs(1))
                    .unwrap_or_else(Instant::now)
            };
            st.fade_enabled = window_fade;
            st.rows_style = rows_style;
            let was_fading_out = st.fading_out.take().is_some();
            if !was_visible {
                st.pal = palette();
                let fade = window_fade
                    && !was_fading_out
                    && st
                        .hidden_at
                        .is_none_or(|t| t.elapsed().as_millis() > REFADE_AFTER_MS);
                st.shown_at = if fade {
                    Instant::now()
                } else {
                    Instant::now()
                        .checked_sub(std::time::Duration::from_secs(1))
                        .unwrap_or_else(Instant::now)
                };
                let border = st.pal.border;
                if st.last_border != Some(border.0) {
                    let _ = DwmSetWindowAttribute(
                        hwnd,
                        DWMWA_BORDER_COLOR,
                        &border as *const _ as *const _,
                        4,
                    );
                    st.last_border = Some(border.0);
                }
            }
            let target_size = (st.window_width().min(width_limit), st.target_height());
            if !was_visible {
                st.size_from = target_size;
                st.size_to = target_size;
                st.size_anim_start = Instant::now()
                    .checked_sub(std::time::Duration::from_secs(1))
                    .unwrap_or_else(Instant::now);
            } else if (target_size.0 - st.size_to.0).abs() > 0.5
                || (target_size.1 - st.size_to.1).abs() > 0.5
            {
                st.size_from = prev_size;
                st.size_to = target_size;
                st.size_anim_start = Instant::now();
            }
            st.size_from.0 = st.size_from.0.min(width_limit);
            let (cur_w, cur_h) = st.animated_size();

            st.visible = true;
            let w_px = (cur_w * st.scale).round().max(1.0) as i32;
            let h_px = (cur_h * st.scale).round().max(1.0) as i32;
            let placement = choose_placement(
                anchor,
                work,
                w_px.max((target_size.0 * st.scale).round() as i32),
                (target_size.1 * st.scale).round() as i32,
                previous,
            );
            st.placement = Some(placement);
            let rect = placement.rect(w_px, h_px);
            let moved = !was_visible || st.placed_rect != Some(rect);
            st.last_rect = Some(rect);
            (rect, moved, was_visible, st.pal.acrylic)
        });
        let Some(((x, y, w, h), moved, was_visible, acrylic)) = geom else {
            crate::debug_log!("candidate window: no state for {:#x}", hwnd.0 as usize);
            return;
        };
        if !was_visible
            && with_state(self.hwnd, |st| st.backdrop.as_ref().map(|b| b.appearance))
                != Some(acrylic)
        {
            destroy_backdrop(self.hwnd);
            if let Some((dark, blur)) = acrylic {
                match BlurQueue::acquire() {
                    Ok(queue) => {
                        self.blur_queue.replace(queue);
                    }
                    Err(error) => {
                        crate::debug_log!("initialize acrylic dispatcher queue: {error}")
                    }
                }
                let owner = HWND(self.owner.get() as _);
                let backdrop = create_backdrop((!owner.is_invalid()).then_some(owner), dark, blur)
                    .inspect_err(|error| crate::debug_log!("candidate acrylic: {error}"))
                    .ok();
                with_state(self.hwnd, |st| st.backdrop = backdrop);
            }
        }
        let per_pixel_alpha = with_state(self.hwnd, |st| {
            let per_pixel_alpha = st.pal.bg_alpha < 1.0;
            if st.per_pixel_alpha != per_pixel_alpha {
                st.per_pixel_alpha = per_pixel_alpha;
                st.rainbow_border = None;
                st.target = None;
                st.brushes = None;
            }
            per_pixel_alpha
        })
        .unwrap_or_default();
        unsafe {
            let _ = KillTimer(Some(self.hwnd), HIDE_TIMER_ID);
            if moved {
                // Move, resize, and draw the layered bitmap in one update,
                // then bring it to the top.
                let drawn = matches!(
                    with_state(self.hwnd, |st| render(self.hwnd, st)),
                    Some(Ok(()))
                );
                let placed = if drawn {
                    SetWindowPos(
                        self.hwnd,
                        Some(HWND_TOPMOST),
                        0,
                        0,
                        0,
                        0,
                        SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW,
                    )
                } else {
                    SetWindowPos(
                        self.hwnd,
                        Some(HWND_TOPMOST),
                        x,
                        y,
                        w,
                        h,
                        SWP_NOACTIVATE | SWP_SHOWWINDOW,
                    )
                };
                crate::debug_log!(
                    "candidate window: show at ({x}, {y}) {w}x{h}, anchor {}, was visible {was_visible}, per-pixel alpha {per_pixel_alpha}, result {placed:?}, visible {}",
                    crate::rect_text(anchor),
                    windows::Win32::UI::WindowsAndMessaging::IsWindowVisible(self.hwnd).as_bool()
                );
                let rect = (x, y, w, h);
                with_state(self.hwnd, |st| {
                    st.placed_rect = placed.is_ok().then_some(rect)
                });
                position_backdrop(self.hwnd, rect);
            } else if with_state(self.hwnd, |st| {
                st.backdrop.is_some() && st.backdrop_rect != Some((x, y, w, h))
            })
            .unwrap_or(false)
            {
                position_backdrop(self.hwnd, (x, y, w, h));
            }
            // The paint below draws a still window; frames are only needed
            // while something moves.
            if with_state(self.hwnd, |st| st.animating() || st.pending_size()).unwrap_or(true) {
                SetTimer(Some(self.hwnd), TIMER_ID, 8, None);
            }
            if !moved {
                // Draw the new contents now rather than waiting for WM_PAINT.
                let _ = with_state(self.hwnd, |st| render(self.hwnd, st));
            }
        }
    }

    /// Sets the handler for clicks on candidate rows.
    pub fn set_on_click(&self, f: impl Fn(usize) + 'static) {
        with_state(self.hwnd, |st| st.on_click = Some(std::rc::Rc::new(f)));
    }

    /// Sets the handler for background live conversion results.
    pub fn set_on_live(&self, f: impl Fn(BackgroundResult) + 'static) {
        with_state(self.hwnd, |st| {
            st.on_background_result = Some(std::rc::Rc::new(f))
        });
    }

    /// Sets the handler for [`relayout_after`].
    pub fn set_on_relayout(&self, f: impl Fn() + 'static) {
        with_state(self.hwnd, |st| st.on_relayout = Some(std::rc::Rc::new(f)));
    }

    /// Where the list was last shown, if it is still showing.
    pub fn visible_anchor(&self) -> Option<RECT> {
        with_state(self.hwnd, |st| st.last_anchor.filter(|_| st.visible)).flatten()
    }

    /// Where the list was last shown.
    pub fn last_anchor(&self) -> Option<RECT> {
        with_state(self.hwnd, |st| st.last_anchor).flatten()
    }

    /// Raw window handle, for [`post_live`] from other threads.
    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    pub fn raw(&self) -> isize {
        self.hwnd.0 as isize
    }

    pub fn hide(&self) {
        hide_now(self.hwnd);
    }

    /// Hides after a short delay unless shown again first (while typing).
    pub fn hide_soon(&self) {
        if with_state(self.hwnd, |st| st.input.is_some()) == Some(true) {
            self.hide();
            return;
        }
        if with_state(self.hwnd, |st| st.visible) == Some(true) {
            unsafe {
                SetTimer(Some(self.hwnd), HIDE_TIMER_ID, HIDE_DELAY_MS, None);
            }
        }
    }
}

fn hide_now(hwnd: HWND) {
    let start_fade = with_state(hwnd, |st| {
        if !st.visible {
            return None;
        }
        let from = st.fade_factor();
        st.visible = false;
        if st.fade_enabled && from > 0.01 {
            st.fading_out = Some((Instant::now(), from));
            Some(true)
        } else {
            st.fading_out = None;
            st.hidden_at = Some(Instant::now());
            Some(false)
        }
    })
    .flatten();
    unsafe {
        let _ = KillTimer(Some(hwnd), HIDE_TIMER_ID);
        match start_fade {
            Some(true) => {
                let _ = KillTimer(Some(hwnd), RAINBOW_TIMER_ID);
                SetTimer(Some(hwnd), TIMER_ID, 8, None);
            }
            Some(false) => {
                finish_hide(hwnd);
            }
            None => {}
        }
    }
}

fn finish_hide(hwnd: HWND) {
    let backdrop = with_state(hwnd, |st| {
        st.visible = false;
        st.input = None;
        st.fading_out = None;
        st.last_rect = None;
        st.placed_rect = None;
        st.backdrop_rect = None;
        st.hidden_at = Some(Instant::now());
        st.backdrop.as_ref().map(|b| b.hwnd)
    })
    .flatten();
    unsafe {
        let _ = KillTimer(Some(hwnd), TIMER_ID);
        let _ = KillTimer(Some(hwnd), RAINBOW_TIMER_ID);
        if let Some(backdrop) = backdrop {
            let _ = ShowWindow(backdrop, SW_HIDE);
        }
        let _ = ShowWindow(hwnd, SW_HIDE);
    }
}

impl Drop for CandidateWindow {
    fn drop(&mut self) {
        {
            let mut live = LIVE_STATE.lock().unwrap_or_else(|e| e.into_inner());
            live.hwnds.retain(|h| *h != self.hwnd.0 as isize);
            live.mailbox.retain(|(h, _)| *h != self.hwnd.0 as isize);
        }
        destroy_backdrop(self.hwnd);
        STATES.with(|s| {
            if let Ok(mut s) = s.try_borrow_mut() {
                s.retain(|(h, _)| *h != self.hwnd.0 as isize);
            }
        });
        unsafe {
            if self.is_alive() {
                let _ = DestroyWindow(self.hwnd);
            }
        }
    }
}

pub(crate) struct RainbowBorder {
    colors: ID2D1LinearGradientBrush,
    glint: ID2D1LinearGradientBrush,
}

pub(crate) fn make_rainbow_border(rt: &ID2D1RenderTarget) -> Result<RainbowBorder> {
    // Match the first and last color so the repeating gradient has no seam.
    let colors = [
        (255, 20, 103),
        (255, 154, 0),
        (209, 255, 0),
        (0, 255, 150),
        (0, 190, 255),
        (156, 29, 255),
        (255, 20, 103),
    ];
    let stops: [_; 7] = std::array::from_fn(|i| {
        let (r, g, b) = colors[i];
        D2D1_GRADIENT_STOP {
            position: i as f32 / 6.0,
            color: rgb(r, g, b, 1.0),
        }
    });
    let glint = [
        (0.0, 0.0),
        (0.38, 0.0),
        (0.46, 0.3),
        (0.5, 1.0),
        (0.58, 0.0),
        (1.0, 0.0),
    ]
    .map(|(position, alpha)| D2D1_GRADIENT_STOP {
        position,
        color: rgb(255, 255, 255, alpha),
    });
    let gradient = |stops: &[D2D1_GRADIENT_STOP]| unsafe {
        let stops =
            rt.CreateGradientStopCollection(stops, D2D1_GAMMA_2_2, D2D1_EXTEND_MODE_WRAP)?;
        let properties = D2D1_LINEAR_GRADIENT_BRUSH_PROPERTIES {
            endPoint: windows_numerics::Vector2 { x: 1.0, y: 0.0 },
            ..Default::default()
        };
        rt.CreateLinearGradientBrush(&properties, None, &stops)
    };
    Ok(RainbowBorder {
        colors: gradient(&stops)?,
        glint: gradient(&glint)?,
    })
}

pub(crate) fn draw_rainbow_border(
    rt: &ID2D1RenderTarget,
    brushes: &RainbowBorder,
    width: f32,
    height: f32,
    elapsed: f32,
) {
    use windows_numerics::Vector2;

    let inset = 2.5;
    let border = D2D1_ROUNDED_RECT {
        rect: D2D_RECT_F {
            left: inset,
            top: inset,
            right: width - inset,
            bottom: height - inset,
        },
        radiusX: 8.0,
        radiusY: 8.0,
    };
    let slide = |brush: &ID2D1LinearGradientBrush, travel: f32| unsafe {
        let phase = travel.fract();
        brush.SetStartPoint(Vector2 {
            x: width * phase,
            y: height * phase,
        });
        brush.SetEndPoint(Vector2 {
            x: width * (1.0 + phase),
            y: height * (1.0 + phase),
        });
    };
    slide(&brushes.colors, elapsed / 1.2);
    slide(&brushes.glint, -elapsed / 0.9);
    unsafe {
        let edge_width = 2.3;
        for (thickness, opacity) in [(14.0, 0.14), (9.0, 0.23), (5.0, 0.53), (edge_width, 1.0)] {
            brushes.colors.SetOpacity(opacity);
            rt.DrawRoundedRectangle(
                &border,
                &brushes.colors,
                thickness,
                None::<&ID2D1StrokeStyle>,
            );
        }
        rt.DrawRoundedRectangle(
            &border,
            &brushes.glint,
            edge_width,
            None::<&ID2D1StrokeStyle>,
        );
    }
}

/// The Search compositor can leave an HWND render target blank. An owned
/// layered popup receives the complete candidate image in one update.
pub(crate) struct LayeredBitmap {
    dc: HDC,
    bitmap: HBITMAP,
    previous: HGDIOBJ,
    size: D2D_SIZE_U,
}

impl LayeredBitmap {
    pub(crate) fn new(size: D2D_SIZE_U) -> Result<Self> {
        let info = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: size.width as i32,
                biHeight: -(size.height as i32),
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        unsafe {
            let dc = CreateCompatibleDC(None);
            if dc.is_invalid() {
                return Err(Error::new(
                    E_FAIL,
                    "Could not create the candidate bitmap DC",
                ));
            }
            let mut bits = std::ptr::null_mut();
            let bitmap = match CreateDIBSection(Some(dc), &info, DIB_RGB_COLORS, &mut bits, None, 0)
            {
                Ok(bitmap) => bitmap,
                Err(error) => {
                    let _ = DeleteDC(dc);
                    return Err(error);
                }
            };
            if bits.is_null() {
                let _ = DeleteObject(HGDIOBJ(bitmap.0));
                let _ = DeleteDC(dc);
                return Err(Error::new(
                    E_FAIL,
                    "Could not lock the candidate bitmap pixels",
                ));
            }
            let previous = SelectObject(dc, HGDIOBJ(bitmap.0));
            if previous.is_invalid() {
                let _ = DeleteObject(HGDIOBJ(bitmap.0));
                let _ = DeleteDC(dc);
                return Err(Error::new(E_FAIL, "Could not select the candidate bitmap"));
            }
            Ok(Self {
                dc,
                bitmap,
                previous,
                size,
            })
        }
    }

    pub(crate) fn dc(&self) -> HDC {
        self.dc
    }

    pub(crate) fn present(&self, hwnd: HWND, alpha: u8, per_pixel_alpha: bool) -> Result<()> {
        self.present_size(hwnd, None, self.size, alpha, per_pixel_alpha)
    }

    /// Shows the bitmap as the window's content. With `pos`, the window
    /// also moves and resizes in the same update, so no frame shows the
    /// new size with the old content.
    pub(crate) fn present_size(
        &self,
        hwnd: HWND,
        pos: Option<POINT>,
        size: D2D_SIZE_U,
        alpha: u8,
        per_pixel_alpha: bool,
    ) -> Result<()> {
        let size = SIZE {
            cx: size.width as i32,
            cy: size.height as i32,
        };
        unsafe {
            if per_pixel_alpha || alpha < 255 {
                let blend = BLENDFUNCTION {
                    BlendOp: AC_SRC_OVER as u8,
                    BlendFlags: 0,
                    SourceConstantAlpha: alpha,
                    AlphaFormat: if per_pixel_alpha {
                        AC_SRC_ALPHA as u8
                    } else {
                        0
                    },
                };
                UpdateLayeredWindow(
                    hwnd,
                    None,
                    pos.as_ref().map(|p| p as *const POINT),
                    Some(&size),
                    Some(self.dc),
                    Some(&POINT::default()),
                    COLORREF(0),
                    Some(&blend),
                    ULW_ALPHA,
                )
            } else {
                UpdateLayeredWindow(
                    hwnd,
                    None,
                    pos.as_ref().map(|p| p as *const POINT),
                    Some(&size),
                    Some(self.dc),
                    Some(&POINT::default()),
                    COLORREF(0),
                    None,
                    ULW_OPAQUE,
                )
            }
        }
    }
}

impl Drop for LayeredBitmap {
    fn drop(&mut self) {
        unsafe {
            SelectObject(self.dc, self.previous);
            let _ = DeleteObject(HGDIOBJ(self.bitmap.0));
            let _ = DeleteDC(self.dc);
        }
    }
}

fn render(hwnd: HWND, st: &mut State) -> Result<()> {
    unsafe {
        // A bitmap window takes its place and size from the update that
        // shows the drawing, so draw at the size it is about to have.
        let frame = st.last_rect;
        let mut rc = RECT::default();
        match frame {
            Some((_, _, w, h)) => {
                rc = RECT {
                    left: 0,
                    top: 0,
                    right: w,
                    bottom: h,
                }
            }
            None => windows::Win32::UI::WindowsAndMessaging::GetClientRect(hwnd, &mut rc)?,
        }
        let size = D2D_SIZE_U {
            width: (rc.right - rc.left).max(0) as u32,
            height: (rc.bottom - rc.top).max(0) as u32,
        };
        if size.width == 0 || size.height == 0 {
            return Ok(());
        }
        let rt: ID2D1RenderTarget = match st.target.as_mut() {
            Some((target, bitmap)) => {
                if size.width > bitmap.size.width || size.height > bitmap.size.height {
                    let grown = D2D_SIZE_U {
                        width: size.width.max(bitmap.size.width),
                        height: size.height.max(bitmap.size.height),
                    };
                    *bitmap = LayeredBitmap::new(grown)?;
                }
                target.BindDC(bitmap.dc, &rc)?;
                target.cast()?
            }
            None => {
                let props = D2D1_RENDER_TARGET_PROPERTIES {
                    r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
                    pixelFormat: D2D1_PIXEL_FORMAT {
                        format: DXGI_FORMAT_B8G8R8A8_UNORM,
                        alphaMode: if st.per_pixel_alpha {
                            D2D1_ALPHA_MODE_PREMULTIPLIED
                        } else {
                            D2D1_ALPHA_MODE_IGNORE
                        },
                    },
                    ..Default::default()
                };
                let bitmap = LayeredBitmap::new(size)?;
                let target = st.d2d.CreateDCRenderTarget(&props)?;
                target.BindDC(bitmap.dc, &rc)?;
                let rt = target.cast()?;
                st.target = Some((target, bitmap));
                st.brushes = None;
                rt
            }
        };
        if st.gaming_mode && st.rainbow_border.is_none() {
            st.rainbow_border = make_rainbow_border(&rt).ok();
        }
        let brushes = match &mut st.brushes {
            Some(cached) => {
                cached.sync(&st.pal);
                cached.clone()
            }
            None => {
                let created = CachedBrushes::new(&rt, &st.pal)?;
                st.brushes = Some(created.clone());
                created
            }
        };
        let dpi = 96.0 * st.scale;
        rt.SetDpi(dpi, dpi);
        rt.BeginDraw();
        let mut background = st.pal.bg;
        if st.per_pixel_alpha {
            background.a = st.pal.bg_alpha;
        }
        rt.Clear(Some(&background));
        let pad = st.padding();
        let width = size.width as f32 / st.scale;
        let height = size.height as f32 / st.scale;
        let rows = st.candidate_rows(height);
        let highlight_row = st.highlight_row();
        if st.page_len > 0 {
            let footer_key = (st.suggest, st.selected, st.total);
            if st
                .footer_cache
                .as_ref()
                .is_none_or(|(k, _, _, _)| *k != footer_key)
            {
                let text = if st.suggest {
                    wide("Tab")
                } else {
                    wide(&format!("{} / {}", st.selected + 1, st.total))
                };
                st.footer_cache = st
                    .dwrite
                    .CreateTextLayout(&text, &st.small, 500.0, FOOTER_H)
                    .ok()
                    .map(|l| {
                        let mut m = DWRITE_TEXT_METRICS::default();
                        let _ = l.GetMetrics(&mut m);
                        (footer_key, l, m.width, m.height)
                    });
            }
        }
        let brush = &brushes.text;
        let sub = &brushes.sub;
        let hover = &brushes.hover;
        let accent = &brushes.accent;
        let separator = &brushes.separator;

        if let Some((layout, metrics)) = &st.input {
            let origin = windows_numerics::Vector2 {
                x: pad + INPUT_PAD,
                y: pad + (INPUT_H - metrics.height) / 2.0,
            };
            rt.DrawTextLayout(
                origin,
                layout,
                sub,
                D2D1_DRAW_TEXT_OPTIONS_CLIP | D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT,
            );
        }

        // Clip candidate rows above the footer so shrinking smoothly never overlaps it.
        if st.page_len > 0 {
            rt.PushAxisAlignedClip(
                &D2D_RECT_F {
                    left: pad,
                    top: rows.top,
                    right: (width - pad).max(pad),
                    bottom: rows.bottom,
                },
                D2D1_ANTIALIAS_MODE_PER_PRIMITIVE,
            );
        }

        // Selection pill + accent bar (animated).
        if st.page_len > 0 && !st.suggest {
            let top = rows.row_top(highlight_row);
            let pill = D2D1_ROUNDED_RECT {
                rect: D2D_RECT_F {
                    left: pad,
                    top: top + 2.0,
                    right: (width - pad).max(pad),
                    bottom: top + ROW_H - 2.0,
                },
                radiusX: 4.0,
                radiusY: 4.0,
            };
            rt.FillRoundedRectangle(&pill, hover);
            if st.rows_style.accent_bar {
                let bar_width = st.rows_style.accent_bar_width.clamp(1.0, 8.0);
                let bar = D2D1_ROUNDED_RECT {
                    rect: D2D_RECT_F {
                        left: pad,
                        top: top + 9.0,
                        right: pad + bar_width,
                        bottom: top + ROW_H - 9.0,
                    },
                    radiusX: bar_width / 2.0,
                    radiusY: bar_width / 2.0,
                };
                rt.FillRoundedRectangle(&bar, accent);
            }
        }

        // Lines between the rows, in the middle of the gap. About one DIP
        // thick, rounded to whole device pixels and placed on them so the
        // line stays sharp at any display scale.
        if st.rows_style.separator && st.rows.len() > 1 {
            let pitch = row_pitch(st.rows_style.gap);
            let thickness = st.scale.round().max(1.0);
            for i in 0..st.rows.len() - 1 {
                let y = rows.row_top(i as f32) + (ROW_H + pitch) / 2.0;
                let y = ((y * st.scale).floor() + thickness / 2.0) / st.scale;
                rt.DrawLine(
                    windows_numerics::Vector2 {
                        x: pad + SEPARATOR_INSET,
                        y,
                    },
                    windows_numerics::Vector2 {
                        x: (width - pad - SEPARATOR_INSET).max(pad),
                        y,
                    },
                    separator,
                    thickness / st.scale,
                    None,
                );
            }
        }

        for (i, row) in st.rows.iter().enumerate() {
            let y = rows.row_top(i as f32);
            // Digits are typed as text while composing, so suggestions
            // are not numbered.
            if !st.suggest
                && let Some(Some((l, h))) = st.index_layouts.get(i)
            {
                let origin = windows_numerics::Vector2 {
                    x: pad + 12.0,
                    y: y + (ROW_H - h) / 2.0,
                };
                rt.DrawTextLayout(origin, l, sub, Default::default());
            }
            if let Some((layout, height)) = row {
                let origin = windows_numerics::Vector2 {
                    x: pad + INDEX_W,
                    y: y + (ROW_H - height) / 2.0,
                };
                rt.DrawTextLayout(
                    origin,
                    layout,
                    brush,
                    D2D1_DRAW_TEXT_OPTIONS_CLIP | D2D1_DRAW_TEXT_OPTIONS_ENABLE_COLOR_FONT,
                );
            }
        }
        if st.page_len > 0 {
            rt.PopAxisAlignedClip();
        }
        // Footer: position / total.
        if st.page_len > 0
            && let Some((_, l, fw, fh)) = &st.footer_cache
        {
            let y = rows.bottom;
            let origin = windows_numerics::Vector2 {
                x: (width - pad - 10.0 - fw).max(pad),
                y: y + (FOOTER_H - fh) / 2.0 - 2.0,
            };
            rt.DrawTextLayout(origin, l, sub, Default::default());
        }
        if let Some(rainbow) = &st.rainbow_border {
            draw_rainbow_border(
                &rt,
                rainbow,
                size.width as f32 / st.scale,
                size.height as f32 / st.scale,
                st.shown_at.elapsed().as_secs_f32(),
            );
        }
        if let Err(e) = rt.EndDraw(None, None) {
            // Device lost: recreate next time.
            st.target = None;
            st.brushes = None;
            st.rainbow_border = None;
            return Err(e);
        }
        let opacity = if st.per_pixel_alpha {
            1.0
        } else {
            st.pal.bg_alpha
        };
        let alpha = (255.0 * opacity * st.fade_factor()).round() as u8;
        if let Some((_, bitmap)) = &st.target {
            let pos = frame.map(|(x, y, _, _)| POINT { x, y });
            bitmap.present_size(hwnd, pos, size, alpha, st.per_pixel_alpha)?;
        }
    }
    Ok(())
}

const WM_APP_LIVE: u32 = WM_APP + 2;

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    // A panic must not unwind into the host application (that aborts it).
    std::panic::catch_unwind(|| unsafe { wndproc_inner(hwnd, msg, wparam, lparam) })
        .unwrap_or(LRESULT(0))
}

unsafe fn wndproc_inner(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    unsafe {
        match msg {
            WM_NCDESTROY => {
                {
                    let mut live = LIVE_STATE.lock().unwrap_or_else(|e| e.into_inner());
                    live.hwnds.retain(|h| *h != hwnd.0 as isize);
                    live.mailbox.retain(|(h, _)| *h != hwnd.0 as isize);
                }
                STATES.with(|s| {
                    if let Ok(mut s) = s.try_borrow_mut() {
                        s.retain(|(h, _)| *h != hwnd.0 as isize);
                    }
                });
                reclaim_alive_userdata(hwnd);
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
            WM_PAINT => {
                let mut ps = PAINTSTRUCT::default();
                BeginPaint(hwnd, &mut ps);
                if GetWindowLongPtrW(hwnd, GWLP_USERDATA) != 0 {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if let Some(Err(error)) = with_state(hwnd, |st| render(hwnd, st)) {
                            crate::debug_log!("render candidate window: {error}");
                        }
                    }));
                }
                let _ = EndPaint(hwnd, &ps);
                LRESULT(0)
            }
            WM_LBUTTONUP => {
                let y = ((lparam.0 >> 16) & 0xFFFF) as i16 as f32;
                // Look up the row and handler, then release the state borrow
                // before calling out (the handler updates this window).
                let hit = with_state(hwnd, |st| {
                    if !st.visible {
                        return None;
                    }
                    let mut rect = RECT::default();
                    windows::Win32::UI::WindowsAndMessaging::GetClientRect(hwnd, &mut rect).ok()?;
                    let height = (rect.bottom - rect.top) as f32 / st.scale;
                    let row = st
                        .candidate_rows(height)
                        .hit_test(y / st.scale, st.page_len)?;
                    st.on_click.clone().map(|f| (f, st.page_start + row))
                })
                .flatten();
                if let Some((f, index)) = hit {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(index)));
                }
                LRESULT(0)
            }
            WM_APP_LIVE => {
                let item = {
                    let mut live = LIVE_STATE.lock().unwrap_or_else(|e| e.into_inner());
                    live.mailbox
                        .iter()
                        .position(|(h, _)| *h == hwnd.0 as isize)
                        .map(|i| live.mailbox.remove(i))
                };
                let handler = with_state(hwnd, |st| st.on_background_result.clone()).flatten();
                if let (Some((_, result)), Some(f)) = (item, handler) {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(result)));
                }
                LRESULT(0)
            }
            WM_TIMER if wparam.0 == RELAYOUT_TIMER_ID => {
                let _ = KillTimer(Some(hwnd), RELAYOUT_TIMER_ID);
                let handler = with_state(hwnd, |st| st.on_relayout.clone()).flatten();
                if let Some(f) = handler {
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f()));
                }
                LRESULT(0)
            }
            WM_TIMER if wparam.0 == HIDE_TIMER_ID => {
                hide_now(hwnd);
                LRESULT(0)
            }
            WM_TIMER if wparam.0 == RAINBOW_TIMER_ID => {
                if with_state(hwnd, |st| st.visible && st.gaming_mode && !st.animating())
                    == Some(true)
                {
                    let _ = with_state(hwnd, |st| render(hwnd, st));
                }
                LRESULT(0)
            }
            WM_TIMER if wparam.0 == TIMER_ID => {
                let fade_done = with_state(hwnd, |st| {
                    st.fading_out.is_some_and(|(start, _)| {
                        start.elapsed().as_secs_f32() * 1000.0 >= FADE_OUT_MS
                    })
                })
                .unwrap_or(false);
                if fade_done {
                    finish_hide(hwnd);
                    return LRESULT(0);
                }
                let resize_rect = with_state(hwnd, |st| {
                    if !st.visible {
                        return None;
                    }
                    let placement = st.placement?;
                    let (cur_w, cur_h) = st.animated_size();
                    let w_px = (cur_w * st.scale).round().max(1.0) as i32;
                    let h_px = (cur_h * st.scale).round().max(1.0) as i32;
                    let rect = placement.rect(w_px, h_px);
                    // Also place again when the last placement failed.
                    if st.last_rect != Some(rect) || st.placed_rect != Some(rect) {
                        st.last_rect = Some(rect);
                        Some(rect)
                    } else {
                        None
                    }
                })
                .flatten();
                let animating = with_state(hwnd, |st| {
                    (st.visible || st.fading_out.is_some()) && (st.animating() || st.pending_size())
                })
                .unwrap_or(false);
                if !animating {
                    let _ = KillTimer(Some(hwnd), TIMER_ID);
                }
                let drawn = with_state(hwnd, |st| render(hwnd, st));
                if let Some(rect) = resize_rect {
                    let placed = matches!(drawn, Some(Ok(())));
                    with_state(hwnd, |st| st.placed_rect = placed.then_some(rect));
                    // Behind the drawn list, so the backdrop never shows alone.
                    position_backdrop(hwnd, rect);
                }
                LRESULT(0)
            }
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_keeps_the_divided_channel_values() {
        for v in 0..=255u8 {
            let expected = std::hint::black_box(v) as f32 / 255.0;
            let color = rgb(v, v, v, 0.5);
            assert_eq!(color.r.to_bits(), expected.to_bits(), "channel {v}");
            assert_eq!(color.g.to_bits(), expected.to_bits(), "channel {v}");
            assert_eq!(color.b.to_bits(), expected.to_bits(), "channel {v}");
            assert_eq!(color.a, 0.5);
        }
    }

    #[test]
    fn shrinking_candidate_rows_stop_at_the_footer() {
        let padding = PAD + GAMING_PAD;
        let top = padding + INPUT_H;
        let height = top + ROW_H * 1.5 + FOOTER_H + padding;
        let rows = CandidateRows::new(top, padding, height, DEFAULT_ROW_GAP);
        assert_eq!(rows.hit_test(top - 1.0, 3), None);
        assert_eq!(rows.hit_test(top, 3), Some(0));
        assert_eq!(rows.hit_test(rows.row_top(1.0), 3), Some(1));
        assert_eq!(rows.hit_test(rows.bottom - 1.0, 3), Some(1));
        assert_eq!(rows.hit_test(rows.bottom, 3), None);
        assert_eq!(rows.hit_test(rows.row_top(2.0), 3), None);

        let collapsed = CandidateRows::new(top, padding, top, DEFAULT_ROW_GAP);
        assert_eq!(collapsed.hit_test(top, 3), None);
    }

    #[test]
    fn row_gap_spaces_rows_and_keeps_the_default_layout() {
        // The default gap keeps rows exactly ROW_H apart, as before the setting.
        assert_eq!(row_pitch(DEFAULT_ROW_GAP), ROW_H);
        assert_eq!(rows_height(3, DEFAULT_ROW_GAP), ROW_H * 3.0);
        assert_eq!(rows_height(0, 10.0), 0.0);
        // Each extra DIP of gap goes between rows, not below the last one.
        assert_eq!(rows_height(1, 10.0), ROW_H);
        assert_eq!(rows_height(3, 10.0), ROW_H * 3.0 + 16.0);
        assert_eq!(rows_height(3, 0.0), ROW_H * 3.0 - 4.0);

        let top = PAD;
        let height = top + rows_height(3, 10.0) + FOOTER_H + PAD;
        let rows = CandidateRows::new(top, PAD, height, 10.0);
        assert_eq!(rows.row_top(1.0), top + ROW_H + 8.0);
        assert_eq!(rows.hit_test(rows.row_top(1.0) - 1.0, 3), Some(0));
        assert_eq!(rows.hit_test(rows.row_top(1.0), 3), Some(1));
        assert_eq!(rows.hit_test(rows.row_top(2.0) + ROW_H - 1.0, 3), Some(2));
    }

    #[test]
    fn separator_draws_a_line_between_rows_only_when_on() {
        use windows::Win32::Graphics::Gdi::GetPixel;

        let line_pixels = |separator: bool| {
            let popup = CandidateWindow::new(None).unwrap();
            let candidates = CandidateList {
                items: vec!["一".into(), "二".into(), "三".into()],
                selected: 2,
                page_size: 9,
                kind: ListKind::Conversion,
            };
            let anchor = RECT {
                left: 80,
                top: 80,
                right: 120,
                bottom: 100,
            };
            let style = RowStyle {
                gap: 8.0,
                separator,
                ..RowStyle::default()
            };
            let look = ListLook {
                rows: style,
                ..ListLook::default()
            };
            popup.show(Some(&candidates), None, anchor, &look);
            with_state(popup.hwnd, |state| {
                state.size_from = state.size_to;
                state.target = None;
                render(popup.hwnd, state).unwrap();
                let Some((_, bitmap)) = &state.target else {
                    panic!("expected a bitmap render target");
                };
                // The middle of the gap below the first row, away from text.
                let rows = state.candidate_rows(state.size_to.1);
                let y = rows.row_top(0.0) + (ROW_H + row_pitch(style.gap)) / 2.0;
                let y = (y * state.scale).floor() as i32;
                let x = ((state.padding() + SEPARATOR_INSET + 2.0) * state.scale) as i32;
                (x..x + 20)
                    .map(|x| unsafe { GetPixel(bitmap.dc, x, y) }.0)
                    .collect::<Vec<_>>()
            })
            .unwrap()
        };
        let off = line_pixels(false);
        let on = line_pixels(true);
        assert!(off.windows(2).all(|w| w[0] == w[1]), "{off:x?}");
        assert_ne!(on, off);
    }

    #[test]
    fn resize_keeps_its_anchor_at_the_screen_edge() {
        let work = RECT {
            left: 0,
            top: 0,
            right: 800,
            bottom: 600,
        };
        let anchor = RECT {
            left: 760,
            top: 520,
            right: 780,
            bottom: 540,
        };
        let small = choose_placement(anchor, work, 100, 40, None);
        assert_eq!(small.rect(100, 40), (700, 544, 100, 40));

        let growing = choose_placement(anchor, work, 250, 160, Some(small));
        assert_eq!(growing.rect(100, 40), (550, 476, 100, 40));
        assert_eq!(growing.rect(250, 160), (550, 356, 250, 160));

        let shrinking = choose_placement(anchor, work, 250, 40, Some(growing));
        let settled = choose_placement(anchor, work, 100, 40, Some(shrinking));
        assert_eq!(settled.rect(100, 40), (550, 476, 100, 40));
    }

    #[test]
    fn typing_moves_the_popup_with_the_caret_on_the_same_side() {
        let work = RECT {
            left: 0,
            top: 0,
            right: 800,
            bottom: 600,
        };
        let first = RECT {
            left: 100,
            top: 520,
            right: 100,
            bottom: 540,
        };
        let above = choose_placement(first, work, 100, 80, None);
        assert_eq!(above.rect(100, 80), (100, 436, 100, 80));

        // One more character: the caret moves right on the same line, and a
        // shorter list would fit below, but the popup stays above.
        let next = RECT { left: 116, ..first };
        let moved = choose_placement(next, work, 100, 40, Some(above));
        assert_eq!(moved.rect(100, 40), (116, 476, 100, 40));
    }

    #[test]
    fn detects_when_owner_destroys_candidate_window() {
        register_class();
        let owner = unsafe {
            CreateWindowExW(
                WS_EX_TOOLWINDOW,
                CLASS_NAME,
                PCWSTR::null(),
                WS_POPUP,
                0,
                0,
                1,
                1,
                None,
                None,
                Some(crate::dll_instance()),
                None,
            )
            .unwrap()
        };
        let popup = CandidateWindow::new(Some(owner)).unwrap();
        assert!(popup.is_alive());
        unsafe { DestroyWindow(owner).unwrap() };
        assert!(!popup.is_alive());
        drop(popup);
        let replacement = CandidateWindow::new(None).unwrap();
        assert!(replacement.is_alive());
    }

    #[test]
    fn long_suggestions_stay_on_one_line_within_the_monitor() {
        let popup = CandidateWindow::new(None).unwrap();
        let candidates = CandidateList {
            items: vec!["あ".repeat(2000), "短い候補".into()],
            selected: 0,
            page_size: 9,
            kind: ListKind::Suggestion,
        };
        let anchor = RECT {
            left: 80,
            top: 80,
            right: 120,
            bottom: 100,
        };
        popup.show(Some(&candidates), None, anchor, &ListLook::default());
        let work = unsafe { monitor_work_area(anchor) };
        with_state(popup.hwnd, |state| {
            let (layout, _) = state.rows[0].as_ref().unwrap();
            let mut metrics = DWRITE_TEXT_METRICS::default();
            unsafe { layout.GetMetrics(&mut metrics).unwrap() };
            assert_eq!(metrics.lineCount, 1);
            let (left, _, width, _) = state.last_rect.unwrap();
            assert!(left >= work.left && left + width <= work.right);
        })
        .unwrap();
    }

    #[test]
    fn visible_suggestions_shrink_after_text_is_deleted() {
        let popup = CandidateWindow::new(None).unwrap();
        let mut candidates = CandidateList {
            items: vec!["あ".repeat(28)],
            selected: 0,
            page_size: 9,
            kind: ListKind::Suggestion,
        };
        let anchor = RECT {
            left: 80,
            top: 80,
            right: 120,
            bottom: 100,
        };
        popup.show(Some(&candidates), None, anchor, &ListLook::default());
        let wide = with_state(popup.hwnd, |state| state.size_to.0).unwrap();

        candidates.items[0] = "ああ".into();
        popup.show(Some(&candidates), None, anchor, &ListLook::default());
        let narrow = with_state(popup.hwnd, |state| state.size_to.0).unwrap();
        assert!(narrow < wide, "candidate width stayed at {wide}");
    }

    #[test]
    fn bitmap_popup_draws_candidate_text_and_presents_it() {
        use windows::Win32::Graphics::Gdi::{DIBSECTION, GetObjectW, GetPixel};

        let popup = CandidateWindow::new(None).unwrap();
        let candidates = CandidateList {
            items: vec!["候補".into()],
            selected: 0,
            page_size: 9,
            kind: ListKind::Suggestion,
        };
        let anchor = RECT {
            left: 80,
            top: 80,
            right: 120,
            bottom: 100,
        };
        popup.show(Some(&candidates), None, anchor, &ListLook::default());
        with_state(popup.hwnd, |state| {
            render(popup.hwnd, state).unwrap();
            let Some((_, bitmap)) = &state.target else {
                panic!("expected a bitmap render target");
            };
            let background = unsafe { GetPixel(bitmap.dc, 0, 0) };
            assert_ne!(background, COLORREF(u32::MAX));
            let top = (state.padding() * state.scale) as i32;
            let bottom = ((state.padding() + ROW_H) * state.scale) as i32;
            assert!((top..bottom).any(|y| {
                (0..bitmap.size.width as i32).any(|x| {
                    let color = unsafe { GetPixel(bitmap.dc, x, y) };
                    color != background && color != COLORREF(u32::MAX)
                })
            }));

            state.pal.bg_alpha = 0.55;
            state.per_pixel_alpha = true;
            state.target = None;
            render(popup.hwnd, state).unwrap();
            let Some((_, bitmap)) = &state.target else {
                panic!("expected a premultiplied bitmap render target");
            };
            let mut section = DIBSECTION::default();
            unsafe {
                let size = std::mem::size_of::<DIBSECTION>();
                assert_eq!(
                    GetObjectW(
                        bitmap.bitmap.into(),
                        size as i32,
                        Some((&raw mut section).cast())
                    ),
                    size as i32
                );
                let pixels = std::slice::from_raw_parts(
                    section.dsBm.bmBits.cast::<u8>(),
                    section.dsBm.bmWidthBytes as usize * bitmap.size.height as usize,
                );
                assert_eq!(pixels[3], 140);
                assert!(
                    pixels
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .any(|pixel| pixel[3] == 255)
                );
            }
        })
        .unwrap();
    }

    #[test]
    fn candidate_weight_and_accent_defaults_match_the_old_look() {
        assert_eq!(
            dwrite_weight(CandidateFontWeight::Current),
            DWRITE_FONT_WEIGHT_NORMAL
        );
        assert_eq!(
            dwrite_weight(CandidateFontWeight::Light),
            DWRITE_FONT_WEIGHT_LIGHT
        );
        assert_eq!(
            dwrite_weight(CandidateFontWeight::Medium),
            DWRITE_FONT_WEIGHT_MEDIUM
        );
        assert_eq!(
            dwrite_weight(CandidateFontWeight::Semibold),
            DWRITE_FONT_WEIGHT_SEMI_BOLD
        );
        assert_eq!(
            dwrite_weight(CandidateFontWeight::Bold),
            DWRITE_FONT_WEIGHT_BOLD
        );

        let style = RowStyle::default();
        assert!(style.accent_bar);
        assert_eq!(style.accent_bar_width, 3.0);
        assert_eq!(style.font_weight, CandidateFontWeight::Current);
    }

    #[test]
    fn uses_installed_candidate_font_and_falls_back_when_missing() {
        unsafe {
            let factory: IDWriteFactory = DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED).unwrap();
            let family = |name| {
                let format =
                    candidate_format(&factory, name, CandidateFontWeight::Current).unwrap();
                let len = format.GetFontFamilyNameLength() as usize;
                let mut output = vec![0; len + 1];
                format.GetFontFamilyName(&mut output).unwrap();
                String::from_utf16(&output[..len]).unwrap()
            };
            assert_eq!(family("Arial"), "Arial");
            assert_eq!(family("Sweet IME nonexistent test font"), family(""));

            let bold = candidate_format(&factory, "Arial", CandidateFontWeight::Bold).unwrap();
            assert_eq!(bold.GetFontWeight(), DWRITE_FONT_WEIGHT_BOLD);
            let small = small_format(&factory, CandidateFontWeight::Current).unwrap();
            assert_eq!(small.GetFontWeight(), DWRITE_FONT_WEIGHT_SEMI_BOLD);
        }
    }

    #[test]
    fn resize_animation_interpolates_width_and_height_smoothly() {
        let start = (140.0, 80.0);
        let end = (260.0, 200.0);
        assert_eq!(interpolate_size(start, end, 0.0), start);
        let mid = interpolate_size(start, end, RESIZE_MS * 0.5);
        // ease-out cubic at t = 0.5 is 1 - 0.5^3 = 0.875.
        assert!((mid.0 - (140.0 + 120.0 * 0.875)).abs() < 1e-3);
        assert!((mid.1 - (80.0 + 120.0 * 0.875)).abs() < 1e-3);
        assert_eq!(interpolate_size(start, end, RESIZE_MS), end);
        assert_eq!(interpolate_size(start, end, RESIZE_MS * 2.0), end);

        let popup = CandidateWindow::new(None).unwrap();
        let anchor = RECT {
            left: 80,
            top: 80,
            right: 120,
            bottom: 100,
        };
        let short_list = CandidateList {
            items: vec!["あ".into()],
            selected: 0,
            page_size: 9,
            kind: ListKind::Conversion,
        };
        popup.show(Some(&short_list), None, anchor, &ListLook::default());
        // First show starts directly at target size without animating from zero.
        let initial_to = with_state(popup.hwnd, |st| {
            assert!(!st.is_resizing());
            assert_eq!(st.size_from, st.size_to);
            st.size_to
        })
        .unwrap();

        let tall_list = CandidateList {
            items: vec![
                "とても長い変換候補のテキスト".into(),
                "二つ目の候補".into(),
                "三つ目の候補".into(),
            ],
            selected: 0,
            page_size: 9,
            kind: ListKind::Conversion,
        };
        let before_resize = Instant::now();
        popup.show(Some(&tall_list), None, anchor, &ListLook::default());
        with_state(popup.hwnd, |st| {
            assert_eq!(st.size_from, initial_to);
            assert!(st.size_to.0 > initial_to.0);
            assert!(st.size_to.1 > initial_to.1);
            // Rendering in show can outlast the animation on a busy runner.
            assert!(st.size_anim_start >= before_resize);
        })
        .unwrap();
    }

    #[test]
    fn candidate_window_class_omits_legacy_drop_shadow() {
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
