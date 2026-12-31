//! Input mode indicator: a language bar button registered as
//! `GUID_LBI_INPUTMODE`, which Windows shows in the taskbar ("あ" / "英" / "A").
//! Left-clicking toggles the IME on and off; right-clicking opens the menu.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, POINT, RECT};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D_RECT_F, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1_DRAW_TEXT_OPTIONS_NONE, D2D1_ELLIPSE, D2D1_FACTORY_TYPE_SINGLE_THREADED,
    D2D1_RENDER_TARGET_PROPERTIES, D2D1_RENDER_TARGET_TYPE_SOFTWARE, D2D1_ROUNDED_RECT,
    D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE, D2D1CreateFactory, ID2D1Factory, ID2D1RenderTarget,
};
use windows::Win32::Graphics::DirectWrite::{
    DWRITE_FACTORY_TYPE_SHARED, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_PARAGRAPH_ALIGNMENT_CENTER,
    DWRITE_TEXT_ALIGNMENT_CENTER, DWriteCreateFactory, IDWriteFactory,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::Graphics::Gdi::{
    ANTIALIASED_QUALITY, BI_RGB, BITMAPINFO, BITMAPINFOHEADER, CLIP_DEFAULT_PRECIS, CreateBitmap,
    CreateCompatibleDC, CreateDIBSection, CreateFontW, DEFAULT_CHARSET, DIB_RGB_COLORS, DT_CENTER,
    DT_SINGLELINE, DT_VCENTER, DeleteDC, DeleteObject, DrawTextW, FW_BOLD, GdiFlush, HBITMAP, HDC,
    HGDIOBJ, OUT_DEFAULT_PRECIS, SelectObject, SetBkMode, SetTextColor, TRANSPARENT,
};
use windows::Win32::Graphics::Imaging::{
    CLSID_WICImagingFactory, GUID_WICPixelFormat32bppPBGRA, IWICImagingFactory,
    WICBitmapDitherTypeNone, WICBitmapInterpolationModeHighQualityCubic,
    WICBitmapPaletteTypeCustom, WICDecodeMetadataCacheOnDemand,
};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::UI::HiDpi::{GetDpiForSystem, GetSystemMetricsForDpi};
use windows::Win32::UI::TextServices::{
    GUID_LBI_INPUTMODE, ITfLangBarItem, ITfLangBarItem_Impl, ITfLangBarItemButton,
    ITfLangBarItemButton_Impl, ITfLangBarItemSink, ITfMenu, ITfSource, ITfSource_Impl,
    TF_LANGBARITEMINFO, TF_LBI_CLK_LEFT, TF_LBI_CLK_RIGHT, TF_LBI_ICON, TF_LBI_STYLE_BTN_BUTTON,
    TF_LBI_STYLE_SHOWNINTRAY, TF_LBI_TEXT, TF_LBI_TOOLTIP, TF_LBMENUF_CHECKED,
    TF_LBMENUF_RADIOCHECKED, TF_LBMENUF_SEPARATOR, TfLBIClick,
};
use windows::Win32::UI::WindowsAndMessaging::{CreateIconIndirect, HICON, ICONINFO, SM_CXSMICON};
use windows_core::{BSTR, GUID, IUnknown, Interface, Ref, Result, implement, w};
use windows_numerics::Vector2;

use sweet_engine::ModeIconStyle;
use sweet_engine::paths::{IconFile, MAX_ICON_SIDE};

use crate::CLSID_SWEET_IME;
use crate::candidate_window::{create_text_format, rgb, wide};
use crate::pixels::PRIVATE_RED;

const SINK_COOKIE: u32 = 0x5357_4545;
// olectl.h
const CONNECT_E_NOCONNECTION: windows_core::HRESULT = windows_core::HRESULT(0x8004_0200_u32 as i32);
const CONNECT_E_CANNOTCONNECT: windows_core::HRESULT =
    windows_core::HRESULT(0x8004_0202_u32 as i32);

/// Menu commands shared by the popup menu and `ITfMenu`.
pub const MENU_ROMAN: u32 = 1;
pub const MENU_DIRECT: u32 = 2;
pub const MENU_PRIVATE: u32 = 3;
pub const MENU_SETTINGS: u32 = 4;
pub const MENU_ABOUT: u32 = 5;

/// Events delivered from the taskbar language bar item.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ButtonEvent {
    LeftClick,
    RightClick(POINT),
    Menu(u32),
}

struct MenuEntry {
    id: u32,
    label: &'static str,
    flags: u32,
}

/// The taskbar menu: input modes as a radio pair, the private-mode switch,
/// then the settings app. `open` is the IME on/off state.
fn menu_entries(open: bool, private: bool) -> [MenuEntry; 7] {
    let radio = |checked: bool| if checked { TF_LBMENUF_RADIOCHECKED } else { 0 };
    let check = |checked: bool| if checked { TF_LBMENUF_CHECKED } else { 0 };
    [
        MenuEntry {
            id: MENU_ROMAN,
            label: "ローマ字",
            flags: radio(open),
        },
        MenuEntry {
            id: MENU_DIRECT,
            label: "直接入力",
            flags: radio(!open),
        },
        MenuEntry {
            id: 0,
            label: "",
            flags: TF_LBMENUF_SEPARATOR,
        },
        MenuEntry {
            id: MENU_PRIVATE,
            label: "プライベートモード",
            flags: check(private),
        },
        MenuEntry {
            id: 0,
            label: "",
            flags: TF_LBMENUF_SEPARATOR,
        },
        MenuEntry {
            id: MENU_SETTINGS,
            label: "設定",
            flags: 0,
        },
        MenuEntry {
            id: MENU_ABOUT,
            label: "Sweet IME について",
            flags: 0,
        },
    ]
}

type ButtonHandler = Box<dyn Fn(ButtonEvent)>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputMode {
    Off,
    Kana,
    Alphabet,
}

impl InputMode {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Off => "A",
            Self::Kana => "あ",
            Self::Alphabet => "英",
        }
    }
}

#[implement(ITfLangBarItemButton, ITfLangBarItem, ITfSource, Agile = false)]
pub struct ModeButton {
    mode: Cell<InputMode>,
    private: Cell<bool>,
    icon_style: Cell<ModeIconStyle>,
    /// Private mode applies only to this process because saving it failed.
    private_local: Cell<bool>,
    detached: Cell<bool>,
    next_cookie: Cell<u32>,
    sinks: RefCell<Vec<(u32, ITfLangBarItemSink)>>,
    on_event: RefCell<Option<ButtonHandler>>,
}

// SAFETY: `ModeButton` is owned by the STA TSF text service
// (`ThreadingModel = Apartment`) and only accessed on its apartment thread.
unsafe impl Send for ModeButton {}
unsafe impl Sync for ModeButton {}

impl ModeButton {
    pub(crate) fn new(
        mode: InputMode,
        private: bool,
        icon_style: ModeIconStyle,
        on_event: impl Fn(ButtonEvent) + 'static,
    ) -> Self {
        Self {
            mode: Cell::new(mode),
            private: Cell::new(private),
            icon_style: Cell::new(icon_style),
            private_local: Cell::new(false),
            detached: Cell::new(false),
            next_cookie: Cell::new(SINK_COOKIE),
            sinks: RefCell::new(Vec::new()),
            on_event: RefCell::new(Some(Box::new(on_event))),
        }
    }

    /// Updates the shown mode and notifies the language bar.
    pub fn set_mode(&self, mode: InputMode) {
        if self.mode.replace(mode) == mode {
            return;
        }
        self.notify();
    }

    /// Updates the private-mode marker and notifies the language bar.
    pub fn set_private(&self, private: bool) {
        self.private_local.set(false);
        if self.private.replace(private) == private {
            return;
        }
        self.notify();
    }

    /// Redraws the icon in `style`. Called whenever the settings change,
    /// because the user's own images may have changed with them.
    pub fn set_icon_style(&self, style: ModeIconStyle) {
        self.icon_style.set(style);
        self.notify();
    }

    /// Shows that private mode is on only in this application because the
    /// setting could not be saved.
    pub fn set_private_local_only(&self) {
        self.private_local.set(true);
        if !self.private.replace(true) {
            self.notify();
        }
    }

    fn notify(&self) {
        let sinks: Vec<_> = match self.sinks.try_borrow() {
            Ok(s) => s.iter().map(|(_, s)| s.clone()).collect(),
            Err(_) => return,
        };
        for sink in sinks {
            unsafe {
                let _ = sink.OnUpdate(TF_LBI_ICON | TF_LBI_TEXT | TF_LBI_TOOLTIP);
            }
        }
    }

    /// Drops the event handler (it references the text service).
    pub fn detach(&self) {
        self.detached.set(true);
        if let Ok(mut f) = self.on_event.try_borrow_mut() {
            f.take();
        }
        if let Ok(mut s) = self.sinks.try_borrow_mut() {
            s.clear();
        }
    }

    fn dispatch(&self, event: ButtonEvent) {
        if self.detached.get() {
            return;
        }
        // Take the handler out across the call: left-click re-enters set_mode,
        // and right-click runs the popup menu's modal message loop.
        let f = self.on_event.borrow_mut().take();
        if let Some(f) = f {
            f(event);
            if !self.detached.get() {
                let mut slot = self.on_event.borrow_mut();
                if slot.is_none() {
                    *slot = Some(f);
                }
            }
        }
    }
}

impl ITfLangBarItem_Impl for ModeButton_Impl {
    fn GetInfo(&self, pinfo: *mut TF_LANGBARITEMINFO) -> Result<()> {
        crate::guard(|| {
            if pinfo.is_null() {
                return Err(E_INVALIDARG.into());
            }
            let mut desc = [0u16; 32];
            for (d, s) in desc.iter_mut().zip("Sweet IME input mode".encode_utf16()) {
                *d = s;
            }
            unsafe {
                *pinfo = TF_LANGBARITEMINFO {
                    clsidService: CLSID_SWEET_IME,
                    guidItem: GUID_LBI_INPUTMODE,
                    // Windows 8/10/11 Input Indicator requires TF_LBI_STYLE_BTN_BUTTON
                    // on GUID_LBI_INPUTMODE and delivers right-clicks via OnClick.
                    dwStyle: TF_LBI_STYLE_BTN_BUTTON | TF_LBI_STYLE_SHOWNINTRAY,
                    ulSort: 0,
                    szDescription: desc,
                };
            }
            Ok(())
        })
    }

    fn GetStatus(&self) -> Result<u32> {
        crate::guard(|| Ok(0))
    }

    fn Show(&self, _fshow: windows_core::BOOL) -> Result<()> {
        crate::guard(|| Ok(()))
    }

    fn GetTooltipString(&self) -> Result<BSTR> {
        crate::guard(|| {
            let mut text = match self.mode.get() {
                InputMode::Kana => "ひらがな (Sweet IME)",
                InputMode::Alphabet => "英数字 (Sweet IME)",
                InputMode::Off => "IME オフ (Sweet IME)",
            }
            .to_string();
            if self.private.get() {
                text.push_str(if self.private_local.get() {
                    "・プライベートモード（設定を保存できず、このアプリだけで有効）"
                } else {
                    "・プライベートモード"
                });
            }
            text.push_str("・左クリックで切替・右クリックでメニュー");
            Ok(BSTR::from(text))
        })
    }
}

impl ITfLangBarItemButton_Impl for ModeButton_Impl {
    fn OnClick(&self, click: TfLBIClick, pt: &POINT, _area: *const RECT) -> Result<()> {
        crate::guard(|| {
            if click == TF_LBI_CLK_LEFT {
                self.dispatch(ButtonEvent::LeftClick);
            } else if click == TF_LBI_CLK_RIGHT {
                self.dispatch(ButtonEvent::RightClick(*pt));
            }
            Ok(())
        })
    }

    fn InitMenu(&self, pmenu: Ref<ITfMenu>) -> Result<()> {
        crate::guard(|| {
            let menu = pmenu.ok()?;
            for entry in menu_entries(self.mode.get() != InputMode::Off, self.private.get()) {
                let text: Vec<u16> = entry.label.encode_utf16().collect();
                unsafe {
                    menu.AddMenuItem(
                        entry.id,
                        entry.flags,
                        HBITMAP::default(),
                        HBITMAP::default(),
                        &text,
                        std::ptr::null_mut(),
                    )?;
                }
            }
            Ok(())
        })
    }

    fn OnMenuSelect(&self, wid: u32) -> Result<()> {
        crate::guard(|| {
            self.dispatch(ButtonEvent::Menu(wid));
            Ok(())
        })
    }

    fn GetIcon(&self) -> Result<HICON> {
        // The caller owns (and destroys) the returned icon.
        crate::guard(|| {
            let style = self.icon_style.get();
            let mode = self.mode.get();
            make_icon(
                mode.label(),
                mode != InputMode::Off,
                self.private.get(),
                style,
                |size| {
                    if sweet_core_client::is_elevated() {
                        return None;
                    }
                    let file = match mode {
                        InputMode::Kana => IconFile::ModeOn,
                        InputMode::Off => IconFile::ModeOff,
                        InputMode::Alphabet => return None,
                    };
                    scaled_icon_file(file, size)
                },
            )
        })
    }

    fn GetText(&self) -> Result<BSTR> {
        crate::guard(|| Ok(BSTR::from(self.mode.get().label())))
    }
}

impl ITfSource_Impl for ModeButton_Impl {
    fn AdviseSink(&self, riid: *const GUID, punk: Ref<IUnknown>) -> Result<u32> {
        crate::guard(|| {
            if riid.is_null() || unsafe { *riid } != ITfLangBarItemSink::IID {
                return Err(CONNECT_E_CANNOTCONNECT.into());
            }
            let sink: ITfLangBarItemSink = punk.ok()?.cast()?;
            let mut cookie = self.next_cookie.get();
            let mut sinks = self
                .sinks
                .try_borrow_mut()
                .map_err(|_| windows_core::Error::from(CONNECT_E_CANNOTCONNECT))?;
            while cookie == 0 || sinks.iter().any(|(c, _)| *c == cookie) {
                cookie = cookie.wrapping_add(1);
            }
            self.next_cookie.set(cookie.wrapping_add(1));
            sinks.push((cookie, sink));
            Ok(cookie)
        })
    }

    fn UnadviseSink(&self, cookie: u32) -> Result<()> {
        crate::guard(|| {
            let Ok(mut sinks) = self.sinks.try_borrow_mut() else {
                return Err(CONNECT_E_NOCONNECTION.into());
            };
            let Some(pos) = sinks.iter().position(|(c, _)| *c == cookie) else {
                return Err(CONNECT_E_NOCONNECTION.into());
            };
            sinks.remove(pos);
            Ok(())
        })
    }
}

/// Whether the taskbar uses the light theme (dark glyph needed).
fn light_taskbar() -> bool {
    crate::candidate_window::read_dword(
        w!("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize"),
        w!("SystemUsesLightTheme"),
    )
    .is_some_and(|v| v != 0)
}

/// What `render_icon_d2d` draws behind the glyph.
#[derive(Clone, Copy, PartialEq)]
enum IconShape {
    /// No background: the glyph in the taskbar's text colour.
    None,
    RoundedSquare,
    Circle,
}

fn render_icon_d2d(
    dc: HDC,
    size: i32,
    text: &str,
    light: bool,
    private: bool,
    shape: IconShape,
    on: bool,
) -> Result<()> {
    let d2d: ID2D1Factory = unsafe { D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, None) }?;
    let dwrite: IDWriteFactory = unsafe { DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED) }?;
    // On a shape the glyph is smaller so it stays inside it.
    let glyph_scale = match (shape, text == "A") {
        (IconShape::None, true) => 0.94,
        (IconShape::None, false) => 0.90,
        (IconShape::RoundedSquare, _) => ModeIconStyle::BADGE_GLYPH_SCALE,
        (IconShape::Circle, _) => ModeIconStyle::CIRCLE_GLYPH_SCALE,
    };
    let font_size = size as f32 * glyph_scale;
    let format = create_text_format(&dwrite, "", font_size, DWRITE_FONT_WEIGHT_SEMI_BOLD)?;
    unsafe {
        format.SetTextAlignment(DWRITE_TEXT_ALIGNMENT_CENTER)?;
        format.SetParagraphAlignment(DWRITE_PARAGRAPH_ALIGNMENT_CENTER)?;
    }
    let side = size as f32;
    let layout = unsafe { dwrite.CreateTextLayout(&wide(text), &format, side, side)? };
    let props = D2D1_RENDER_TARGET_PROPERTIES {
        r#type: D2D1_RENDER_TARGET_TYPE_SOFTWARE,
        pixelFormat: D2D1_PIXEL_FORMAT {
            format: DXGI_FORMAT_B8G8R8A8_UNORM,
            alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED,
        },
        dpiX: 96.0,
        dpiY: 96.0,
        ..Default::default()
    };
    let target = unsafe { d2d.CreateDCRenderTarget(&props)? };
    let rc = RECT {
        left: 0,
        top: 0,
        right: size,
        bottom: size,
    };
    unsafe { target.BindDC(dc, &rc)? };
    let rt: ID2D1RenderTarget = target.cast()?;
    let fg = if shape != IconShape::None || !light {
        rgb(255, 255, 255, 1.0)
    } else {
        rgb(24, 24, 24, 1.0)
    };
    let (fr, fg_g, fb) = ModeIconStyle::shape_rgb(on);
    let fill = rgb(fr, fg_g, fb, 1.0);
    let halo_col = if light {
        rgb(255, 255, 255, 0.78)
    } else {
        rgb(20, 20, 20, 0.80)
    };
    let red_col = rgb(
        PRIVATE_RED.0 as u8,
        PRIVATE_RED.1 as u8,
        PRIVATE_RED.2 as u8,
        1.0,
    );
    unsafe {
        rt.SetDpi(96.0, 96.0);
        rt.SetTextAntialiasMode(D2D1_TEXT_ANTIALIAS_MODE_GRAYSCALE);
        let fg_brush = rt.CreateSolidColorBrush(&fg, None)?;
        let fill_brush = if shape == IconShape::None {
            None
        } else {
            Some(rt.CreateSolidColorBrush(&fill, None)?)
        };
        let private_brushes = if private {
            Some((
                rt.CreateSolidColorBrush(&halo_col, None)?,
                rt.CreateSolidColorBrush(&red_col, None)?,
            ))
        } else {
            None
        };
        rt.BeginDraw();
        rt.Clear(Some(&D2D1_COLOR_F {
            r: 0.0,
            g: 0.0,
            b: 0.0,
            a: 0.0,
        }));
        if let Some(fill_brush) = &fill_brush {
            let inset = 0.5;
            if shape == IconShape::Circle {
                rt.FillEllipse(
                    &D2D1_ELLIPSE {
                        point: Vector2 {
                            x: side / 2.0,
                            y: side / 2.0,
                        },
                        radiusX: side / 2.0 - inset,
                        radiusY: side / 2.0 - inset,
                    },
                    fill_brush,
                );
            } else {
                rt.FillRoundedRectangle(
                    &D2D1_ROUNDED_RECT {
                        rect: D2D_RECT_F {
                            left: inset,
                            top: inset,
                            right: side - inset,
                            bottom: side - inset,
                        },
                        radiusX: side * ModeIconStyle::BADGE_RADIUS,
                        radiusY: side * ModeIconStyle::BADGE_RADIUS,
                    },
                    fill_brush,
                );
            }
        }
        rt.DrawTextLayout(
            Vector2 {
                x: 0.0,
                y: -side * 0.03,
            },
            &layout,
            &fg_brush,
            D2D1_DRAW_TEXT_OPTIONS_NONE,
        );
        if let Some((halo_brush, red_brush)) = private_brushes {
            let radius = (side * 0.165).max(2.2);
            let center = Vector2 {
                x: side - radius - 0.5,
                y: side - radius - 0.5,
            };
            rt.FillEllipse(
                &D2D1_ELLIPSE {
                    point: center,
                    radiusX: radius + 0.8,
                    radiusY: radius + 0.8,
                },
                &halo_brush,
            );
            rt.FillEllipse(
                &D2D1_ELLIPSE {
                    point: center,
                    radiusX: radius,
                    radiusY: radius,
                },
                &red_brush,
            );
        }
        rt.EndDraw(None, None)
    }
}

unsafe fn draw_icon_gdi(
    dc: HDC,
    bits: *mut std::ffi::c_void,
    size: i32,
    text: &str,
    light: bool,
    private: bool,
) {
    unsafe {
        // GDI text has no alpha: draw white on black and use coverage as premultiplied alpha.
        let font = CreateFontW(
            -(size * 15 / 16),
            0,
            0,
            0,
            FW_BOLD.0 as i32,
            0,
            0,
            0,
            DEFAULT_CHARSET,
            OUT_DEFAULT_PRECIS,
            CLIP_DEFAULT_PRECIS,
            ANTIALIASED_QUALITY,
            0,
            w!("Yu Gothic UI"),
        );
        let old_font = SelectObject(dc, HGDIOBJ(font.0));
        SetBkMode(dc, TRANSPARENT);
        SetTextColor(dc, windows::Win32::Foundation::COLORREF(0xFF_FF_FF));
        let mut rc = RECT {
            left: 0,
            top: 0,
            right: size,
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
        let px = std::slice::from_raw_parts_mut(bits as *mut u32, (size * size) as usize);
        for p in px.iter_mut() {
            let r = (*p >> 16) & 0xFF;
            let g = (*p >> 8) & 0xFF;
            let b = *p & 0xFF;
            let a = r.max(g).max(b);
            let ch = if light { 0 } else { a };
            *p = (a << 24) | (ch << 16) | (ch << 8) | ch;
        }
        if private {
            let radius = (size as f32 * 0.165).max(2.2);
            let center = (size as f32 - radius - 0.5, size as f32 - radius - 0.5);
            crate::pixels::paint_private_dot(px, size, size, center, radius, true);
        }
        SelectObject(dc, old_font);
        let _ = DeleteObject(HGDIOBJ(font.0));
    }
}

/// Decodes the PNG `png` with WIC and draws it, scaled to fit and centred,
/// into the `size` x `size` premultiplied BGRA pixels `px`.
fn draw_png(px: &mut [u32], size: i32, png: &[u8]) -> Result<()> {
    let side = size as u32;
    unsafe {
        let factory: IWICImagingFactory =
            CoCreateInstance(&CLSID_WICImagingFactory, None, CLSCTX_INPROC_SERVER)?;
        let stream = factory.CreateStream()?;
        stream.InitializeFromMemory(png)?;
        let decoder = factory.CreateDecoderFromStream(
            &stream,
            std::ptr::null(),
            WICDecodeMetadataCacheOnDemand,
        )?;
        let frame = decoder.GetFrame(0)?;
        let (mut w, mut h) = (0u32, 0u32);
        frame.GetSize(&mut w, &mut h)?;
        if w == 0 || h == 0 || w > MAX_ICON_SIDE || h > MAX_ICON_SIDE {
            return Err(E_INVALIDARG.into());
        }
        let scale = f64::from(side) / f64::from(w.max(h));
        let dw = ((f64::from(w) * scale).round() as u32).clamp(1, side);
        let dh = ((f64::from(h) * scale).round() as u32).clamp(1, side);
        let scaler = factory.CreateBitmapScaler()?;
        scaler.Initialize(&frame, dw, dh, WICBitmapInterpolationModeHighQualityCubic)?;
        let converter = factory.CreateFormatConverter()?;
        converter.Initialize(
            &scaler,
            &GUID_WICPixelFormat32bppPBGRA,
            WICBitmapDitherTypeNone,
            None,
            0.0,
            WICBitmapPaletteTypeCustom,
        )?;
        let mut image = vec![0u8; (dw * dh * 4) as usize];
        converter.CopyPixels(std::ptr::null(), dw * 4, &mut image)?;
        let (ox, oy) = ((side - dw) / 2, (side - dh) / 2);
        for y in 0..dh {
            for x in 0..dw {
                let i = ((y * dw + x) * 4) as usize;
                let p = u32::from_le_bytes([image[i], image[i + 1], image[i + 2], image[i + 3]]);
                px[((oy + y) * side + ox + x) as usize] = p;
            }
        }
    }
    Ok(())
}

/// Decodes `png` and scales it to fit a `size` x `size` icon.
fn scale_png(png: &[u8], size: i32) -> Option<Rc<[u32]>> {
    let mut px = vec![0u32; (size * size) as usize];
    draw_png(&mut px, size, png).ok()?;
    Some(px.into())
}

/// The user's image for one mode, scaled to the icon size.
struct ScaledIcon {
    file: IconFile,
    size: i32,
    stamp: (std::time::SystemTime, u64),
    pixels: Option<Rc<[u32]>>,
}

thread_local! {
    static SCALED_ICONS: RefCell<Vec<ScaledIcon>> = const { RefCell::new(Vec::new()) };
}

/// `file` scaled to `size`, decoded again only after the file changes:
/// the taskbar asks for the icon on every あ/A switch.
fn scaled_icon_file(file: IconFile, size: i32) -> Option<Rc<[u32]>> {
    let stamp = sweet_engine::paths::icon_file_stamp(file)?;
    SCALED_ICONS.with_borrow_mut(|cache| {
        if let Some(hit) = cache
            .iter()
            .find(|c| c.file == file && c.size == size && c.stamp == stamp)
        {
            return hit.pixels.clone();
        }
        let pixels =
            sweet_engine::paths::load_icon_file(file).and_then(|png| scale_png(&png, size));
        cache.retain(|c| c.file != file);
        cache.push(ScaledIcon {
            file,
            size,
            stamp,
            pixels: pixels.clone(),
        });
        pixels
    })
}

/// Renders the input mode icon into a small-icon-sized HICON with
/// premultiplied alpha. `custom` gives the user's image for this mode,
/// scaled to the icon size it is called with.
fn make_icon(
    text: &str,
    on: bool,
    private: bool,
    style: ModeIconStyle,
    custom: impl FnOnce(i32) -> Option<Rc<[u32]>>,
) -> Result<HICON> {
    let dpi = unsafe { GetDpiForSystem() }.max(96);
    let size = unsafe { GetSystemMetricsForDpi(SM_CXSMICON, dpi) }.max(16);
    let light = light_taskbar();
    unsafe {
        let dc = CreateCompatibleDC(None);
        if dc.is_invalid() {
            return Err(E_FAIL.into());
        }
        let bmi = BITMAPINFO {
            bmiHeader: BITMAPINFOHEADER {
                biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: size,
                biHeight: -size, // top-down
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
        let color = match CreateDIBSection(Some(dc), &bmi, DIB_RGB_COLORS, &mut bits, None, 0) {
            Ok(bmp) => bmp,
            Err(e) => {
                let _ = DeleteDC(dc);
                return Err(e);
            }
        };
        if bits.is_null() {
            let _ = DeleteObject(HGDIOBJ(color.0));
            let _ = DeleteDC(dc);
            return Err(E_FAIL.into());
        }
        let old_bmp = SelectObject(dc, HGDIOBJ(color.0));
        let px = std::slice::from_raw_parts_mut(bits as *mut u32, (size * size) as usize);
        // The user's image, or the built-in look when it is missing or broken.
        let image = (style == ModeIconStyle::Custom)
            .then(|| custom(size))
            .flatten()
            .filter(|image| image.len() == px.len());
        if let Some(image) = image {
            px.copy_from_slice(&image);
            if private {
                let radius = (size as f32 * 0.165).max(2.2);
                let center = (size as f32 - radius - 0.5, size as f32 - radius - 0.5);
                crate::pixels::paint_private_dot(px, size, size, center, radius, true);
            }
        } else {
            let shape = match style {
                ModeIconStyle::Badge => IconShape::RoundedSquare,
                ModeIconStyle::Circle => IconShape::Circle,
                ModeIconStyle::Current | ModeIconStyle::Custom => IconShape::None,
            };
            if render_icon_d2d(dc, size, text, light, private, shape, on).is_err() {
                px.fill(0);
                draw_icon_gdi(dc, bits, size, text, light, private);
            }
        }
        let _ = GdiFlush();
        SelectObject(dc, old_bmp);
        let _ = DeleteDC(dc);
        let stride = (size as usize).div_ceil(16) * 2;
        let mask_bits = vec![0u8; stride * size as usize];
        let mask = CreateBitmap(size, size, 1, 1, Some(mask_bits.as_ptr().cast()));
        if mask.is_invalid() {
            let _ = DeleteObject(HGDIOBJ(color.0));
            return Err(E_FAIL.into());
        }
        let info = ICONINFO {
            fIcon: true.into(),
            xHotspot: 0,
            yHotspot: 0,
            hbmMask: mask,
            hbmColor: color,
        };
        let icon = CreateIconIndirect(&info);
        let _ = DeleteObject(HGDIOBJ(mask.0));
        let _ = DeleteObject(HGDIOBJ(color.0));
        icon
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;
    use windows::Win32::Graphics::Gdi::GetDIBits;
    use windows::Win32::UI::TextServices::{
        ITfLangBarItemSink_Impl, ITfMenu_Impl, TF_LBI_STYLE_BTN_MENU,
    };
    use windows::Win32::UI::WindowsAndMessaging::{DestroyIcon, GetIconInfo};
    use windows_core::{ComObject, OutRef, PCWSTR};

    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    #[implement(ITfLangBarItemSink)]
    struct Sink(Arc<AtomicU32>);

    impl ITfLangBarItemSink_Impl for Sink_Impl {
        fn OnUpdate(&self, flags: u32) -> Result<()> {
            self.0.fetch_or(flags, Ordering::Relaxed);
            Ok(())
        }
    }

    #[implement(ITfMenu)]
    struct RecordingMenu(Arc<Mutex<Vec<(u32, u32, String)>>>);

    impl ITfMenu_Impl for RecordingMenu_Impl {
        fn AddMenuItem(
            &self,
            uid: u32,
            dwflags: u32,
            _hbmp: HBITMAP,
            _hbmpmask: HBITMAP,
            pch: &PCWSTR,
            cch: u32,
            _ppmenu: OutRef<ITfMenu>,
        ) -> Result<()> {
            let text = if pch.is_null() || cch == 0 {
                String::new()
            } else {
                let wide = unsafe { std::slice::from_raw_parts(pch.0, cch as usize) };
                String::from_utf16_lossy(wide)
            };
            self.0.lock().unwrap().push((uid, dwflags, text));
            Ok(())
        }
    }

    #[test]
    fn init_menu_adds_the_taskbar_items() {
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let menu: ITfMenu = RecordingMenu(recorded.clone()).into();
        let obj = ComObject::new(ModeButton::new(
            InputMode::Kana,
            false,
            ModeIconStyle::Current,
            |_| {},
        ));
        let button: ITfLangBarItemButton = obj.to_interface();
        unsafe {
            button.InitMenu(&menu).unwrap();
        }
        let items = recorded.lock().unwrap();
        assert_eq!(items.len(), 7);
        assert_eq!(
            items[0],
            (MENU_ROMAN, TF_LBMENUF_RADIOCHECKED, "ローマ字".into())
        );
        assert_eq!(items[1].0, MENU_DIRECT);
        assert_eq!(items[2].1, TF_LBMENUF_SEPARATOR);
        assert_eq!(items[3], (MENU_PRIVATE, 0, "プライベートモード".into()));
        assert_eq!(items[5].2, "設定");
        assert_eq!(items[6].2, "Sweet IME について");
    }

    #[test]
    fn button_reports_mode_clicks_and_multiple_sinks() {
        let events = Rc::new(RefCell::new(Vec::new()));
        let e2 = events.clone();
        let obj = ComObject::new(ModeButton::new(
            InputMode::Kana,
            false,
            ModeIconStyle::Current,
            move |ev| e2.borrow_mut().push(ev),
        ));
        let button: ITfLangBarItemButton = obj.to_interface();
        unsafe {
            let mut info = TF_LANGBARITEMINFO::default();
            button.GetInfo(&mut info).unwrap();
            assert_eq!(info.guidItem, GUID_LBI_INPUTMODE);
            assert_eq!(info.clsidService, CLSID_SWEET_IME);
            assert_eq!(
                info.dwStyle,
                TF_LBI_STYLE_BTN_BUTTON | TF_LBI_STYLE_SHOWNINTRAY
            );
            assert_eq!(info.dwStyle & TF_LBI_STYLE_BTN_MENU, 0);
            assert_eq!(button.GetText().unwrap().display().to_string(), "あ");

            let updates1 = Arc::new(AtomicU32::new(0));
            let updates2 = Arc::new(AtomicU32::new(0));
            let sink1: ITfLangBarItemSink = Sink(updates1.clone()).into();
            let sink2: ITfLangBarItemSink = Sink(updates2.clone()).into();
            let src: ITfSource = button.cast().unwrap();
            let cookie1 = src.AdviseSink(&ITfLangBarItemSink::IID, &sink1).unwrap();
            let cookie2 = src.AdviseSink(&ITfLangBarItemSink::IID, &sink2).unwrap();
            assert_ne!(cookie1, cookie2);

            obj.set_mode(InputMode::Alphabet);
            assert_eq!(button.GetText().unwrap().display().to_string(), "英");
            assert_ne!(updates1.swap(0, Ordering::Relaxed) & TF_LBI_ICON, 0);
            obj.set_mode(InputMode::Off);
            assert_eq!(button.GetText().unwrap().display().to_string(), "A");
            assert_ne!(updates1.load(Ordering::Relaxed) & TF_LBI_ICON, 0);
            assert_ne!(updates2.load(Ordering::Relaxed) & TF_LBI_ICON, 0);

            src.UnadviseSink(cookie1).unwrap();
            updates1.store(0, Ordering::Relaxed);
            updates2.store(0, Ordering::Relaxed);
            obj.set_private(true);
            assert_eq!(updates1.load(Ordering::Relaxed), 0);
            assert_ne!(updates2.load(Ordering::Relaxed) & TF_LBI_ICON, 0);

            let pt = POINT { x: 120, y: 340 };
            button
                .OnClick(TF_LBI_CLK_LEFT, pt, &RECT::default())
                .unwrap();
            button
                .OnClick(TF_LBI_CLK_RIGHT, pt, &RECT::default())
                .unwrap();
            button.OnMenuSelect(MENU_SETTINGS).unwrap();
            assert_eq!(
                *events.borrow(),
                vec![
                    ButtonEvent::LeftClick,
                    ButtonEvent::RightClick(pt),
                    ButtonEvent::Menu(MENU_SETTINGS),
                ]
            );

            src.UnadviseSink(cookie2).unwrap();
            obj.detach();
            button
                .OnClick(TF_LBI_CLK_LEFT, pt, &RECT::default())
                .unwrap();
            button.OnMenuSelect(MENU_ABOUT).unwrap();
            assert_eq!(events.borrow().len(), 3);
        }
    }

    #[test]
    fn detach_during_dispatch_prevents_restoring_handler() {
        let slot: Rc<RefCell<Option<ComObject<ModeButton>>>> = Rc::new(RefCell::new(None));
        let slot2 = slot.clone();
        let calls = Rc::new(Cell::new(0));
        let calls2 = calls.clone();
        let obj = ComObject::new(ModeButton::new(
            InputMode::Kana,
            false,
            ModeIconStyle::Current,
            move |_| {
                calls2.set(calls2.get() + 1);
                if let Some(b) = slot2.borrow().as_ref() {
                    b.detach();
                }
            },
        ));
        *slot.borrow_mut() = Some(obj.clone());
        let button: ITfLangBarItemButton = obj.to_interface();
        unsafe {
            button
                .OnClick(TF_LBI_CLK_LEFT, POINT::default(), &RECT::default())
                .unwrap();
            button
                .OnClick(TF_LBI_CLK_LEFT, POINT::default(), &RECT::default())
                .unwrap();
        }
        assert_eq!(calls.get(), 1);
    }

    /// The premultiplied BGRA pixels of `icon` (destroyed afterwards), top-down.
    fn icon_pixels(icon: HICON) -> (i32, Vec<u32>) {
        assert!(!icon.is_invalid());
        unsafe {
            let mut info = ICONINFO::default();
            GetIconInfo(icon, &mut info).unwrap();
            let dc = CreateCompatibleDC(None);
            let mut bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    ..Default::default()
                },
                ..Default::default()
            };
            assert_ne!(
                GetDIBits(dc, info.hbmColor, 0, 0, None, &mut bmi, DIB_RGB_COLORS),
                0
            );
            let w = bmi.bmiHeader.biWidth;
            let h = bmi.bmiHeader.biHeight.abs();
            assert!(w >= 16 && w == h);
            bmi.bmiHeader.biHeight = -h;
            bmi.bmiHeader.biBitCount = 32;
            bmi.bmiHeader.biCompression = BI_RGB.0;
            let mut pixels = vec![0u32; (w * h) as usize];
            assert_ne!(
                GetDIBits(
                    dc,
                    info.hbmColor,
                    0,
                    h as u32,
                    Some(pixels.as_mut_ptr().cast()),
                    &mut bmi,
                    DIB_RGB_COLORS,
                ),
                0
            );
            let _ = DeleteDC(dc);
            let _ = DeleteObject(HGDIOBJ(info.hbmColor.0));
            let _ = DeleteObject(HGDIOBJ(info.hbmMask.0));
            let _ = DestroyIcon(icon);
            (w, pixels)
        }
    }

    fn channels(p: u32) -> (u32, u32, u32, u32) {
        (
            (p >> 24) & 0xFF,
            (p >> 16) & 0xFF,
            (p >> 8) & 0xFF,
            p & 0xFF,
        )
    }

    /// Whether the private-mode dot is drawn: its centre pixel is the
    /// opaque private red.
    fn has_red_dot(w: i32, pixels: &[u32]) -> bool {
        let radius = (w as f32 * 0.165).max(2.2);
        let c = (w as f32 - radius - 0.5) as i32;
        let (a, r, g, b) = channels(pixels[(c * w + c) as usize]);
        let near = |v: u32, want: f32| (v as f32 - want).abs() <= 3.0;
        a == 0xFF && near(r, PRIVATE_RED.0) && near(g, PRIVATE_RED.1) && near(b, PRIVATE_RED.2)
    }

    #[test]
    fn icon_renders_premultiplied_glyph_and_red_private_dot() {
        for (t, on, private) in [
            ("あ", true, false),
            ("英", true, false),
            ("A", false, false),
            ("あ", true, true),
        ] {
            let icon = super::make_icon(t, on, private, ModeIconStyle::Current, |_| None);
            let (w, pixels) = icon_pixels(icon.expect("icon"));
            assert_eq!(
                pixels[0], 0,
                "transparent background stays premultiplied zero"
            );
            assert!(
                pixels.iter().any(|&p| (p >> 24) > 0),
                "icon renders visible glyph pixels"
            );
            if private {
                assert!(
                    has_red_dot(w, &pixels),
                    "private mode icon has an opaque red dot"
                );
            }
        }
    }

    #[test]
    fn badge_and_circle_fill_a_shape_in_the_mode_colour() {
        for style in [ModeIconStyle::Badge, ModeIconStyle::Circle] {
            for (t, on) in [("あ", true), ("英", true), ("A", false)] {
                let icon = super::make_icon(t, on, false, style, |_| None);
                let (w, pixels) = icon_pixels(icon.expect("icon"));
                assert_eq!(pixels[0], 0, "{style:?}: the corner stays transparent");
                // Just inside the left edge, at mid height: the fill, not the glyph.
                let (a, r, g, b) = channels(pixels[(w / 2 * w + 2) as usize]);
                let (er, eg, eb) = ModeIconStyle::shape_rgb(on);
                assert_eq!(a, 0xFF, "{style:?} {t}: the fill is opaque");
                assert_eq!((r, g, b), (u32::from(er), u32::from(eg), u32::from(eb)));
                // The glyph is white on the fill.
                assert!(
                    pixels
                        .iter()
                        .any(|&p| channels(p) == (0xFF, 0xFF, 0xFF, 0xFF)),
                    "{style:?} {t}: the glyph is white"
                );
            }
        }
    }

    #[test]
    fn custom_icon_draws_the_image_or_falls_back_to_the_glyph() {
        use windows::Win32::System::Com::{COINIT_APARTMENTTHREADED, CoInitializeEx};
        let _ = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) };
        let png: &[u8] = include_bytes!("../../../assets/icon/sweet-ime-256.png");
        for private in [false, true] {
            let icon = super::make_icon("あ", true, private, ModeIconStyle::Custom, |size| {
                scale_png(png, size)
            });
            let (w, pixels) = icon_pixels(icon.expect("icon"));
            // The app icon is a pink tile: its middle-left is opaque pink.
            let (a, r, g, b) = channels(pixels[(w / 2 * w + w / 8) as usize]);
            assert_eq!(a, 0xFF, "the image is drawn");
            assert!(r > g && r > b, "the image keeps its colours");
            assert_eq!(has_red_dot(w, &pixels), private);
        }
        // A broken or missing image shows the current glyph instead.
        for custom in [Some(&b"not a png"[..]), None] {
            let icon = super::make_icon("A", false, false, ModeIconStyle::Custom, |size| {
                custom.and_then(|png| scale_png(png, size))
            });
            let (w, pixels) = icon_pixels(icon.expect("icon"));
            assert_eq!(pixels[0], 0);
            assert_eq!(
                pixels[(w / 2 * w + 1) as usize] >> 24,
                0,
                "no fill behind the glyph"
            );
            assert!(pixels.iter().any(|&p| (p >> 24) > 0));
        }
    }
}
