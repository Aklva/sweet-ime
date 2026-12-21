//! Candidate-window-matched WinRT Gaussian blur backdrop, DWM borders, and caption sync.

use std::cell::{Cell, RefCell};
use std::mem::size_of;
use std::rc::{Rc, Weak};
use std::sync::OnceLock;

use crate::appearance::BackdropMode;
use raw_window_handle::{HasWindowHandle, RawWindowHandle};
use sweet_engine::theme::{AcrylicBlur, Rgb};
use sweet_ui::eframe;
use windows::System::{DispatcherQueue, DispatcherQueueController};
use windows::Win32::Foundation::{COLORREF, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Dwm::{
    DWM_BB_BLURREGION, DWM_BB_ENABLE, DWM_BLURBEHIND, DWM_SYSTEMBACKDROP_TYPE,
    DWM_WINDOW_CORNER_PREFERENCE, DWMSBT_NONE, DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR,
    DWMWA_EXTENDED_FRAME_BOUNDS, DWMWA_SYSTEMBACKDROP_TYPE, DWMWA_USE_IMMERSIVE_DARK_MODE,
    DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_DONOTROUND, DWMWCP_ROUND, DwmEnableBlurBehindWindow,
    DwmExtendFrameIntoClientArea, DwmGetWindowAttribute, DwmSetWindowAttribute,
};
use windows::Win32::Graphics::Gdi::{CreateRectRgn, DeleteObject};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::WinRT::{
    CreateDispatcherQueueController, DQTAT_COM_NONE, DQTYPE_THREAD_CURRENT, DispatcherQueueOptions,
};
use windows::Win32::UI::Controls::MARGINS;
use windows::Win32::UI::Shell::{DefSubclassProc, RemoveWindowSubclass, SetWindowSubclass};
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, GWLP_USERDATA, GetWindowRect, HTTRANSPARENT,
    IsIconic, IsWindowVisible, IsZoomed, MA_NOACTIVATE, RegisterClassExW, SW_HIDE, SWP_NOACTIVATE,
    SWP_NOOWNERZORDER, SWP_SHOWWINDOW, SetWindowLongPtrW, SetWindowPos, ShowWindow, WM_ACTIVATE,
    WM_DWMCOMPOSITIONCHANGED, WM_EXITSIZEMOVE, WM_MOUSEACTIVATE, WM_MOVE, WM_NCDESTROY,
    WM_NCHITTEST, WM_SHOWWINDOW, WM_SIZE, WM_WINDOWPOSCHANGED, WNDCLASSEXW, WS_EX_NOACTIVATE,
    WS_EX_TOOLWINDOW, WS_EX_TRANSPARENT, WS_POPUP,
};
use windows::core::w;
use windows_core::{BOOL, PCWSTR, Result};
// Share the effect implementation while keeping dispatcher lifetime local to each host.
#[path = "../../windows-common/blur.rs"]
mod blur;
use blur::BlurComposition;

// Distinct from single_instance::SUBCLASS_ID (1).
const BACKDROP_SUBCLASS_ID: usize = 2;
const BACKDROP_CLASS: PCWSTR = w!("SweetImeSettingsBackdrop");

thread_local! {
    static OWNED_QUEUE: RefCell<Weak<BlurQueue>> = const { RefCell::new(Weak::new()) };
}

struct BlurQueue(DispatcherQueueController);

impl BlurQueue {
    fn acquire() -> Result<Option<Rc<Self>>> {
        if let Some(queue) = OWNED_QUEUE.with(|queue| queue.borrow().upgrade()) {
            return Ok(Some(queue));
        }
        if DispatcherQueue::GetForCurrentThread().is_ok() {
            return Ok(None);
        }
        let controller = unsafe {
            CreateDispatcherQueueController(DispatcherQueueOptions {
                dwSize: size_of::<DispatcherQueueOptions>() as u32,
                threadType: DQTYPE_THREAD_CURRENT,
                apartmentType: DQTAT_COM_NONE,
            })?
        };
        let queue = Rc::new(Self(controller));
        OWNED_QUEUE.with(|owned| owned.replace(Rc::downgrade(&queue)));
        Ok(Some(queue))
    }
}

impl Drop for BlurQueue {
    fn drop(&mut self) {
        let _ = self.0.ShutdownQueueAsync();
    }
}

fn module_instance() -> HINSTANCE {
    unsafe {
        GetModuleHandleW(None)
            .map(HINSTANCE::from)
            .unwrap_or_default()
    }
}

fn register_backdrop_class() {
    static REGISTERED: OnceLock<()> = OnceLock::new();
    REGISTERED.get_or_init(|| unsafe {
        let wc = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(backdrop_proc),
            hInstance: module_instance(),
            lpszClassName: BACKDROP_CLASS,
            ..Default::default()
        };
        RegisterClassExW(&wc);
    });
}

unsafe fn reclaim_backdrop_userdata(hwnd: HWND) {
    let ptr = unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0) } as usize as *const Cell<bool>;
    if !ptr.is_null() {
        let alive = unsafe { Rc::from_raw(ptr) };
        alive.set(false);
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
                reclaim_backdrop_userdata(hwnd);
                DefWindowProcW(hwnd, msg, wparam, lparam)
            }
            WM_NCHITTEST => LRESULT(HTTRANSPARENT as isize),
            WM_MOUSEACTIVATE => LRESULT(MA_NOACTIVATE as isize),
            _ => DefWindowProcW(hwnd, msg, wparam, lparam),
        }
    })
    .unwrap_or(LRESULT(0))
}

struct BackdropWindow {
    alive: Rc<Cell<bool>>,
    hwnd: HWND,
    appearance: (bool, AcrylicBlur),
    composition: Option<BlurComposition>,
}

impl BackdropWindow {
    fn create(dark: bool, blur: AcrylicBlur) -> Result<Self> {
        register_backdrop_class();
        unsafe {
            // Keep unowned (owner = None) so SetWindowPos places it cleanly below the settings window.
            let hwnd = CreateWindowExW(
                WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE | WS_EX_TRANSPARENT,
                BACKDROP_CLASS,
                PCWSTR::null(),
                WS_POPUP,
                0,
                0,
                1,
                1,
                None,
                None,
                Some(module_instance()),
                None,
            )?;
            let alive = Rc::new(Cell::new(true));
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, Rc::into_raw(Rc::clone(&alive)) as _);
            let mut win = Self {
                alive,
                hwnd,
                appearance: (dark, blur),
                composition: None,
            };
            let dark_mode = BOOL(i32::from(dark));
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                (&raw const dark_mode).cast(),
                size_of::<BOOL>() as u32,
            );
            let corner = DWMWCP_ROUND;
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                (&raw const corner).cast(),
                size_of::<DWM_WINDOW_CORNER_PREFERENCE>() as u32,
            );
            let margins = MARGINS {
                cxLeftWidth: -1,
                cxRightWidth: -1,
                cyTopHeight: -1,
                cyBottomHeight: -1,
            };
            DwmExtendFrameIntoClientArea(hwnd, &margins)?;
            let deviation = match blur {
                AcrylicBlur::Fine => 4.0,
                AcrylicBlur::Standard => 24.0,
                AcrylicBlur::Coarse => 48.0,
            };
            win.composition = Some(blur::custom_blur(hwnd, deviation, |_, _| {})?);
            Ok(win)
        }
    }
}

impl Drop for BackdropWindow {
    fn drop(&mut self) {
        drop(self.composition.take());
        unsafe {
            if self.alive.get() {
                let _ = DestroyWindow(self.hwnd);
            }
            reclaim_backdrop_userdata(self.hwnd);
        }
    }
}

struct BackdropSync {
    backdrop_hwnd: Cell<HWND>,
}

fn sync_backdrop_bounds(main_hwnd: HWND, backdrop_hwnd: HWND) {
    if backdrop_hwnd.is_invalid() {
        return;
    }
    unsafe {
        if !IsWindowVisible(main_hwnd).as_bool() || IsIconic(main_hwnd).as_bool() {
            let _ = ShowWindow(backdrop_hwnd, SW_HIDE);
            return;
        }
        let mut rect = RECT::default();
        if DwmGetWindowAttribute(
            main_hwnd,
            DWMWA_EXTENDED_FRAME_BOUNDS,
            (&raw mut rect).cast(),
            size_of::<RECT>() as u32,
        )
        .is_err()
            && GetWindowRect(main_hwnd, &mut rect).is_err()
        {
            return;
        }
        let corner = if IsZoomed(main_hwnd).as_bool() {
            DWMWCP_DONOTROUND
        } else {
            DWMWCP_ROUND
        };
        let _ = DwmSetWindowAttribute(
            backdrop_hwnd,
            DWMWA_WINDOW_CORNER_PREFERENCE,
            (&raw const corner).cast(),
            size_of::<DWM_WINDOW_CORNER_PREFERENCE>() as u32,
        );
        // Inset by 1px so backdrop blur never bleeds past the 1px DWM window border.
        let x = rect.left + 1;
        let y = rect.top + 1;
        let w = (rect.right - rect.left - 2).max(1);
        let h = (rect.bottom - rect.top - 2).max(1);
        let _ = SetWindowPos(
            backdrop_hwnd,
            Some(main_hwnd),
            x,
            y,
            w,
            h,
            SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_NOOWNERZORDER,
        );
    }
}

unsafe extern "system" fn subclass_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
    _id: usize,
    data: usize,
) -> LRESULT {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        let state = &*(data as *const BackdropSync);
        if msg == WM_NCDESTROY {
            state.backdrop_hwnd.set(HWND::default());
            if RemoveWindowSubclass(hwnd, Some(subclass_proc), BACKDROP_SUBCLASS_ID).as_bool() {
                drop(Rc::from_raw(data as *const BackdropSync));
            }
            return DefSubclassProc(hwnd, msg, wparam, lparam);
        }
        let result = DefSubclassProc(hwnd, msg, wparam, lparam);
        if matches!(
            msg,
            WM_WINDOWPOSCHANGED
                | WM_MOVE
                | WM_SIZE
                | WM_SHOWWINDOW
                | WM_ACTIVATE
                | WM_EXITSIZEMOVE
                | WM_DWMCOMPOSITIONCHANGED
        ) {
            sync_backdrop_bounds(hwnd, state.backdrop_hwnd.get());
        }
        result
    }))
    .unwrap_or_else(|_| unsafe { DefSubclassProc(hwnd, msg, wparam, lparam) })
}

/// Manages WinRT Gaussian blur behind the transparent settings window plus DWM borders and caption colors.
pub(super) struct WindowBackdrop {
    hwnd: Option<HWND>,
    blur_queue: Option<Rc<BlurQueue>>,
    backdrop_win: Option<BackdropWindow>,
    sync_state: Option<Rc<BackdropSync>>,
    last: Option<(BackdropMode, bool, Rgb, Rgb)>,
    active: BackdropMode,
}

impl WindowBackdrop {
    /// Extracts the Win32 HWND and installs the z-order/bounds sync subclass.
    pub(super) fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let hwnd = cc.window_handle().ok().and_then(|handle| {
            let RawWindowHandle::Win32(raw) = handle.as_raw() else {
                return None;
            };
            Some(HWND(raw.hwnd.get() as *mut _))
        });
        let sync_state = hwnd.and_then(|h| {
            let state = Rc::new(BackdropSync {
                backdrop_hwnd: Cell::new(HWND::default()),
            });
            let data = Rc::into_raw(Rc::clone(&state)) as usize;
            unsafe {
                if SetWindowSubclass(h, Some(subclass_proc), BACKDROP_SUBCLASS_ID, data).as_bool() {
                    Some(state)
                } else {
                    drop(Rc::from_raw(data as *const BackdropSync));
                    None
                }
            }
        });
        Self {
            hwnd,
            blur_queue: None,
            backdrop_win: None,
            sync_state,
            last: None,
            active: BackdropMode::Opaque,
        }
    }

    /// Applies the candidate-matched blur backdrop or plain/opaque surfaces and returns the active mode.
    pub(super) fn sync(
        &mut self,
        mode: BackdropMode,
        dark: bool,
        bg: Rgb,
        border: Rgb,
    ) -> BackdropMode {
        let key = (mode, dark, bg, border);
        if self.last == Some(key) {
            return self.active;
        }
        self.last = Some(key);
        let Some(hwnd) = self.hwnd else {
            self.active = BackdropMode::Opaque;
            return self.active;
        };

        unsafe {
            let dark_val = BOOL(i32::from(dark));
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_USE_IMMERSIVE_DARK_MODE,
                (&raw const dark_val).cast(),
                size_of::<BOOL>() as u32,
            );
            let corner = DWMWCP_ROUND;
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_WINDOW_CORNER_PREFERENCE,
                (&raw const corner).cast(),
                size_of::<DWM_WINDOW_CORNER_PREFERENCE>() as u32,
            );
            let border_ref = colorref(border);
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_BORDER_COLOR,
                (&raw const border_ref).cast(),
                size_of::<COLORREF>() as u32,
            );
            let cap_ref = colorref(bg);
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_CAPTION_COLOR,
                (&raw const cap_ref).cast(),
                size_of::<COLORREF>() as u32,
            );
            let none = DWMSBT_NONE;
            let _ = DwmSetWindowAttribute(
                hwnd,
                DWMWA_SYSTEMBACKDROP_TYPE,
                (&raw const none).cast(),
                size_of::<DWM_SYSTEMBACKDROP_TYPE>() as u32,
            );
            let zero = MARGINS::default();
            let _ = DwmExtendFrameIntoClientArea(hwnd, &zero);
        }

        match mode {
            BackdropMode::CustomBlur(blur) => {
                set_window_blur_transparent(hwnd, true);
                if self.blur_queue.is_none()
                    && let Ok(Some(queue)) = BlurQueue::acquire()
                {
                    self.blur_queue = Some(queue);
                }
                let need_new = self
                    .backdrop_win
                    .as_ref()
                    .is_none_or(|b| b.appearance != (dark, blur));
                if need_new {
                    self.clear_backdrop_window();
                    if let Ok(win) = BackdropWindow::create(dark, blur) {
                        if let Some(state) = &self.sync_state {
                            state.backdrop_hwnd.set(win.hwnd);
                        }
                        self.backdrop_win = Some(win);
                    }
                }
                if let Some(win) = &self.backdrop_win {
                    sync_backdrop_bounds(hwnd, win.hwnd);
                    self.active = BackdropMode::CustomBlur(blur);
                } else {
                    self.active = BackdropMode::PlainTransparent;
                }
            }
            BackdropMode::PlainTransparent => {
                self.clear_backdrop_window();
                set_window_blur_transparent(hwnd, true);
                self.active = BackdropMode::PlainTransparent;
            }
            BackdropMode::Opaque => {
                self.clear_backdrop_window();
                set_window_blur_transparent(hwnd, false);
                self.active = BackdropMode::Opaque;
            }
        }
        self.active
    }

    fn clear_backdrop_window(&mut self) {
        if let Some(state) = &self.sync_state {
            state.backdrop_hwnd.set(HWND::default());
        }
        self.backdrop_win = None;
    }
}

impl Drop for WindowBackdrop {
    fn drop(&mut self) {
        self.clear_backdrop_window();
        if let (Some(hwnd), Some(state)) = (self.hwnd, self.sync_state.take()) {
            state.backdrop_hwnd.set(HWND::default());
            unsafe {
                if RemoveWindowSubclass(hwnd, Some(subclass_proc), BACKDROP_SUBCLASS_ID).as_bool() {
                    drop(Rc::from_raw(Rc::as_ptr(&state)));
                }
            }
        }
    }
}

fn set_window_blur_transparent(hwnd: HWND, enable: bool) {
    unsafe {
        if enable {
            let region = CreateRectRgn(0, 0, -1, -1);
            let bb = DWM_BLURBEHIND {
                dwFlags: DWM_BB_ENABLE | DWM_BB_BLURREGION,
                fEnable: BOOL(1),
                hRgnBlur: region,
                fTransitionOnMaximized: BOOL(0),
            };
            let _ = DwmEnableBlurBehindWindow(hwnd, &bb);
            if !region.is_invalid() {
                let _ = DeleteObject(region.into());
            }
        } else {
            let bb = DWM_BLURBEHIND {
                dwFlags: DWM_BB_ENABLE,
                fEnable: BOOL(0),
                ..Default::default()
            };
            let _ = DwmEnableBlurBehindWindow(hwnd, &bb);
        }
    }
}

fn colorref(c: Rgb) -> COLORREF {
    COLORREF(u32::from(c.0) | (u32::from(c.1) << 8) | (u32::from(c.2) << 16))
}
