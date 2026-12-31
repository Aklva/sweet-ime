//! The TSF text input processor.

use std::cell::RefCell;
use std::time::{Duration, Instant};

use sweet_engine::keymap::{Chord, ModifierTap};
use sweet_engine::live::LiveConversionWorker;
use sweet_engine::{Keymap, Session};
use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT, WPARAM};
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, CoCreateInstance};
use windows::Win32::System::Threading::GetCurrentThreadId;
use windows::Win32::System::Variant::VARIANT;
use windows::Win32::UI::Input::KeyboardAndMouse::{GetActiveWindow, GetFocus};
use windows::Win32::UI::TextServices::{
    CLSID_TF_CategoryMgr, GUID_COMPARTMENT_EMPTYCONTEXT, GUID_COMPARTMENT_KEYBOARD_DISABLED,
    GUID_COMPARTMENT_KEYBOARD_OPENCLOSE, IEnumTfDisplayAttributeInfo, ITfCategoryMgr,
    ITfCompartmentEventSink, ITfCompartmentEventSink_Impl, ITfCompartmentMgr, ITfComposition,
    ITfCompositionSink, ITfCompositionSink_Impl, ITfContext, ITfContextView,
    ITfDisplayAttributeInfo, ITfDisplayAttributeProvider, ITfDisplayAttributeProvider_Impl,
    ITfDocumentMgr, ITfFnConfigure, ITfFnConfigure_Impl, ITfFunction, ITfFunction_Impl,
    ITfKeyEventSink, ITfKeyEventSink_Impl, ITfKeystrokeMgr, ITfLangBarItem, ITfLangBarItemMgr,
    ITfSource, ITfTextInputProcessor, ITfTextInputProcessor_Impl, ITfTextInputProcessorEx,
    ITfTextInputProcessorEx_Impl, ITfTextLayoutSink, ITfTextLayoutSink_Impl, ITfThreadFocusSink,
    ITfThreadFocusSink_Impl, ITfThreadMgr, ITfThreadMgrEventSink, ITfThreadMgrEventSink_Impl,
    ITfThreadMgrEx, TF_LC_CHANGE, TF_MOD_ALT, TF_MOD_CONTROL, TF_MOD_SHIFT, TF_PRESERVEDKEY,
    TF_TMF_IMMERSIVEMODE, TfLayoutCode,
};
use windows::Win32::UI::WindowsAndMessaging::{
    GetForegroundWindow, GetWindowThreadProcessId, IsWindow,
};
use windows_core::{BOOL, ComObject, GUID, IUnknownImpl, Interface, Ref, Result, implement};

use crate::candidate_window::{BackgroundResult, CandidateWindow};
use crate::keys::{self, Input, Toggle};
use crate::langbar::{ButtonEvent, InputMode, ModeButton};
use crate::mode_indicator::ModeIndicator;
use crate::{GUID_ATTR_CONVERTED, GUID_ATTR_FOCUSED, GUID_ATTR_INPUT, display_attr, edit};

mod document;

use document::{document_caret, gui_caret, refresh_candidates, update_document};

static LIVE: LiveConversionWorker = LiveConversionWorker::new();

#[derive(Default)]
struct FieldCache {
    /// Input scope checked for the focused context.
    field_ctx: Option<ITfContext>,
    field_kind: Option<document::FieldKind>,
    field_checked: Option<Instant>,
    /// Cached `(keyboard disabled, empty context)` state of `focus_ctx`.
    compartment_ctx: Option<ITfContext>,
    compartment_disabled: Option<bool>,
    compartment_checked: Option<Instant>,
    /// Focus generation and target for the UI Automation password fallback.
    uia_generation: u64,
    uia_eligible: bool,
    uia_hwnd: isize,
    /// Focused Win32 control checked for ES_PASSWORD / EM_GETPASSWORDCHAR.
    password_hwnd: isize,
    password_value: bool,
    password_checked: Option<Instant>,
    /// Foreground window checked for the lock screen / secure desktop.
    blocked_window: isize,
    blocked: bool,
    blocked_checked: Option<Instant>,
}

impl FieldCache {
    fn invalidate_layout(&mut self, bump_uia: bool) {
        self.field_ctx = None;
        self.field_kind = None;
        self.field_checked = None;
        self.compartment_ctx = None;
        self.compartment_disabled = None;
        self.compartment_checked = None;
        if bump_uia {
            self.uia_generation = self.uia_generation.wrapping_add(1);
        }
    }

    fn clear_focus_refresh(&mut self) {
        self.invalidate_layout(true);
        // Keep `uia_eligible`/`uia_hwnd`: the same focused context is often
        // adopted again after returning from another application.
        self.password_hwnd = 0;
        self.password_checked = None;
        self.blocked_window = 0;
        self.blocked_checked = None;
    }

    fn clear_document(&mut self) {
        self.invalidate_layout(true);
        self.uia_eligible = false;
        self.uia_hwnd = 0;
    }

    fn clear_all(&mut self) {
        self.clear_focus_refresh();
        self.clear_document();
        self.blocked = false;
    }
}

#[derive(Default)]
struct State {
    thread_mgr: Option<ITfThreadMgr>,
    tid: u32,
    focus_cookie: Option<u32>,
    thread_focused: bool,
    composition: Option<ITfComposition>,
    session: Session,
    /// The current composition started with the preview on in a public field.
    typed_input_allowed: bool,
    feedback_consent: Option<sweet_engine::alpha_feedback::Consent>,
    window: Option<CandidateWindow>,
    candidate_font: String,
    /// GUID atoms for [input, converted, focused] display attributes.
    atoms: [i32; 3],
    /// Context of the last key event (target for mouse selections).
    ctx: Option<ITfContext>,
    /// Context where `layout_sink` is currently advised.
    layout_ctx: Option<ITfContext>,
    /// Context subscription for positioning candidates after layout.
    layout_sink: Option<(ITfSource, u32)>,
    /// Taskbar input mode indicator.
    mode_button: Option<ComObject<ModeButton>>,
    /// "あ" / "英" / "A" badge near the caret.
    indicator: Option<ModeIndicator>,
    keymap: Keymap,
    modifier_tap: ModifierTap,
    modifier_context: Option<ITfContext>,
    /// Notices when the settings app saves new settings.
    settings: sweet_engine::paths::SettingsWatch,
    /// Cached open/close state while `openclose_sink` is advised.
    open_cached: Option<bool>,
    /// The per-application settings turn the IME off in this application.
    app_off: bool,
    /// Open/close compartment event sink: (compartment source, cookie).
    openclose_sink: Option<(ITfSource, u32)>,
    /// Registered preserved keys for IME mode changes.
    preserved: Vec<(GUID, TF_PRESERVEDKEY, Toggle)>,
    /// Looks taken for the composition's position since it was last found.
    relayout_tries: u32,
    /// Key translated during `OnTestKeyDown`, reused by the immediately
    /// following `OnKeyDown` to avoid calling `GetKeyboardState` + `ToUnicode` twice.
    tested_key: Option<(u32, isize, Input)>,
    /// The TSF document context that currently has focus. Chromium creates a
    /// separate document per input type and marks its password document
    /// keyboard-disabled, so a key event's context is not always enough.
    focus_ctx: Option<ITfContext>,
    /// Compartment event sinks advised on `focus_ctx`:
    /// [keyboard disabled, empty context].
    focus_sinks: [Option<(ITfSource, u32)>; 2],
    /// Thread manager event sink cookie (document focus changes).
    thread_mgr_sink: Option<u32>,
    field_cache: FieldCache,
    /// The last key gate: password/PIN and lock screen pass keys through.
    private_gate: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Gate {
    Open,
    Password,
    Blocked,
}

/// GUID of the `i`-th preserved key.
pub(crate) fn preserved_guid(i: usize) -> GUID {
    GUID::from_u128(0x7e1d3c2a_5b8f_4c1e_9a3d_2f6b8c4e1b00 + i as u128)
}

#[implement(
    ITfTextInputProcessorEx,
    ITfTextInputProcessor,
    ITfKeyEventSink,
    ITfCompositionSink,
    ITfThreadFocusSink,
    ITfThreadMgrEventSink,
    ITfTextLayoutSink,
    ITfDisplayAttributeProvider,
    ITfCompartmentEventSink,
    ITfFnConfigure,
    ITfFunction,
    Agile = false
)]
pub struct TextService {
    st: RefCell<State>,
    /// The candidate window, reachable while `st` is borrowed (layout
    /// changes can arrive during our own edit sessions).
    window_hwnd: std::cell::Cell<isize>,
    indicator_hwnd: std::cell::Cell<isize>,
}

// SAFETY: `TextService` is a TSF COM object registered with
// `ThreadingModel = Apartment` (STA) and only invoked on its owning apartment
// thread; `RefCell::try_borrow_mut` guards same-thread reentrancy.
unsafe impl Send for TextService {}
unsafe impl Sync for TextService {}

impl TextService {
    pub fn new() -> Self {
        crate::lock_module(true);
        Self {
            st: RefCell::new(State::default()),
            window_hwnd: std::cell::Cell::new(0),
            indicator_hwnd: std::cell::Cell::new(0),
        }
    }

    /// Whether the current desktop/process or the foreground window belongs to
    /// the lock screen, sign-in UI, UAC, or another secure desktop.
    fn blocked(&self) -> bool {
        if crate::lock_screen::current_process_or_desktop_blocked() {
            return true;
        }
        let hwnd = unsafe { GetForegroundWindow() };
        if !hwnd.0.is_null()
            && let Ok(st) = self.st.try_borrow()
            && st.field_cache.blocked_window == hwnd.0 as isize
            && st
                .field_cache
                .blocked_checked
                .is_some_and(|at| at.elapsed() < Duration::from_secs(2))
        {
            return st.field_cache.blocked;
        }
        let blocked = crate::lock_screen::blocked_now();
        if !hwnd.0.is_null()
            && let Ok(mut st) = self.st.try_borrow_mut()
        {
            st.field_cache.blocked_window = hwnd.0 as isize;
            st.field_cache.blocked = blocked;
            st.field_cache.blocked_checked = Some(Instant::now());
        }
        blocked
    }

    /// Whether the focused classic Edit / RichEdit control is a password box.
    fn focused_password_control(&self) -> bool {
        let Some(hwnd) = crate::password::focus_hwnd() else {
            return false;
        };
        if let Ok(st) = self.st.try_borrow()
            && st.field_cache.password_hwnd == hwnd.0 as isize
            && st
                .field_cache
                .password_checked
                .is_some_and(|at| at.elapsed() < Duration::from_secs(1))
        {
            return st.field_cache.password_value;
        }
        let value = crate::password::is_password_control(hwnd);
        if let Ok(mut st) = self.st.try_borrow_mut() {
            st.field_cache.password_hwnd = hwnd.0 as isize;
            st.field_cache.password_value = value;
            st.field_cache.password_checked = Some(Instant::now());
        }
        value
    }

    /// The input scope of the focused context. TSF only exposes it inside an
    /// edit session; the synchronous request runs on the document thread.
    fn field_kind(&self, ctx: &ITfContext) -> Option<document::FieldKind> {
        {
            let Ok(st) = self.st.try_borrow() else {
                return None;
            };
            if st.field_cache.field_ctx.as_ref() == Some(ctx)
                && st
                    .field_cache
                    .field_checked
                    .is_some_and(|at| at.elapsed() < Duration::from_millis(250))
            {
                return st.field_cache.field_kind;
            }
        }
        let tid = self.st.try_borrow().ok()?.tid;
        let result = std::rc::Rc::new(std::cell::Cell::new(None));
        let out = result.clone();
        let target = ctx.clone();
        let _ = edit::request(ctx, tid, move |ec| {
            if let Ok(kind) = document::field_kind(&target, ec) {
                out.set(Some(kind));
            }
            Ok(())
        });
        let kind = result.get();
        let Ok(mut st) = self.st.try_borrow_mut() else {
            return kind;
        };
        st.field_cache.field_ctx = Some(ctx.clone());
        st.field_cache.field_kind = kind;
        st.field_cache.field_checked = Some(Instant::now());
        kind
    }

    /// The context that the thread manager currently focuses. Chromium's
    /// password document is only visible here (the context passed with a key
    /// event may be the old one or null).
    fn focused_context(&self) -> Option<ITfContext> {
        let tm = self.st.try_borrow().ok()?.thread_mgr.clone()?;
        unsafe { tm.GetFocus().ok()?.GetTop().ok() }
    }

    /// Reads a VT_I4 context compartment. `None` means the host does not
    /// expose context compartments (as opposed to a zero value).
    fn compartment_value(ctx: &ITfContext, guid: &GUID) -> Option<i32> {
        unsafe {
            let mgr: ITfCompartmentMgr = ctx.cast().ok()?;
            let compartment = mgr.GetCompartment(guid).ok()?;
            let value = compartment.GetValue().ok()?;
            if value.is_empty() {
                return Some(0);
            }
            Some(i32::try_from(&value).unwrap_or(0))
        }
    }

    /// Whether `ctx` refuses keyboard input. Chromium sets both the
    /// keyboard-disabled and empty-context compartments on its password
    /// document, but Windows 11 UWP text fields also set the empty-context
    /// compartment while empty. Only keyboard-disabled is a password signal.
    /// A context that does not support compartments returns `None`.
    fn context_disabled(&self, ctx: &ITfContext) -> Option<bool> {
        {
            let Ok(st) = self.st.try_borrow() else {
                return None;
            };
            if st.field_cache.compartment_ctx.as_ref() == Some(ctx)
                && st
                    .field_cache
                    .compartment_checked
                    .is_some_and(|at| at.elapsed() < Duration::from_secs(1))
            {
                return st.field_cache.compartment_disabled;
            }
        }
        let disabled = match Self::compartment_value(ctx, &GUID_COMPARTMENT_KEYBOARD_DISABLED) {
            Some(disabled) => {
                let empty =
                    Self::compartment_value(ctx, &GUID_COMPARTMENT_EMPTYCONTEXT).unwrap_or(0);
                if disabled != 0 || empty != 0 {
                    crate::debug_log!("context compartments: disabled={disabled} empty={empty}");
                }
                Some(document::compartments_disable_input(disabled, empty))
            }
            None => {
                crate::debug_log!("context compartments unavailable");
                None
            }
        };
        if let Ok(mut st) = self.st.try_borrow_mut() {
            st.field_cache.compartment_ctx = Some(ctx.clone());
            st.field_cache.compartment_disabled = disabled;
            st.field_cache.compartment_checked = Some(Instant::now());
        }
        disabled
    }

    /// The UI Automation fallback, only for a cached answer tied to the
    /// current focus generation. Never runs UIA on this thread.
    fn uia_password(&self) -> bool {
        let (eligible, generation, hwnd) = {
            let Ok(st) = self.st.try_borrow() else {
                return false;
            };
            (
                st.field_cache.uia_eligible,
                st.field_cache.uia_generation,
                st.field_cache.uia_hwnd,
            )
        };
        eligible
            && hwnd != 0
            && crate::uia::is_password(generation, HWND(hwnd as *mut _), Duration::from_millis(20))
                .unwrap_or(false)
    }

    fn gate(&self, ctx: Option<&ITfContext>) -> Gate {
        // Prefer the document that actually has focus over the context the
        // key event carries: Chromium switches documents for password fields
        // and marks the focused document's context as disabled.
        let focused = self.focused_context();
        self.gate_at(focused.as_ref().or(ctx))
    }

    /// Classifies an explicitly chosen context. Focus notifications use this
    /// with the new document before `GetFocus()` has caught up.
    fn gate_at(&self, ctx: Option<&ITfContext>) -> Gate {
        if self.blocked() {
            crate::debug_log!("gate: lock screen");
            return Gate::Blocked;
        }
        if self.focused_password_control() {
            crate::debug_log!("gate: Win32 password control");
            return Gate::Password;
        }
        if let Some(ctx) = ctx {
            if self.context_disabled(ctx) == Some(true) {
                crate::debug_log!("gate: TSF context disabled or empty");
                return Gate::Password;
            }
            if self.field_kind(ctx) == Some(document::FieldKind::Password) {
                crate::debug_log!("gate: password input scope");
                return Gate::Password;
            }
        }
        if self.uia_password() {
            crate::debug_log!("gate: UIA password");
            return Gate::Password;
        }
        Gate::Open
    }

    /// Hides the candidate window and composition once when a password field
    /// or the lock screen takes focus.
    fn note_gate(&self, gate: Gate, ctx: Option<&ITfContext>) {
        let was = {
            let Ok(mut st) = self.st.try_borrow_mut() else {
                return;
            };
            let was = st.private_gate;
            st.private_gate = gate != Gate::Open;
            was
        };
        if gate != Gate::Open {
            if !was {
                crate::debug_log!("gate: sensitive field, composition stopped");
                self.leave_private(ctx);
            } else {
                crate::candidate_window::hide_hwnd(self.window_hwnd.get());
                let ind = self.indicator_hwnd.get();
                if ind != 0 {
                    crate::mode_indicator::hide_hwnd(HWND(ind as *mut _));
                }
            }
        }
    }

    fn leave_private(&self, ctx: Option<&ITfContext>) {
        let (composition, comp_ctx, tid) = {
            let Ok(mut st) = self.st.try_borrow_mut() else {
                return;
            };
            st.session.reset();
            st.session.capture_feedback = false;
            st.feedback_consent = None;
            st.typed_input_allowed = false;
            st.tested_key = None;
            st.modifier_tap = ModifierTap::default();
            st.modifier_context = None;
            (st.composition.take(), st.ctx.clone(), st.tid)
        };
        crate::candidate_window::hide_hwnd(self.window_hwnd.get());
        let ind = self.indicator_hwnd.get();
        if ind != 0 {
            crate::mode_indicator::hide_hwnd(HWND(ind as *mut _));
        }
        if let Some(composition) = composition
            // The composition belongs to the context it was started in, which
            // is not necessarily the newly focused password document.
            && let Some(ctx) = comp_ctx.as_ref().or(ctx)
        {
            // Asynchronous when the document already holds a lock (for
            // example while a focus notification is being delivered).
            let _ = edit::request_any(ctx, tid, move |ec| {
                unsafe {
                    if let Ok(range) = composition.GetRange() {
                        let _ = range.SetText(ec, 0, &[]);
                    }
                    let _ = composition.EndComposition(ec);
                }
                Ok(())
            });
        }
    }

    fn clear_field_cache(&self) {
        let Ok(mut st) = self.st.try_borrow_mut() else {
            return;
        };
        st.field_cache.clear_focus_refresh();
    }
}

impl Drop for TextService {
    fn drop(&mut self) {
        crate::lock_module(false);
    }
}

impl TextService_Impl {
    fn ensure_layout_sink(&self, ctx: &ITfContext) {
        let previous = {
            let Ok(mut st) = self.st.try_borrow_mut() else {
                return;
            };
            if st.layout_ctx.as_ref() == Some(ctx) {
                return;
            }
            st.layout_ctx = Some(ctx.clone());
            st.layout_sink.take()
        };
        unsafe {
            if let Some((source, cookie)) = previous {
                let _ = source.UnadviseSink(cookie);
            }
            if let Ok(source) = ctx.cast::<ITfSource>() {
                let sink: ITfTextLayoutSink = self.to_interface();
                if let Ok(cookie) = source.AdviseSink(&ITfTextLayoutSink::IID, &sink) {
                    if let Ok(mut st) = self.st.try_borrow_mut()
                        && st.layout_ctx.as_ref() == Some(ctx)
                    {
                        st.layout_sink = Some((source, cookie));
                        return;
                    }
                    let _ = source.UnadviseSink(cookie);
                }
            }
        }
    }

    fn track_context(&self, ctx: &ITfContext) {
        {
            let Ok(mut st) = self.st.try_borrow_mut() else {
                return;
            };
            if st.ctx.as_ref() == Some(ctx) {
                return;
            }
            st.ctx = Some(ctx.clone());
            st.feedback_consent = None;
            st.session.capture_feedback = false;
            st.session.cancel_simeji();
            st.field_cache.invalidate_layout(true);
            st.private_gate = false;
        }
        self.ensure_layout_sink(ctx);
    }

    /// Advises compartment sinks on the focused context. A change to either
    /// sensitive compartment then hides a running composition immediately,
    /// even before the next key.
    fn advise_focus_sinks(&self, ctx: &ITfContext) -> [Option<(ITfSource, u32)>; 2] {
        let mut sinks = [None, None];
        let Ok(mgr) = ctx.cast::<ITfCompartmentMgr>() else {
            return sinks;
        };
        let sink: ITfCompartmentEventSink = self.to_interface();
        for (i, guid) in [
            GUID_COMPARTMENT_KEYBOARD_DISABLED,
            GUID_COMPARTMENT_EMPTYCONTEXT,
        ]
        .into_iter()
        .enumerate()
        {
            unsafe {
                let Ok(compartment) = mgr.GetCompartment(&guid) else {
                    continue;
                };
                let Ok(source) = compartment.cast::<ITfSource>() else {
                    continue;
                };
                match source.AdviseSink(&ITfCompartmentEventSink::IID, &sink) {
                    Ok(cookie) => sinks[i] = Some((source, cookie)),
                    Err(e) => crate::debug_log!("AdviseSink(compartment {i}): {e}"),
                }
            }
        }
        sinks
    }

    /// Adopts the thread manager's focused document. Re-advises the
    /// sensitive-compartment sinks, ends a composition from the previous
    /// document and hides everything at once when the new field is sensitive.
    fn sync_focus(&self, candidate: Option<ITfContext>) -> Option<ITfContext> {
        let ctx = self.focused_context().or(candidate);
        self.adopt_focus(ctx)
    }

    /// Adopts an explicitly named focused context (document focus
    /// notifications know it even if `GetFocus` has not caught up yet).
    fn adopt_focus(&self, ctx: Option<ITfContext>) -> Option<ITfContext> {
        let changed = match self.st.try_borrow() {
            Ok(st) => st.focus_ctx.as_ref() != ctx.as_ref(),
            Err(_) => false,
        };
        if !changed {
            return ctx;
        }
        let (old_sinks, old_ctx) = {
            let Ok(mut st) = self.st.try_borrow_mut() else {
                return ctx;
            };
            let old_ctx = std::mem::replace(&mut st.focus_ctx, ctx.clone());
            st.private_gate = false;
            st.tested_key = None;
            st.field_cache.clear_document();
            st.session.set_left_context("");
            (std::mem::take(&mut st.focus_sinks), old_ctx)
        };
        for (source, cookie) in old_sinks.into_iter().flatten() {
            unsafe {
                let _ = source.UnadviseSink(cookie);
            }
        }
        let mut sensitive = None;
        if let Some(ctx) = ctx.as_ref() {
            self.ensure_layout_sink(ctx);
            let sinks = self.advise_focus_sinks(ctx);
            sensitive = self.context_disabled(ctx);
            let hwnd = crate::password::focus_hwnd();
            // UI Automation is a fallback for Chromium/Electron when context
            // compartments did not confirm a password.
            let eligible = sensitive != Some(true) && hwnd.is_some_and(crate::uia::chromium_window);
            let generation = {
                let Ok(mut st) = self.st.try_borrow_mut() else {
                    return Some(ctx.clone());
                };
                st.focus_sinks = sinks;
                st.field_cache.uia_eligible = eligible;
                st.field_cache.uia_hwnd = hwnd.map_or(0, |h| h.0 as isize);
                st.field_cache.uia_generation
            };
            if eligible && let Some(hwnd) = hwnd {
                crate::uia::prefetch(generation, hwnd);
            }
        }
        if sensitive == Some(true) {
            self.note_gate(Gate::Password, ctx.as_ref());
        } else {
            let composing = self
                .st
                .try_borrow()
                .is_ok_and(|st| st.session.is_active() || st.composition.is_some());
            if composing {
                self.leave_private(old_ctx.as_ref());
            }
        }
        ctx
    }

    /// Re-reads the focused document after a focus notification.
    fn refresh_focus(&self) {
        let ctx = self.sync_focus(None);
        self.refresh_gate(ctx);
    }

    /// Evaluates a just-adopted context and hides a composition if it is
    /// sensitive.
    fn refresh_gate(&self, ctx: Option<ITfContext>) {
        let _ = crate::guard(|| {
            if let Some(ctx) = ctx.as_ref() {
                let disabled = self.context_disabled(ctx);
                if disabled != Some(true)
                    && let Some(hwnd) = crate::password::focus_hwnd()
                    && self
                        .st
                        .try_borrow()
                        .is_ok_and(|st| st.field_cache.uia_eligible)
                {
                    let generation = self
                        .st
                        .try_borrow_mut()
                        .map(|mut st| {
                            st.field_cache.uia_hwnd = hwnd.0 as isize;
                            st.field_cache.uia_generation
                        })
                        .unwrap_or(0);
                    if generation != 0 {
                        crate::uia::prefetch(generation, hwnd);
                    }
                }
                let gate = self.gate_at(Some(ctx));
                self.note_gate(gate, Some(ctx));
            }
            Ok(())
        });
    }

    /// Stops listening to the previous document's compartments.
    fn release_focus_sinks(&self) {
        let sinks = {
            let Ok(mut st) = self.st.try_borrow_mut() else {
                return;
            };
            st.focus_ctx = None;
            st.field_cache.clear_document();
            std::mem::take(&mut st.focus_sinks)
        };
        for (source, cookie) in sinks.into_iter().flatten() {
            unsafe {
                let _ = source.UnadviseSink(cookie);
            }
        }
    }

    fn query_open(&self) -> bool {
        let Some(tm) = self
            .st
            .try_borrow()
            .ok()
            .and_then(|st| st.thread_mgr.clone())
        else {
            return false;
        };
        unsafe {
            tm.cast::<ITfCompartmentMgr>()
                .and_then(|m| m.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE))
                .and_then(|c| c.GetValue())
                .map(|v| i32::try_from(&v).unwrap_or(0) != 0)
                .unwrap_or(false)
        }
    }

    fn is_open(&self) -> bool {
        if let Ok(st) = self.st.try_borrow()
            && st.openclose_sink.is_some()
            && let Some(open) = st.open_cached
        {
            return open;
        }
        let open = self.query_open();
        if let Ok(mut st) = self.st.try_borrow_mut()
            && st.openclose_sink.is_some()
        {
            st.open_cached = Some(open);
        }
        open
    }

    fn set_open(&self, open: bool) {
        let (tm, tid, button) = {
            let Ok(st) = self.st.try_borrow() else { return };
            (st.thread_mgr.clone(), st.tid, st.mode_button.clone())
        };
        let Some(tm) = tm else { return };
        // Changing the value calls OnChange (mode badge) synchronously.
        let applied = unsafe {
            tm.cast::<ITfCompartmentMgr>()
                .and_then(|m| m.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE))
                .and_then(|c| c.SetValue(tid, &VARIANT::from(open as i32)))
                .is_ok()
        };
        // If the compartment rejected the change, keep following its actual
        // state rather than the requested one.
        if let Ok(mut st) = self.st.try_borrow_mut()
            && st.openclose_sink.is_some()
        {
            st.open_cached = applied.then_some(open);
        }
        let open = if applied { open } else { self.is_open() };
        if let Some(b) = button {
            b.set_mode(self.input_mode(open));
        }
    }

    /// Re-reads options and key bindings if the settings app changed them.
    /// Pass `force = true` on thread focus so changes made in the settings app
    /// take effect immediately upon returning to an app.
    fn reload_settings_if_changed(&self, force: bool) {
        let Ok(mut st) = self.st.try_borrow_mut() else {
            return;
        };
        if st.settings.changed(force) {
            st.session.options = crate::load_options();
            st.candidate_font = sweet_engine::paths::load_candidate_font();
            st.keymap = sweet_engine::paths::load_keymap();
            st.app_off = crate::app_mode() == sweet_engine::app_modes::AppMode::Off;
            let button = st.mode_button.clone();
            let private = st.session.options.private_mode;
            let icon_style = st.session.options.mode_icon_style;
            drop(st);
            self.update_preserved_keys();
            if let Some(b) = button {
                b.set_private(private);
                b.set_icon_style(icon_style);
            }
        }
    }

    /// Registers mode keys that hosts may deliver through OnPreservedKey
    /// instead of the ordinary key event sink.
    fn update_preserved_keys(&self) {
        use sweet_engine::keymap::{Action, preserved_toggles};
        let (tm, tid, old, wanted) = {
            let Ok(mut st) = self.st.try_borrow_mut() else {
                return;
            };
            (
                st.thread_mgr.clone(),
                st.tid,
                std::mem::take(&mut st.preserved),
                preserved_toggles(&st.keymap),
            )
        };
        let Some(km) = tm.and_then(|tm| tm.cast::<ITfKeystrokeMgr>().ok()) else {
            return;
        };
        let mut now = Vec::new();
        unsafe {
            for (g, k, _) in &old {
                let _ = km.UnpreserveKey(g, k);
            }
            for (i, (chord, action)) in wanted.into_iter().enumerate() {
                let mut mods = 0u32;
                if chord.alt {
                    mods |= TF_MOD_ALT;
                }
                if chord.ctrl {
                    mods |= TF_MOD_CONTROL;
                }
                if chord.shift {
                    mods |= TF_MOD_SHIFT;
                }
                let key = TF_PRESERVEDKEY {
                    uVKey: chord.vk as u32,
                    uModifiers: mods,
                };
                let g = preserved_guid(i);
                let desc: Vec<u16> = "IME オン/オフ".encode_utf16().collect();
                match km.PreserveKey(tid, &g, &key, &desc) {
                    Ok(()) => {}
                    Err(e) => crate::debug_log!("PreserveKey {}: {e}", chord.label()),
                }
                // Keep it even if registration failed (unregistered test
                // hosts call OnPreservedKey directly).
                let t = match action {
                    Action::ImeOn => Toggle::On,
                    Action::ImeOff => Toggle::Off,
                    _ => Toggle::Toggle,
                };
                now.push((g, key, t));
            }
        }
        if let Ok(mut st) = self.st.try_borrow_mut() {
            st.preserved = now;
        }
    }

    fn input_mode(&self, open: bool) -> InputMode {
        if !open {
            InputMode::Off
        } else if self.st.try_borrow().is_ok_and(|st| st.session.alphabet()) {
            InputMode::Alphabet
        } else {
            InputMode::Kana
        }
    }

    /// Shows "あ" / "英" / "A" at the caret of the focused document.
    fn show_mode_indicator(&self, open: bool) {
        let enabled = self
            .st
            .try_borrow()
            .is_ok_and(|st| st.session.options.mode_indicator);
        crate::debug_log!("mode badge: open={open} enabled={enabled}");
        if enabled {
            self.show_badge(self.input_mode(open).label());
        }
    }

    /// Shows a short `text` at the caret of the focused document.
    fn show_badge(&self, text: &'static str) {
        let (tm, tid) = {
            let Ok(st) = self.st.try_borrow() else { return };
            (st.thread_mgr.clone(), st.tid)
        };
        let Some(tm) = tm else { return };
        let ctx = unsafe { tm.GetFocus().and_then(|d| d.GetTop()).ok() };
        crate::debug_log!("mode badge: focus context={}", ctx.is_some());
        let this: ComObject<TextService> = self.to_object();
        let Some(ctx) = ctx else {
            if let Some((rc, owner)) = gui_caret() {
                this.indicator_at(text, rc, owner);
            }
            return;
        };
        let ctx2 = ctx.clone();
        let r = edit::request_any(&ctx, tid, move |ec| {
            let doc = unsafe { document_caret(ec, &ctx2) };
            crate::debug_log!("mode badge: document caret {doc:?}");
            let found = doc.or_else(gui_caret);
            crate::debug_log!("mode badge: caret {found:?}");
            if let Some((rc, owner)) = found {
                this.indicator_at(text, rc, owner);
            }
            Ok(())
        });
        crate::debug_log!("mode badge: edit session {r:?}");
    }

    fn indicator_at(&self, text: &str, caret: RECT, owner: Option<HWND>) {
        // Take any reusable indicator out of `st` so CreateWindowExW,
        // DestroyWindow, and ShowWindow never run while `st` is borrowed.
        let (taken, stale, private) = {
            let Ok(mut st) = self.st.try_borrow_mut() else {
                crate::debug_log!("mode badge: state busy");
                return;
            };
            let need_new = st
                .indicator
                .as_ref()
                .is_none_or(|i| i.owner() != owner || !i.is_alive());
            let taken = st.indicator.take();
            if need_new {
                self.indicator_hwnd.set(0);
            }
            (taken, need_new, st.session.options.private_mode)
        };
        let indicator = if stale {
            drop(taken);
            ModeIndicator::new(owner)
                .inspect_err(|e| crate::debug_log!("mode badge: window {e}"))
                .ok()
        } else {
            taken
        };
        if let Some(i) = &indicator {
            self.indicator_hwnd.set(i.raw().0 as isize);
            i.show(text, caret, private);
        }
        let mut to_drop = None;
        if let Ok(mut st) = self.st.try_borrow_mut() {
            if st.thread_mgr.is_some() && st.indicator.is_none() {
                st.indicator = indicator;
            } else {
                to_drop = indicator;
            }
        } else {
            to_drop = indicator;
        }
        drop(to_drop);
    }

    /// Stores a reported conversion and says so at the caret.
    fn save_report(&self, report: sweet_engine::reports::Report) {
        let saved = sweet_engine::paths::reports_file()
            .ok_or_else(|| std::io::Error::other("no settings directory"))
            .and_then(|p| sweet_engine::reports::add(&p, report));
        crate::debug_log!("report saved: {saved:?}");
        self.show_badge(if saved.is_ok() {
            "報告済み"
        } else {
            "報告できません"
        });
    }

    /// The taskbar mode button was clicked or its menu chose a command.
    fn on_button_event(&self, event: ButtonEvent) {
        let _ = crate::guard(|| {
            self.reload_settings_if_changed(false);
            match event {
                ButtonEvent::LeftClick => self.handle_toggle(None, Toggle::Toggle),
                ButtonEvent::RightClick(pt) => self.show_taskbar_menu(pt),
                ButtonEvent::Menu(id) => self.on_menu(id),
            }
            Ok(())
        });
    }

    /// Finds a live window on the current thread to own the taskbar popup menu.
    fn menu_owner(&self) -> Option<HWND> {
        let cur_tid = unsafe { GetCurrentThreadId() };
        let on_this_thread = |hwnd: HWND| {
            !hwnd.is_invalid()
                && unsafe {
                    IsWindow(Some(hwnd)).as_bool()
                        && GetWindowThreadProcessId(hwnd, None) == cur_tid
                }
        };
        let focused = unsafe { GetFocus() };
        if on_this_thread(focused) {
            return Some(focused);
        }
        let tm = self
            .st
            .try_borrow()
            .ok()
            .and_then(|st| st.thread_mgr.clone());
        if let Some(hwnd) = tm.and_then(|tm| unsafe {
            tm.GetFocus()
                .ok()?
                .GetTop()
                .ok()?
                .GetActiveView()
                .ok()?
                .GetWnd()
                .ok()
        }) && on_this_thread(hwnd)
        {
            return Some(hwnd);
        }
        let foreground = unsafe { GetForegroundWindow() };
        if on_this_thread(foreground) {
            return Some(foreground);
        }
        let active = unsafe { GetActiveWindow() };
        on_this_thread(active).then_some(active)
    }

    fn show_taskbar_menu(&self, pt: POINT) {
        let open = self.is_open();
        let (private, gaming_mode, window_fade, candidate_font) = self
            .st
            .try_borrow()
            .map(|st| {
                (
                    st.session.options.private_mode,
                    st.session.options.gaming_mode,
                    st.session.options.window_fade,
                    st.candidate_font.clone(),
                )
            })
            .unwrap_or_else(|_| (false, false, true, String::new()));
        let owner = self.menu_owner();
        crate::debug_log!(
            "taskbar menu: open={open} private={private} owner={}",
            crate::window_text(owner)
        );
        let config = crate::taskbar_menu::MenuConfig {
            open,
            private,
            gaming_mode,
            window_fade,
            font_family: &candidate_font,
        };
        let chosen = crate::taskbar_menu::show(owner, pt, &config);
        crate::debug_log!("taskbar menu: chosen={chosen:?}");
        if let Some(id) = chosen {
            self.on_menu(id);
        }
    }

    /// The taskbar menu was used.
    fn on_menu(&self, id: u32) {
        let _ = crate::guard(|| {
            match id {
                crate::langbar::MENU_ROMAN => self.handle_toggle(None, Toggle::On),
                crate::langbar::MENU_DIRECT => self.handle_toggle(None, Toggle::Off),
                crate::langbar::MENU_PRIVATE => self.toggle_private_mode(),
                crate::langbar::MENU_SETTINGS => crate::launch_settings_page(None),
                crate::langbar::MENU_ABOUT => crate::launch_settings_page(Some("about")),
                _ => {}
            }
            Ok(())
        });
    }

    /// Flips the stored private-mode option and applies it to this process.
    fn toggle_private_mode(&self) {
        // Flip what this session uses, which can differ from the file when
        // an earlier save failed.
        let Ok(on) = self
            .st
            .try_borrow()
            .map(|st| !st.session.options.private_mode)
        else {
            return;
        };
        let saved = if sweet_core_client::is_elevated() {
            false
        } else {
            sweet_engine::paths::save_private_mode(on)
                .inspect_err(|e| crate::debug_log!("private mode: save failed: {e}"))
                .is_ok()
        };
        // Every setting is read again below, as the periodic reload would.
        // Mark them loaded first (after our own save) so a save that lands
        // meanwhile is seen next time.
        if let Ok(mut st) = self.st.try_borrow_mut() {
            st.settings.loaded();
        }
        // Force the flipped state in-process even if save_options failed (e.g.
        // inside an AppContainer where config.txt is read-only).
        let mut loaded = crate::load_options();
        loaded.private_mode = on;
        if let Some(c) = crate::converter() {
            c.apply_options(&loaded);
        }
        let button = {
            let Ok(mut st) = self.st.try_borrow_mut() else {
                return;
            };
            st.session.options = loaded;
            st.candidate_font = sweet_engine::paths::load_candidate_font();
            st.keymap = sweet_engine::paths::load_keymap();
            st.app_off = crate::app_mode() == sweet_engine::app_modes::AppMode::Off;
            st.mode_button.clone()
        };
        self.update_preserved_keys();
        if let Some(b) = button {
            if on && !saved {
                b.set_private_local_only();
            } else {
                b.set_private(on);
            }
        }
        self.show_mode_indicator(self.is_open());
    }

    fn translate(&self, vk: u32, lparam: isize) -> Option<Input> {
        let st = self.st.borrow();
        if st.app_off || st.session.numpad_passes_through(vk as u16) {
            return None;
        }
        let input = keys::translate(&st.keymap, vk, lparam, &st.session);
        if matches!(input, None | Some(Input::Key(sweet_engine::Key::Backspace)))
            && !st.session.alphabet()
            && keys::plain_backspace(vk, lparam)
            && st.session.backspace_reopens()
        {
            // Right after committing とーkん: edit the reading again.
            return Some(Input::Key(sweet_engine::Key::ReopenCommit));
        }
        input
    }

    fn note_key_press(&self, ctx: Option<&ITfContext>, vk: u32, lparam: isize) -> bool {
        let modifier = keys::modifier_vk(vk, lparam);
        let mut st = self.st.borrow_mut();
        if st.modifier_context.as_ref() != ctx {
            st.modifier_tap = ModifierTap::default();
            st.modifier_context = modifier.and(ctx).cloned();
        }
        st.modifier_tap.press(
            modifier.unwrap_or_default(),
            modifier.is_some_and(keys::modifier_alone),
        );
        modifier.is_some()
    }

    fn modifier_input(&self, ctx: Option<&ITfContext>, vk: u16, release: bool) -> Option<Input> {
        let mut st = self.st.borrow_mut();
        let tapped = if release {
            st.modifier_tap.release(vk)
        } else {
            st.modifier_tap.will_release(vk)
        };
        if !tapped
            || st.app_off
            || ctx.is_none()
            || st.modifier_context.as_ref() != ctx
            || !keys::modifier_alone(vk)
        {
            return None;
        }
        st.keymap
            .lookup_in(
                Chord::key(vk),
                st.session.is_active(),
                st.session.is_converting(),
            )
            .map(keys::action_input)
    }

    fn handle_input(&self, pic: Ref<ITfContext>, input: Input) -> Result<BOOL> {
        let gate = self.gate(pic.as_ref());
        self.note_gate(gate, pic.as_ref());
        if gate != Gate::Open {
            return Ok(BOOL(0));
        }
        let key = match input {
            Input::Toggle(t) => {
                self.handle_toggle(pic.as_ref(), t);
                return Ok(BOOL(1));
            }
            Input::Desktop(action) => {
                if !self.is_open() {
                    return Ok(BOOL(0));
                }
                let Some(conv) = crate::converter() else {
                    return Ok(BOOL(0));
                };
                let ctx = pic.ok()?.clone();
                self.track_context(&ctx);
                let (active, changed) = {
                    let mut st = self.st.borrow_mut();
                    let active = st.session.is_active();
                    let old = st.session.alphabet();
                    st.session.handle_desktop(conv, action);
                    (active, old != st.session.alphabet())
                };
                if active {
                    if let Err(e) = self.update(&ctx, None) {
                        crate::debug_log!("update after desktop key: {e}");
                    }
                    self.request_live_refinement();
                }
                if changed {
                    let button = self.st.borrow().mode_button.clone();
                    if let Some(b) = button {
                        b.set_mode(self.input_mode(true));
                    }
                    self.show_mode_indicator(true);
                }
                return Ok(BOOL(1));
            }
            Input::Key(key) => key,
        };
        if !self.allows_key(key) {
            return Ok(BOOL(0));
        }
        if key == sweet_engine::Key::ReopenCommit && !self.commit_before_caret(pic.as_ref()) {
            // The caret moved since the commit: Backspace is the application's.
            return Ok(BOOL(0));
        }
        let Some(conv) = crate::converter() else {
            return Ok(BOOL(0));
        };
        let ctx = pic.ok()?.clone();
        self.track_context(&ctx);
        let cloud_reading = self.st.borrow().session.simeji_conversion_reading(key);
        let consumed = self.st.borrow_mut().session.handle(conv, key);
        let report = self.st.borrow_mut().session.take_report();
        if let Some(report) = report {
            let tid = self.st.borrow().tid;
            let target = ctx.clone();
            let allowed = std::rc::Rc::new(std::cell::Cell::new(false));
            let checked = allowed.clone();
            let checked_field = edit::request(&ctx, tid, move |ec| {
                checked.set(document::private_field(&target, ec).ok() == Some(false));
                Ok(())
            });
            if checked_field.is_ok() && allowed.get() {
                self.save_report(report);
            }
            return Ok(BOOL(1));
        }
        if consumed {
            let ind = self.indicator_hwnd.get();
            if ind != 0 {
                crate::mode_indicator::hide_hwnd(HWND(ind as *mut _));
            }
            // The session already took the key, so it stays eaten even if
            // the document refused the update: handing it to the application
            // would insert it next to the composition (#360).
            if let Err(e) = self.update(&ctx, cloud_reading) {
                crate::debug_log!("update after key: {e}");
            }
            self.request_live_refinement();
        }
        Ok(BOOL(consumed as i32))
    }

    fn allows_key(&self, key: sweet_engine::Key) -> bool {
        if crate::converter().is_none() || !self.is_open() {
            return false;
        }
        if key == sweet_engine::Key::DeleteSegment {
            // Composing text keeps the key even when no segment can go, so
            // the application never deletes a word inside the composition.
            return self.st.borrow().session.is_active();
        }
        if self.st.borrow().session.is_active() {
            return true;
        }
        if key == sweet_engine::Key::UndoCommit {
            // Otherwise the application keeps the key (Ctrl+Backspace
            // deletes a word).
            return self.st.borrow().session.can_undo();
        }
        if key == sweet_engine::Key::ReopenCommit {
            return self.st.borrow().session.backspace_reopens();
        }
        if key == sweet_engine::Key::ReportCommit {
            return self.st.borrow().session.reportable_commit().is_some();
        }
        key.starts_composition()
    }

    /// Whether the document still has the last commit right before the caret.
    fn commit_before_caret(&self, ctx: Option<&ITfContext>) -> bool {
        let text = self
            .st
            .borrow()
            .session
            .undoable_commit()
            .map(str::to_owned);
        let (Some(ctx), Some(text)) = (ctx.cloned(), text) else {
            return false;
        };
        let tid = self.st.borrow().tid;
        let found = std::rc::Rc::new(std::cell::Cell::new(false));
        let seen = found.clone();
        let target = ctx.clone();
        let read = edit::request(&ctx, tid, move |ec| {
            seen.set(document::commit_before_caret(&target, ec, &text));
            Ok(())
        });
        read.is_ok() && found.get()
    }

    /// Starts refining the live conversion in the background (reranker only).
    fn request_live_refinement(&self) {
        let Some(conv) = crate::converter() else {
            return;
        };
        if !conv.has_reranker() {
            return;
        }
        let st = self.st.borrow();
        let (Some((reading, left_context)), Some(w)) = (st.session.live_request(), &st.window)
        else {
            return;
        };
        let hwnd = w.raw();
        let debounce = std::time::Duration::from_millis(st.session.options.live_debounce_ms.into());
        let left_context_for_post = left_context.clone();
        LIVE.submit_for_window(
            hwnd,
            conv,
            reading,
            left_context,
            debounce,
            move |reading, refinement| {
                crate::candidate_window::post_live(hwnd, reading, left_context_for_post, refinement)
            },
        );
    }

    /// A background live conversion result arrived (UI thread).
    fn on_live_result(&self, result: BackgroundResult) {
        let _ = crate::guard(|| {
            let Ok(mut st) = self.st.try_borrow_mut() else {
                return Ok(());
            };
            let changed = match result {
                BackgroundResult::Live(reading, left_context, refinement) => st
                    .session
                    .apply_live_for(&reading, &left_context, &refinement),
                BackgroundResult::Simeji(response) => {
                    st.thread_focused
                        && crate::converter()
                            .is_some_and(|conv| st.session.apply_simeji(conv, response))
                }
            };
            if !changed {
                return Ok(());
            }
            let (ctx, tid) = (st.ctx.clone(), st.tid);
            drop(st);
            if let Some(ctx) = ctx {
                let this: ComObject<TextService> = self.to_object();
                let ctx2 = ctx.clone();
                edit::request_any(&ctx, tid, move |ec| update_document(&this, ec, &ctx2))?;
            }
            Ok(())
        });
    }

    /// Positions the candidate list again; `retry` when no layout change
    /// prompted it (the composition had no position yet).
    fn relayout(&self, retry: bool) {
        let _ = crate::guard(|| {
            let Ok(st) = self.st.try_borrow() else {
                return Ok(());
            };
            if !st.thread_focused
                || st.composition.is_none()
                || ((!st.session.options.show_typed_input || !st.typed_input_allowed)
                    && st.session.candidate_list_kind().is_none())
            {
                return Ok(());
            }
            let (Some(target), tid) = (st.ctx.clone(), st.tid) else {
                return Ok(());
            };
            drop(st);
            let this: ComObject<TextService> = self.to_object();
            let ctx = target.clone();
            edit::request_layout(&ctx, tid, move |ec| {
                if let Ok(mut st) = this.st.try_borrow_mut() {
                    let current = st
                        .thread_mgr
                        .as_ref()
                        .and_then(|tm| unsafe { tm.GetFocus().and_then(|doc| doc.GetTop()).ok() });
                    if st.thread_focused
                        && current.as_ref() == Some(&target)
                        && st.ctx.as_ref() == Some(&target)
                    {
                        refresh_candidates(&this, &mut st, ec, &target, retry)?;
                    }
                }
                Ok(())
            })
        });
    }

    /// A candidate row was clicked.
    fn on_candidate_click(&self, index: usize) {
        let _ = crate::guard(|| {
            let Some(conv) = crate::converter() else {
                return Ok(());
            };
            let Ok(mut st) = self.st.try_borrow_mut() else {
                return Ok(());
            };
            let changed = st.session.select_candidate(conv, index);
            let ctx = st.ctx.clone();
            let tid = st.tid;
            drop(st);
            if let (true, Some(ctx)) = (changed, ctx) {
                let this: ComObject<TextService> = self.to_object();
                let ctx2 = ctx.clone();
                edit::request_any(&ctx, tid, move |ec| update_document(&this, ec, &ctx2))?;
            }
            Ok(())
        });
    }

    /// Pushes the session state (commit text, preedit, candidates) into the
    /// document through an edit session. Hosts that refuse the synchronous
    /// lock (OneNote, #360) get the update as soon as they grant one.
    fn update(&self, ctx: &ITfContext, cloud_reading: Option<String>) -> Result<()> {
        let this: ComObject<TextService> = self.to_object();
        let tid = self.st.try_borrow().map_or(0, |st| st.tid);
        let target = ctx.clone();
        let push = move |ec: u32| {
            update_document(&this, ec, &target)?;
            if let Some(reading) = &cloud_reading
                && document::feedback_field(&target, ec)
            {
                let Ok(mut st) = this.st.try_borrow_mut() else {
                    return Ok(());
                };
                if let Some(hwnd) = st.window.as_ref().map(CandidateWindow::raw) {
                    st.session.request_simeji(reading.clone(), move |response| {
                        crate::candidate_window::post_result(
                            hwnd,
                            BackgroundResult::Simeji(response),
                        );
                    });
                }
            }
            Ok(())
        };
        edit::request(ctx, tid, push.clone()).or_else(|e| {
            crate::debug_log!("synchronous update refused: {e}");
            edit::request_any(ctx, tid, push)
        })
    }

    fn handle_toggle(&self, ctx: Option<&ITfContext>, t: Toggle) {
        self.reload_settings_if_changed(false);
        let open = self.is_open();
        let new = match t {
            Toggle::Toggle => !open,
            Toggle::On => true,
            Toggle::Off => false,
        };
        if !new {
            let (pending, tid) = {
                let Ok(st) = self.st.try_borrow() else { return };
                let ctx = if st.session.is_active() {
                    st.ctx.clone().or_else(|| ctx.cloned())
                } else {
                    None
                };
                (ctx.map(|ctx| (ctx, st.session.preedit())), st.tid)
            };
            if let Some((ctx, preedit)) = pending {
                let this: ComObject<TextService> = self.to_object();
                let destination = ctx.clone();
                // Some hosts only grant an asynchronous edit lock here.
                let result = edit::request_any(&ctx, tid, move |ec| {
                    let Ok(mut st) = this.st.try_borrow_mut() else {
                        return Ok(());
                    };
                    if st
                        .ctx
                        .as_ref()
                        .is_some_and(|current| current != &destination)
                        || st.session.preedit() != preedit
                    {
                        return Ok(());
                    }
                    st.session.commit_all(
                        crate::converter().map(|c| c as &dyn sweet_engine::ConverterApi),
                    );
                    drop(st);
                    update_document(&this, ec, &destination)
                });
                if let Err(e) = result {
                    crate::debug_log!("finish composition on IME off: {e}");
                }
            }
        }
        if new != open {
            self.set_open(new);
        }
    }
}

/// Creates the candidate window with its handlers. The closures keep the
/// service alive; Deactivate drops the window, which breaks the cycle.
fn make_window(this: &ComObject<TextService>, owner: Option<HWND>) -> Option<CandidateWindow> {
    let w = CandidateWindow::new(owner)
        .inspect_err(|e| {
            crate::debug_log!(
                "candidate window: create failed (owner {}): {e}",
                crate::window_text(owner)
            )
        })
        .ok()?;
    crate::debug_log!(
        "candidate window: created (owner {})",
        crate::window_text(owner)
    );
    let t = this.clone();
    w.set_on_click(move |i| t.on_candidate_click(i));
    let t = this.clone();
    w.set_on_live(move |result| t.on_live_result(result));
    let t = this.clone();
    w.set_on_relayout(move || t.relayout(true));
    this.window_hwnd.set(w.raw());
    Some(w)
}

/// Whether the thread hosts an immersive (UWP / shell) application.
fn immersive(tm: &ITfThreadMgr) -> bool {
    unsafe {
        tm.cast::<ITfThreadMgrEx>()
            .and_then(|t| t.GetActiveFlags())
            .is_ok_and(|f| f & TF_TMF_IMMERSIVEMODE != 0)
    }
}

fn windows_search() -> bool {
    std::env::current_exe().ok().is_some_and(|path| {
        path.file_name().is_some_and(|name| {
            ["SearchHost.exe", "SearchApp.exe", "SearchUI.exe"]
                .iter()
                .any(|exe| name.eq_ignore_ascii_case(exe))
        })
    })
}

impl TextService_Impl {
    fn cleanup_activation(&self) {
        let (
            button,
            tm,
            tid,
            preserved,
            thread_mgr_sink,
            focus_cookie,
            focus_sinks,
            layout_sink,
            openclose_sink,
            window,
            indicator,
        ) = {
            let Ok(mut st) = self.st.try_borrow_mut() else {
                return;
            };
            self.window_hwnd.set(0);
            self.indicator_hwnd.set(0);
            let button = st.mode_button.take();
            let tm = st.thread_mgr.take();
            let tid = st.tid;
            let preserved = std::mem::take(&mut st.preserved);
            let thread_mgr_sink = st.thread_mgr_sink.take();
            let focus_cookie = st.focus_cookie.take();
            let focus_sinks = std::mem::take(&mut st.focus_sinks);
            st.focus_ctx = None;
            st.layout_ctx = None;
            let layout_sink = st.layout_sink.take();
            let openclose_sink = st.openclose_sink.take();
            st.composition = None;
            crate::set_busy(false);
            st.session.reset();
            let window = st.window.take();
            let indicator = st.indicator.take();
            st.ctx = None;
            st.open_cached = None;
            st.tested_key = None;
            st.feedback_consent = None;
            st.private_gate = false;
            st.thread_focused = false;
            st.modifier_tap = ModifierTap::default();
            st.modifier_context = None;
            st.field_cache.clear_all();
            (
                button,
                tm,
                tid,
                preserved,
                thread_mgr_sink,
                focus_cookie,
                focus_sinks,
                layout_sink,
                openclose_sink,
                window,
                indicator,
            )
        };
        if let Some(button) = button {
            if let Some(mgr) = tm
                .as_ref()
                .and_then(|tm| tm.cast::<ITfLangBarItemMgr>().ok())
            {
                let item: ITfLangBarItem = button.to_interface();
                unsafe {
                    let _ = mgr.RemoveItem(&item);
                }
            }
            button.detach();
        }
        if let Some(tm) = tm {
            unsafe {
                if let Ok(km) = tm.cast::<ITfKeystrokeMgr>() {
                    for (g, k, _) in preserved {
                        let _ = km.UnpreserveKey(&g, &k);
                    }
                    let _ = km.UnadviseKeyEventSink(tid);
                }
                if let Ok(src) = tm.cast::<ITfSource>() {
                    if let Some(cookie) = thread_mgr_sink {
                        let _ = src.UnadviseSink(cookie);
                    }
                    if let Some(cookie) = focus_cookie {
                        let _ = src.UnadviseSink(cookie);
                    }
                }
            }
        }
        for (source, cookie) in focus_sinks.into_iter().flatten() {
            unsafe {
                let _ = source.UnadviseSink(cookie);
            }
        }
        if let Some((source, cookie)) = layout_sink {
            unsafe {
                let _ = source.UnadviseSink(cookie);
            }
        }
        if let Some((src, cookie)) = openclose_sink {
            unsafe {
                let _ = src.UnadviseSink(cookie);
            }
        }
        drop(window);
        drop(indicator);
    }
}

impl ITfTextInputProcessor_Impl for TextService_Impl {
    fn Activate(&self, ptim: Ref<ITfThreadMgr>, tid: u32) -> Result<()> {
        self.ActivateEx(ptim, tid, 0)
    }

    fn Deactivate(&self) -> Result<()> {
        crate::guard(|| {
            sweet_engine::alpha_feedback::flush_soon();
            self.cleanup_activation();
            Ok(())
        })
    }
}

impl ITfTextInputProcessorEx_Impl for TextService_Impl {
    fn ActivateEx(&self, ptim: Ref<ITfThreadMgr>, tid: u32, flags: u32) -> Result<()> {
        let hot_swap = flags & crate::ACTIVATE_HOT_SWAP != 0;
        use sweet_engine::app_modes::AppMode;
        let app_mode = crate::app_mode();
        crate::guard(|| {
            let tm = ptim.ok()?.clone();
            {
                let mut st = self.st.borrow_mut();
                st.thread_mgr = Some(tm.clone());
                st.tid = tid;
                st.thread_focused = true;
            }
            if crate::lock_screen::current_process_or_desktop_blocked() {
                // Lock screen, sign-in, UAC or non-default desktop host: do not
                // register sinks and do not load the dictionary or the model.
                crate::debug_log!("lock screen or secure desktop host: inactive");
                return Ok(());
            }
            let init = (|| -> Result<()> {
                unsafe {
                    let km: ITfKeystrokeMgr = tm.cast()?;
                    let sink: ITfKeyEventSink = self.to_interface();
                    // Fails for unregistered CLSIDs (test harness); keep going.
                    if let Err(e) = km.AdviseKeyEventSink(tid, &sink, true) {
                        crate::debug_log!("AdviseKeyEventSink: {e}");
                    }
                    let src: ITfSource = tm.cast()?;
                    let fs: ITfThreadFocusSink = self.to_interface();
                    let cookie = src
                        .AdviseSink(&ITfThreadFocusSink::IID, &fs)
                        .inspect_err(|e| crate::debug_log!("AdviseSink(ThreadFocus): {e}"))?;
                    self.st.borrow_mut().focus_cookie = Some(cookie);
                    let events: ITfThreadMgrEventSink = self.to_interface();
                    match src.AdviseSink(&ITfThreadMgrEventSink::IID, &events) {
                        Ok(cookie) => self.st.borrow_mut().thread_mgr_sink = Some(cookie),
                        Err(e) => crate::debug_log!("AdviseSink(ThreadMgr): {e}"),
                    }
                    let cats: ITfCategoryMgr =
                        CoCreateInstance(&CLSID_TF_CategoryMgr, None, CLSCTX_INPROC_SERVER)?;
                    let mut atoms = [0i32; 3];
                    for (i, g) in [GUID_ATTR_INPUT, GUID_ATTR_CONVERTED, GUID_ATTR_FOCUSED]
                        .iter()
                        .enumerate()
                    {
                        atoms[i] = cats
                            .RegisterGUID(g)
                            .inspect_err(|e| crate::debug_log!("RegisterGUID: {e}"))?
                            as i32;
                    }
                    self.st.borrow_mut().atoms = atoms;
                }
                Ok(())
            })();
            if let Err(e) = init {
                self.cleanup_activation();
                return Err(e);
            }
            // Start in hiragana mode; also warms up the dictionary mapping.
            let _ = crate::converter();
            // Create the candidate window now so the first keystroke that
            // shows suggestions does not pay for Direct2D initialization.
            // In immersive hosts it is created on first use instead, owned
            // by the host window from the start.
            let this: ComObject<TextService> = self.to_object();
            let needs_window = {
                let mut st = self.st.borrow_mut();
                st.settings.loaded();
                st.session.options = crate::load_options();
                st.candidate_font = sweet_engine::paths::load_candidate_font();
                st.keymap = sweet_engine::paths::load_keymap();
                st.app_off = app_mode == AppMode::Off;
                let imm = st.thread_mgr.as_ref().is_some_and(immersive);
                crate::debug_log!("activate: immersive={imm}");
                let window_on_first_use = imm || windows_search();
                st.window.is_none() && !window_on_first_use
            };
            if needs_window {
                let w = make_window(&this, None);
                if let Ok(mut st) = self.st.try_borrow_mut()
                    && st.thread_mgr.is_some()
                    && st.window.is_none()
                {
                    st.window = w;
                }
            }
            // Taskbar indicator ("あ" / "英" / "A"). The menu handler holds the
            // service; Deactivate detaches it.
            {
                let this: ComObject<TextService> = self.to_object();
                let (private, icon_style) = {
                    let st = self.st.borrow();
                    (
                        st.session.options.private_mode,
                        st.session.options.mode_icon_style,
                    )
                };
                let button = ComObject::new(ModeButton::new(
                    InputMode::Kana,
                    private,
                    icon_style,
                    move |ev| this.on_button_event(ev),
                ));
                let tm = self.st.borrow().thread_mgr.clone();
                if let Some(mgr) = tm.and_then(|tm| tm.cast::<ITfLangBarItemMgr>().ok()) {
                    let item: ITfLangBarItem = button.to_interface();
                    match unsafe { mgr.AddItem(&item) } {
                        Ok(()) => self.st.borrow_mut().mode_button = Some(button),
                        Err(e) => {
                            button.detach();
                            crate::debug_log!("AddItem: {e}");
                        }
                    }
                } else {
                    button.detach();
                }
            }
            if hot_swap {
                // Replacing an older core: keep the user's input mode.
                if let Some(b) = self.st.borrow().mode_button.clone() {
                    b.set_mode(self.input_mode(self.is_open()));
                }
            } else {
                // Hiragana, unless this application starts in direct input.
                self.set_open(app_mode == AppMode::Normal);
            }
            // Watch the open/close state (changed by keys, the taskbar or
            // other components) to show the mode badge.
            unsafe {
                let tm = self.st.borrow().thread_mgr.clone();
                let src = tm
                    .and_then(|tm| tm.cast::<ITfCompartmentMgr>().ok())
                    .and_then(|m| m.GetCompartment(&GUID_COMPARTMENT_KEYBOARD_OPENCLOSE).ok())
                    .and_then(|c| c.cast::<ITfSource>().ok());
                if let Some(src) = src {
                    let sink: ITfCompartmentEventSink = self.to_interface();
                    match src.AdviseSink(&ITfCompartmentEventSink::IID, &sink) {
                        Ok(cookie) => self.st.borrow_mut().openclose_sink = Some((src, cookie)),
                        Err(e) => crate::debug_log!("AdviseSink(compartment): {e}"),
                    }
                }
            }
            self.update_preserved_keys();
            // Switched to Sweet IME (e.g. Win+Space): show the mode.
            if !hot_swap && app_mode != AppMode::Off {
                self.show_mode_indicator(self.is_open());
            }
            // Adopt the document that already has focus (the focus
            // notification may have been delivered before activation) and
            // listen for its password compartments.
            self.refresh_focus();
            Ok(())
        })
    }
}

impl ITfCompartmentEventSink_Impl for TextService_Impl {
    fn OnChange(&self, rguid: *const GUID) -> Result<()> {
        if rguid.is_null() {
            return Ok(());
        }
        let guid = unsafe { *rguid };
        if guid == GUID_COMPARTMENT_KEYBOARD_DISABLED || guid == GUID_COMPARTMENT_EMPTYCONTEXT {
            // Chromium switches to a disabled context for password fields
            // and sets these compartments. A composition from the previous
            // field must disappear at once, not on the next keystroke.
            let _ = crate::guard(|| {
                if let Ok(mut st) = self.st.try_borrow_mut() {
                    st.field_cache.compartment_checked = None;
                }
                let ctx = self.focused_context();
                if let Some(ctx) = ctx.as_ref() {
                    let gate = self.gate_at(Some(ctx));
                    crate::debug_log!("gate: context compartment changed: {gate:?}");
                    self.note_gate(gate, Some(ctx));
                }
                Ok(())
            });
            return Ok(());
        }
        if guid != GUID_COMPARTMENT_KEYBOARD_OPENCLOSE {
            return Ok(());
        }
        let _ = crate::guard(|| {
            let open = self.query_open();
            let button = self.st.try_borrow_mut().ok().and_then(|mut st| {
                st.open_cached = Some(open);
                st.mode_button.clone()
            });
            if let Some(b) = button {
                b.set_mode(self.input_mode(open));
            }
            self.show_mode_indicator(open);
            Ok(())
        });
        Ok(())
    }
}

impl ITfKeyEventSink_Impl for TextService_Impl {
    fn OnSetFocus(&self, _foreground: BOOL) -> Result<()> {
        if let Ok(mut st) = self.st.try_borrow_mut() {
            st.modifier_tap = ModifierTap::default();
            st.modifier_context = None;
            st.tested_key = None;
        }
        let _ = crate::guard(|| {
            self.reload_settings_if_changed(false);
            self.sync_focus(None);
            Ok(())
        });
        Ok(())
    }

    fn OnTestKeyDown(&self, pic: Ref<ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<BOOL> {
        crate::guard(|| {
            self.sync_focus(pic.as_ref().cloned());
            let gate = self.gate(pic.as_ref());
            self.note_gate(gate, pic.as_ref());
            if gate != Gate::Open {
                return Ok(BOOL(0));
            }
            let vk = wparam.0 as u32;
            let lp = lparam.0;
            let modifier = self.note_key_press(pic.as_ref(), vk, lp);
            let mut cached = None;
            let wants = if modifier {
                false
            } else {
                match self.translate(vk, lp) {
                    Some(input @ Input::Toggle(_)) => {
                        cached = Some((vk, lp, input));
                        true
                    }
                    Some(input @ Input::Desktop(_))
                        if self.is_open() && crate::converter().is_some() =>
                    {
                        cached = Some((vk, lp, input));
                        true
                    }
                    Some(input @ Input::Key(k)) if self.allows_key(k) => {
                        cached = Some((vk, lp, input));
                        true
                    }
                    _ => false,
                }
            };
            if let Ok(mut st) = self.st.try_borrow_mut() {
                st.tested_key = cached;
            }
            crate::key_log!("test key 0x{:02X} -> {wants}", wparam.0);
            Ok(BOOL(wants as i32))
        })
    }

    fn OnTestKeyUp(&self, pic: Ref<ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<BOOL> {
        crate::guard(|| {
            self.sync_focus(pic.as_ref().cloned());
            let gate = self.gate(pic.as_ref());
            self.note_gate(gate, pic.as_ref());
            if gate != Gate::Open {
                return Ok(BOOL(0));
            }
            let Some(vk) = keys::modifier_vk(wparam.0 as u32, lparam.0) else {
                return Ok(BOOL(0));
            };
            let wants = match self.modifier_input(pic.as_ref(), vk, false) {
                Some(Input::Toggle(_)) => true,
                Some(Input::Key(key)) => self.allows_key(key),
                Some(Input::Desktop(_)) => false,
                None => false,
            };
            if !wants {
                self.modifier_input(pic.as_ref(), vk, true);
            }
            Ok(BOOL(wants as i32))
        })
    }

    fn OnKeyDown(&self, pic: Ref<ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<BOOL> {
        crate::guard(|| {
            self.sync_focus(pic.as_ref().cloned());
            let gate = self.gate(pic.as_ref());
            self.note_gate(gate, pic.as_ref());
            if gate != Gate::Open {
                return Ok(BOOL(0));
            }
            let vk = wparam.0 as u32;
            let lp = lparam.0;
            crate::key_log!("key down 0x{vk:02X}");
            let cached = self
                .st
                .try_borrow_mut()
                .ok()
                .and_then(|mut st| st.tested_key.take())
                .filter(|&(cvk, clp, _)| cvk == vk && clp == lp)
                .map(|(_, _, input)| input);
            if self.note_key_press(pic.as_ref(), vk, lp) {
                return Ok(BOOL(0));
            }
            match cached.or_else(|| self.translate(vk, lp)) {
                Some(input) => self.handle_input(pic, input),
                None => Ok(BOOL(0)),
            }
        })
    }

    fn OnKeyUp(&self, pic: Ref<ITfContext>, wparam: WPARAM, lparam: LPARAM) -> Result<BOOL> {
        crate::guard(|| {
            self.sync_focus(pic.as_ref().cloned());
            let gate = self.gate(pic.as_ref());
            self.note_gate(gate, pic.as_ref());
            if gate != Gate::Open {
                return Ok(BOOL(0));
            }
            let Some(vk) = keys::modifier_vk(wparam.0 as u32, lparam.0) else {
                return Ok(BOOL(0));
            };
            match self.modifier_input(pic.as_ref(), vk, true) {
                Some(input) => self.handle_input(pic, input),
                None => Ok(BOOL(0)),
            }
        })
    }

    fn OnPreservedKey(&self, pic: Ref<ITfContext>, rguid: *const GUID) -> Result<BOOL> {
        crate::debug_log!("OnPreservedKey");
        crate::guard(|| {
            if rguid.is_null() {
                return Ok(BOOL(0));
            }
            self.sync_focus(pic.as_ref().cloned());
            let current = self.st.borrow().ctx.clone();
            let gate = self.gate(pic.as_ref().or(current.as_ref()));
            self.note_gate(gate, pic.as_ref().or(current.as_ref()));
            if gate != Gate::Open {
                return Ok(BOOL(0));
            }
            let g = unsafe { *rguid };
            crate::key_log!("preserved key {g:?}");
            let mut st = self.st.borrow_mut();
            st.modifier_tap.press(0, false);
            let t = st
                .preserved
                .iter()
                .find(|(x, _, _)| *x == g)
                .filter(|_| !st.app_off)
                .map(|(_, _, t)| *t);
            drop(st);
            let Some(t) = t else { return Ok(BOOL(0)) };
            self.handle_toggle(pic.as_ref(), t);
            Ok(BOOL(1))
        })
    }
}

impl ITfThreadMgrEventSink_Impl for TextService_Impl {
    fn OnInitDocumentMgr(&self, _pdim: Ref<ITfDocumentMgr>) -> Result<()> {
        Ok(())
    }

    fn OnUninitDocumentMgr(&self, _pdim: Ref<ITfDocumentMgr>) -> Result<()> {
        Ok(())
    }

    fn OnSetFocus(
        &self,
        pdimfocus: Ref<ITfDocumentMgr>,
        _pdimprevfocus: Ref<ITfDocumentMgr>,
    ) -> Result<()> {
        let _ = crate::guard(|| {
            let ctx = pdimfocus
                .as_ref()
                .and_then(|doc| unsafe { doc.GetTop().ok() });
            let ctx = self.adopt_focus(ctx);
            self.refresh_gate(ctx);
            Ok(())
        });
        Ok(())
    }

    fn OnPushContext(&self, _pic: Ref<ITfContext>) -> Result<()> {
        self.refresh_focus();
        Ok(())
    }

    fn OnPopContext(&self, _pic: Ref<ITfContext>) -> Result<()> {
        self.refresh_focus();
        Ok(())
    }
}

impl ITfCompositionSink_Impl for TextService_Impl {
    fn OnCompositionTerminated(&self, _ec: u32, _comp: Ref<ITfComposition>) -> Result<()> {
        // The application ended the composition (e.g. clicked elsewhere).
        // The text stays in the document as-is.
        let _ = crate::guard(|| {
            if let Ok(mut st) = self.st.try_borrow_mut() {
                st.composition = None;
                crate::set_busy(false);
                st.session.reset();
                st.session.set_left_context("");
            }
            crate::candidate_window::hide_hwnd(self.window_hwnd.get());
            Ok(())
        });
        Ok(())
    }
}

impl ITfTextLayoutSink_Impl for TextService_Impl {
    fn OnLayoutChange(
        &self,
        pic: Ref<ITfContext>,
        code: TfLayoutCode,
        _view: Ref<ITfContextView>,
    ) -> Result<()> {
        crate::guard(|| {
            if pic.as_ref().is_none() || code != TF_LC_CHANGE {
                return Ok(());
            }
            // Clicking or tabbing into another field can change the input
            // scope without a new context; always invalidate cached field
            // classification on layout changes, but only re-arm the UIA
            // probe outside a composition or when the focused HWND changes.
            let focused_hwnd = crate::password::focus_hwnd();
            let generation = if let Ok(mut st) = self.st.try_borrow_mut() {
                let composing = st.composition.is_some();
                let hwnd_raw = focused_hwnd.map_or(0, |h| h.0 as isize);
                let hwnd_changed = hwnd_raw != 0 && hwnd_raw != st.field_cache.uia_hwnd;
                let refresh_uia = !composing || hwnd_changed;
                st.field_cache.invalidate_layout(refresh_uia);
                if refresh_uia && st.field_cache.uia_eligible && hwnd_raw != 0 {
                    st.field_cache.uia_hwnd = hwnd_raw;
                    Some(st.field_cache.uia_generation)
                } else {
                    None
                }
            } else {
                None
            };
            // The field inside a document may have changed without a
            // document focus change; prime for the UIA fallback.
            if let Some(hwnd) = focused_hwnd
                && let Some(generation) = generation
                && generation != 0
            {
                crate::uia::prefetch(generation, hwnd);
            }
            let Ok(st) = self.st.try_borrow() else {
                // Laid out during our own edit session: look once it is over,
                // or the list may wait for the next key.
                let hwnd = self.window_hwnd.get();
                if hwnd != 0 {
                    crate::candidate_window::relayout_after(hwnd, 10);
                }
                return Ok(());
            };
            if st.ctx.as_ref() != pic.as_ref() {
                return Ok(());
            }
            drop(st);
            self.relayout(false);
            Ok(())
        })
    }
}

impl ITfThreadFocusSink_Impl for TextService_Impl {
    fn OnSetThreadFocus(&self) -> Result<()> {
        let _ = crate::guard(|| {
            self.clear_field_cache();
            if let Ok(mut st) = self.st.try_borrow_mut() {
                st.thread_focused = true;
                st.private_gate = false;
            }
            if crate::lock_screen::blocked_now() {
                self.leave_private(None);
                return Ok(());
            }
            self.reload_settings_if_changed(true);
            // Re-read the focused document: Chrome switches documents when
            // the user tabs into a password field.
            self.refresh_focus();
            Ok(())
        });
        Ok(())
    }

    fn OnKillThreadFocus(&self) -> Result<()> {
        let _ = crate::guard(|| {
            self.clear_field_cache();
            self.release_focus_sinks();
            if let Ok(mut st) = self.st.try_borrow_mut() {
                st.thread_focused = false;
                st.private_gate = false;
                st.modifier_tap = ModifierTap::default();
                st.modifier_context = None;
                st.session.cancel_simeji();
                st.session.set_left_context("");
            }
            crate::candidate_window::hide_hwnd(self.window_hwnd.get());
            let ind = self.indicator_hwnd.get();
            if ind != 0 {
                crate::mode_indicator::hide_hwnd(HWND(ind as *mut _));
            }
            if crate::lock_screen::blocked_now() {
                self.leave_private(None);
            }
            // An application that is not in front keeps only the shared
            // model weights, not the model's caches (about 10 MB).
            if let Some(conv) = crate::loaded_converter() {
                conv.release_memory();
            }
            Ok(())
        });
        Ok(())
    }
}

/// "Options" in Windows language settings.
impl ITfFunction_Impl for TextService_Impl {
    fn GetDisplayName(&self) -> Result<windows_core::BSTR> {
        Ok(windows_core::BSTR::from("Sweet IME の設定"))
    }
}

impl ITfFnConfigure_Impl for TextService_Impl {
    fn Show(&self, _parent: HWND, _langid: u16, _profile: *const GUID) -> Result<()> {
        crate::guard(|| {
            crate::launch_settings();
            Ok(())
        })
    }
}

impl ITfDisplayAttributeProvider_Impl for TextService_Impl {
    fn EnumDisplayAttributeInfo(&self) -> Result<IEnumTfDisplayAttributeInfo> {
        Ok(display_attr::EnumInfo::new())
    }

    fn GetDisplayAttributeInfo(&self, guid: *const GUID) -> Result<ITfDisplayAttributeInfo> {
        if guid.is_null() {
            return Err(windows::Win32::Foundation::E_INVALIDARG.into());
        }
        display_attr::info(unsafe { &*guid })
    }
}
