//! C entry points and the ownership contract for pointers passed to fcitx5.

use std::ffi::{CStr, c_char, c_void};

use super::{Notify, NotifyFn, SweetContext, converter};

fn guard<T>(default: T, f: impl FnOnce() -> T) -> T {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or(default)
}

unsafe fn with_ctx<T>(
    p: *mut SweetContext,
    default: T,
    f: impl FnOnce(&mut SweetContext) -> T,
) -> T {
    if p.is_null() {
        return default;
    }
    guard(default, || {
        let c = unsafe { &mut *p };
        f(c)
    })
}

/// Loads the dictionary (and the model) now; returns whether it was found.
#[unsafe(no_mangle)]
pub extern "C" fn sweet_init() -> bool {
    guard(false, || converter().is_some())
}

/// Frees the converter's caches once no key has been typed in any context
/// for a minute. The next conversion builds them again.
#[unsafe(no_mangle)]
pub extern "C" fn sweet_release_memory_when_idle() {
    guard((), super::release_memory_when_idle)
}

#[unsafe(no_mangle)]
pub extern "C" fn sweet_context_new() -> *mut SweetContext {
    guard(std::ptr::null_mut(), || {
        Box::into_raw(Box::new(SweetContext::new()))
    })
}

/// # Safety
/// `p` comes from `sweet_context_new` and is not used afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_context_free(p: *mut SweetContext) {
    if p.is_null() {
        return;
    }
    guard((), || {
        let c = unsafe { Box::from_raw(p) };
        *c.live.notify.lock().unwrap_or_else(|e| e.into_inner()) = None;
    });
}

/// Sets the callback run on a worker thread when a refined live conversion
/// is ready.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_context_set_notify(
    p: *mut SweetContext,
    f: Option<NotifyFn>,
    user: *mut c_void,
) {
    unsafe {
        with_ctx(p, (), |c| {
            *c.live.notify.lock().unwrap_or_else(|e| e.into_inner()) = f.map(|f| Notify {
                f,
                user: user as usize,
            });
        })
    }
}

/// Handles a key event. `sym` is an X keysym, `unicode` the character it
/// types (0 if none), `mods` a combination of `MOD_*`. Returns `RESULT_*`
/// flags.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_process_key(
    p: *mut SweetContext,
    sym: u32,
    unicode: u32,
    mods: u32,
    allow_cloud: bool,
) -> u32 {
    unsafe {
        with_ctx(p, 0, |c| {
            super::note_input();
            c.process_key(sym, unicode, mods, allow_cloud)
        })
    }
}

/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_apply_live(p: *mut SweetContext, allow_cloud: bool) -> bool {
    unsafe { with_ctx(p, false, |c| c.apply_live(allow_cloud)) }
}

/// Picks entry `index` (absolute) of the candidate list.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_select_candidate(p: *mut SweetContext, index: u32) -> bool {
    unsafe {
        with_ctx(p, false, |c| {
            super::note_input();
            let Some(conv) = converter() else {
                return false;
            };
            let changed = c.session.select_candidate(conv, index as usize);
            c.snapshot();
            changed
        })
    }
}

/// Commits whatever is shown (focus lost, reset).
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_commit_all(p: *mut SweetContext) {
    unsafe {
        with_ctx(p, (), |c| {
            c.session
                .commit_all(converter().map(|c| c as &dyn sweet_engine::ConverterApi));
            c.snapshot();
        })
    }
}

/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_reset(p: *mut SweetContext) {
    unsafe {
        with_ctx(p, (), |c| {
            c.session.reset();
            c.snapshot();
        })
    }
}

/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_reset_modifier_tap(p: *mut SweetContext) {
    unsafe {
        with_ctx(p, (), |c| {
            c.modifier_tap = Default::default();
        })
    }
}

/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_is_active(p: *mut SweetContext) -> bool {
    unsafe { with_ctx(p, false, |c| c.session.is_active()) }
}

/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_is_open(p: *mut SweetContext) -> bool {
    unsafe { with_ctx(p, false, |c| c.open) }
}

/// Enable desktop keys and restore this program's input mode on activation.
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_activate_desktop(p: *mut SweetContext, alphabet: bool) {
    unsafe {
        with_ctx(p, (), |c| {
            c.desktop_keys = true;
            c.session.restore_alphabet(alphabet);
        })
    }
}

/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_is_alphabet(p: *mut SweetContext) -> bool {
    unsafe { with_ctx(p, false, |c| c.session.alphabet()) }
}

/// Whether fcitx5 should show the input mode popup ("あ"/"英"/"A") on a mode switch.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_mode_indicator(p: *mut SweetContext) -> bool {
    unsafe {
        with_ctx(p, false, |c| {
            c.reload_settings_if_changed();
            c.session.options.mode_indicator
        })
    }
}

/// Handles a key an on-screen keyboard sends without a keysym
/// (`SPECIAL_*`). Returns the same `RESULT_*` bits as `sweet_process_key`.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_process_special(
    p: *mut SweetContext,
    kind: u32,
    allow_cloud: bool,
) -> u32 {
    unsafe {
        with_ctx(p, 0, |c| {
            super::note_input();
            c.process_special(kind, allow_cloud)
        })
    }
}

/// `STATE_*` bits for an on-screen keyboard.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_keyboard_state(p: *mut SweetContext) -> u32 {
    unsafe { with_ctx(p, 0, |c| c.keyboard_state()) }
}

/// The text the last commit inserted, while it can be taken back, or null.
/// Valid until the next call on `p`.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_undoable_commit(p: *mut SweetContext) -> *const c_char {
    unsafe {
        with_ctx(p, std::ptr::null(), |c| {
            if c.settings.changed(true) {
                c.reload_settings();
            }
            let text = c.undoable_commit().map(str::to_owned);
            match text.and_then(|t| std::ffi::CString::new(t).ok()) {
                Some(t) => {
                    c.snap.undoable = t;
                    c.snap.undoable.as_ptr()
                }
                None => std::ptr::null(),
            }
        })
    }
}

/// Takes the last commit back into the reading. On success, the frontend
/// requests deletion of the text returned by `sweet_undoable_commit`.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_undo_commit(p: *mut SweetContext) -> bool {
    unsafe { with_ctx(p, false, |c| c.undo_commit()) }
}

/// Whether Backspace should take back the last commit and delete its last
/// key (a reading committed with letters left in it, like とーkん). The
/// frontend then verifies the text from `sweet_undoable_commit` is before
/// the caret, calls `sweet_reopen_commit`, and deletes the text when that
/// succeeds.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_backspace_reopens(p: *mut SweetContext) -> bool {
    unsafe {
        with_ctx(p, false, |c| {
            c.reload_settings_if_changed();
            c.backspace_reopens()
        })
    }
}

/// Takes the last commit back into the reading without its last key. On
/// success, the frontend deletes the text from `sweet_undoable_commit`.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_reopen_commit(p: *mut SweetContext) -> bool {
    unsafe { with_ctx(p, false, |c| c.reopen_commit()) }
}

/// Whether private mode is on, for the status area menu.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_private_mode(p: *mut SweetContext) -> bool {
    unsafe {
        with_ctx(p, false, |c| {
            c.reload_settings_if_changed();
            c.session.options.private_mode
        })
    }
}

/// Turns private mode on or off and saves the setting. Returns whether it
/// was saved; private mode applies to this context either way.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_set_private_mode(p: *mut SweetContext, on: bool) -> bool {
    unsafe { with_ctx(p, false, |c| c.set_private_mode(on)) }
}

/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_set_open(p: *mut SweetContext, open: bool) {
    unsafe {
        with_ctx(p, (), |c| {
            if !open && c.session.is_active() {
                c.session
                    .commit_all(converter().map(|c| c as &dyn sweet_engine::ConverterApi));
            }
            c.open = open;
            c.snapshot();
        })
    }
}

/// Text before the caret in the document (UTF-8), for context-aware
/// conversion.
///
/// # Safety
/// `p` is a live context; `text` is NUL-terminated or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_set_left_context(p: *mut SweetContext, text: *const c_char) {
    unsafe {
        with_ctx(p, (), |c| {
            let t = if text.is_null() {
                "".into()
            } else {
                CStr::from_ptr(text).to_string_lossy()
            };
            c.session.set_left_context(&t);
        })
    }
}

/// Text to commit (empty if none). Taken by the last state change.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_commit_text(p: *mut SweetContext) -> *const c_char {
    unsafe { with_ctx(p, c"".as_ptr(), |c| c.snap.commit.as_ptr()) }
}

/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_preedit_text(p: *mut SweetContext) -> *const c_char {
    unsafe { with_ctx(p, c"".as_ptr(), |c| c.snap.preedit.as_ptr()) }
}

/// The keys typed for the reading (empty unless `show_typed_input` is on
/// and the field is not private).
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_typed_input(p: *mut SweetContext) -> *const c_char {
    unsafe { with_ctx(p, c"".as_ptr(), |c| c.snap.typed.as_ptr()) }
}

/// Caret position in bytes.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_preedit_caret(p: *mut SweetContext) -> u32 {
    unsafe { with_ctx(p, 0, |c| c.snap.caret) }
}

/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_preedit_span_count(p: *mut SweetContext) -> u32 {
    unsafe { with_ctx(p, 0, |c| c.snap.spans.len() as u32) }
}

/// Span `i`: byte range and attribute (0 input, 1 converted, 2 focused).
///
/// # Safety
/// `p` is a live context; the out pointers are valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_preedit_span(
    p: *mut SweetContext,
    i: u32,
    start: *mut u32,
    end: *mut u32,
    attr: *mut u32,
) {
    if start.is_null() || end.is_null() || attr.is_null() {
        return;
    }
    unsafe {
        with_ctx(p, (), |c| {
            let (s, e, a) = c.snap.spans.get(i as usize).copied().unwrap_or_default();
            *start = s;
            *end = e;
            *attr = a;
        })
    }
}

/// Number of candidates on the shown page (0: no list).
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_candidate_count(p: *mut SweetContext) -> u32 {
    unsafe { with_ctx(p, 0, |c| c.snap.candidates.len() as u32) }
}

/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_candidate(p: *mut SweetContext, i: u32) -> *const c_char {
    unsafe {
        with_ctx(p, c"".as_ptr(), |c| {
            c.snap
                .candidates
                .get(i as usize)
                .map_or(c"".as_ptr(), |s| s.as_ptr())
        })
    }
}

/// Selected row on the page, or -1 (suggestions).
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_candidate_cursor(p: *mut SweetContext) -> i32 {
    unsafe { with_ctx(p, -1, |c| c.snap.cursor) }
}

/// Absolute index of the first candidate on the page.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_candidate_page_start(p: *mut SweetContext) -> u32 {
    unsafe { with_ctx(p, 0, |c| c.snap.page_start) }
}

/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_candidate_total(p: *mut SweetContext) -> u32 {
    unsafe { with_ctx(p, 0, |c| c.snap.total) }
}

/// 0: conversion candidates, 1: predictions (Tab to enter).
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_candidate_kind(p: *mut SweetContext) -> u32 {
    unsafe { with_ctx(p, 0, |c| c.snap.kind) }
}

#[repr(C)]
pub struct SweetUiTheme {
    pub bg: [u8; 3],
    pub text: [u8; 3],
    pub sub: [u8; 3],
    pub hover: [u8; 3],
    pub accent: [u8; 3],
    pub border: [u8; 3],
    pub bg_alpha: f32,
    pub hover_alpha: f32,
    pub panel_padding: u8,
    pub dark: bool,
    pub gaming_mode: bool,
    pub window_fade: bool,
    pub corner_radius: f32,
    pub border_width: f32,
    pub shadow: f32,
    pub gaming_border_width: f32,
    pub selection_corner_radius: f32,
    pub row_gap: f32,
    pub separator: bool,
    pub number_label_style: u8,
    pub font_weight: u32,
    pub accent_bar: bool,
    pub accent_bar_width: f32,
    pub reading_size: f32,
    pub reading_color: u32,
    pub segment_preview: bool,
}

/// Loads the active Sweet IME theme (including custom User Theme and opacity)
/// for the native fcitx5 UI addon.
///
/// # Safety
/// `out` must be a valid writable pointer to [`SweetUiTheme`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_ui_load_theme(out: *mut SweetUiTheme) {
    if out.is_null() {
        return;
    }
    let theme = guard(
        SweetUiTheme {
            bg: [0x2c, 0x2c, 0x2c],
            text: [0xff, 0xff, 0xff],
            sub: [0xc5, 0xc5, 0xc5],
            hover: [0xff, 0xff, 0xff],
            accent: [0x60, 0xcd, 0xff],
            border: [0x40, 0x40, 0x40],
            bg_alpha: 1.0,
            hover_alpha: 0.08,
            panel_padding: 6,
            dark: true,
            gaming_mode: false,
            window_fade: true,
            corner_radius: 8.0,
            border_width: 1.0,
            shadow: 1.0,
            gaming_border_width: 1.8,
            selection_corner_radius: 5.0,
            row_gap: 2.0,
            separator: false,
            number_label_style: 0,
            font_weight: 0,
            accent_bar: true,
            accent_bar_width: 3.0,
            reading_size: 1.0,
            reading_color: 0,
            segment_preview: false,
        },
        || {
            let opts = sweet_engine::paths::load_options();
            // This addon has its own copy of the load monitor.
            sweet_engine::system_load::set_enabled(opts.auto_low_load);
            let low_load = opts.auto_low_load && sweet_engine::system_load::state().is_low_load();
            let c = if opts.theme == sweet_engine::Theme::Custom {
                sweet_engine::paths::load_user_theme().colors()
            } else {
                opts.theme.colors(false)
            };
            let accent = c.accent.unwrap_or(if c.dark {
                sweet_engine::theme::Rgb(0x60, 0xcd, 0xff)
            } else {
                sweet_engine::theme::Rgb(0x00, 0x5f, 0xb8)
            });
            SweetUiTheme {
                bg: [c.bg.0, c.bg.1, c.bg.2],
                text: [c.text.0, c.text.1, c.text.2],
                sub: [c.sub.0, c.sub.1, c.sub.2],
                hover: [c.hover.0, c.hover.1, c.hover.2],
                accent: [accent.0, accent.1, accent.2],
                border: [c.border.0, c.border.1, c.border.2],
                bg_alpha: c.bg_alpha.clamp(sweet_engine::theme::MIN_BG_ALPHA, 1.0),
                hover_alpha: c.hover_alpha.clamp(0.0, 1.0),
                panel_padding: c.panel_padding.clamp(
                    sweet_engine::theme::MIN_PANEL_PADDING,
                    sweet_engine::theme::MAX_PANEL_PADDING,
                ),
                dark: c.dark,
                gaming_mode: opts.gaming_mode && !low_load,
                window_fade: opts.window_fade && !low_load,
                corner_radius: opts.candidate_corner_radius as f32,
                border_width: opts.candidate_border_width as f32 / 10.0,
                shadow: opts.candidate_shadow as f32 / 100.0,
                gaming_border_width: opts.candidate_gaming_border_width as f32 / 10.0,
                selection_corner_radius: opts.candidate_selection_corner_radius as f32 / 10.0,
                row_gap: opts.candidate_row_gap as f32 / 10.0,
                separator: opts.candidate_separator,
                number_label_style: match opts.candidate_number_label_style {
                    sweet_engine::CandidateNumberLabelStyle::Current => 0,
                    sweet_engine::CandidateNumberLabelStyle::Bracket => 1,
                    sweet_engine::CandidateNumberLabelStyle::Circled => 2,
                    sweet_engine::CandidateNumberLabelStyle::Hidden => 3,
                },
                font_weight: opts.candidate_font_weight.pango_weight(),
                accent_bar: opts.candidate_accent_bar,
                accent_bar_width: opts.candidate_accent_bar_width as f32 / 10.0,
                reading_size: opts.candidate_reading_size as f32 / 100.0,
                reading_color: opts.candidate_reading_color.code(),
                segment_preview: opts.candidate_segment_preview,
            }
        },
    );
    unsafe {
        *out = theme;
    }
}

/// Tells whether the focused field may contribute Alpha feedback. Call before
/// each key press; it only takes effect when a composition starts.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_set_feedback_field(p: *mut SweetContext, eligible: bool) {
    unsafe { with_ctx(p, (), |c| c.set_feedback_field(eligible)) }
}

/// Marks a password or otherwise private field, so conversions are not learned.
///
/// # Safety
/// `p` is a live context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sweet_set_private(p: *mut SweetContext, private_field: bool) {
    unsafe { with_ctx(p, (), |c| c.set_private(private_field)) }
}

/// Sends pending Alpha feedback without waiting for the batch window.
#[unsafe(no_mangle)]
pub extern "C" fn sweet_feedback_flush() {
    guard((), sweet_engine::alpha_feedback::flush_soon)
}
