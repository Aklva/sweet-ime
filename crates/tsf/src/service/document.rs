//! TSF composition ranges, document edits, and caret geometry.

use sweet_engine::{SpanAttr, alpha_feedback};
use windows::Win32::Foundation::{HWND, POINT, RECT};
use windows::Win32::System::Variant::VARIANT;
use windows::Win32::UI::Input::KeyboardAndMouse::GetFocus;
use windows::Win32::UI::TextServices::{
    GUID_PROP_ATTRIBUTE, GUID_PROP_INPUTSCOPE, IS_ALPHANUMERIC_PIN, IS_ALPHANUMERIC_PIN_SET,
    IS_DEFAULT, IS_HIRAGANA, IS_KATAKANA_FULLWIDTH, IS_NUMERIC_PASSWORD, IS_NUMERIC_PIN,
    IS_PASSWORD, IS_PRIVATE, ITfComposition, ITfCompositionSink, ITfContext, ITfContextComposition,
    ITfContextView, ITfInputScope, ITfInsertAtSelection, ITfRange, InputScope, TF_AE_NONE,
    TF_ANCHOR_END, TF_ANCHOR_START, TF_DEFAULT_SELECTION, TF_IAS_QUERYONLY, TF_SELECTION,
    TF_SELECTIONSTYLE,
};
use windows_core::{BOOL, ComObject, IUnknown, Interface, Result};

use super::{State, TextService, make_window};

fn utf16_len(s: &str) -> i32 {
    s.encode_utf16().count() as i32
}

/// UTF-16 offset of byte offset `b` in `s`.
fn u16_at(s: &str, b: usize) -> i32 {
    utf16_len(&s[..b])
}

fn sub_range(range: &ITfRange, ec: u32, start: i32, end: i32) -> Result<ITfRange> {
    unsafe {
        let r = range.Clone()?;
        r.Collapse(ec, TF_ANCHOR_START)?;
        let mut moved = 0;
        r.ShiftEnd(ec, end, &mut moved, std::ptr::null())?;
        r.ShiftStart(ec, start, &mut moved, std::ptr::null())?;
        Ok(r)
    }
}

/// Up to [`sweet_zenz::MAX_CONTEXT_CHARS`] characters of document text immediately before `range`, or `None`
/// if the document cannot be read. An empty string means there is no text
/// before `range` (start of the document or a fresh field), so the caller
/// clears the context left over from the previous composition.
fn read_left_context(ec: u32, range: &ITfRange) -> Option<String> {
    unsafe {
        let r = range.Clone().ok()?;
        r.Collapse(ec, TF_ANCHOR_START).ok()?;
        let mut moved = 0;
        r.ShiftStart(
            ec,
            -(sweet_zenz::MAX_CONTEXT_CHARS as i32),
            &mut moved,
            std::ptr::null(),
        )
        .ok()?;
        let mut buf = [0u16; 64];
        let mut n = 0u32;
        r.GetText(ec, 0, &mut buf, &mut n).ok()?;
        let n = (n as usize).min(buf.len());
        Some(String::from_utf16_lossy(&buf[..n]))
    }
}

fn set_selection(ctx: &ITfContext, ec: u32, range: &ITfRange) -> Result<()> {
    let sel = TF_SELECTION {
        range: std::mem::ManuallyDrop::new(Some(range.clone())),
        style: TF_SELECTIONSTYLE {
            ase: TF_AE_NONE,
            fInterimChar: BOOL(0),
        },
    };
    let r = unsafe { ctx.SetSelection(ec, std::slice::from_ref(&sel)) };
    drop(std::mem::ManuallyDrop::into_inner(sel.range));
    r
}

fn ensure_composition(
    this: &ComObject<TextService>,
    st: &mut State,
    ec: u32,
    ctx: &ITfContext,
) -> Result<ITfComposition> {
    if let Some(c) = &st.composition {
        return Ok(c.clone());
    }
    unsafe {
        let ins: ITfInsertAtSelection = ctx.cast()?;
        let range = ins.InsertTextAtSelection(ec, TF_IAS_QUERYONLY, &[])?;
        let cc: ITfContextComposition = ctx.cast()?;
        let sink: ITfCompositionSink = this.to_interface();
        let comp = cc.StartComposition(ec, &range, &sink)?;
        st.composition = Some(comp.clone());
        Ok(comp)
    }
}

pub(super) fn update_document(
    this: &ComObject<TextService>,
    ec: u32,
    ctx: &ITfContext,
) -> Result<()> {
    let Ok(mut st) = this.st.try_borrow_mut() else {
        return Ok(());
    };
    let st = &mut *st;
    let r = update_document_inner(this, st, ec, ctx);
    crate::set_busy(st.composition.is_some());
    r
}

/// Removes `text` just before the caret, if it is there (the commit being
/// taken back). Returns whether it was.
/// The range of `text` right before the caret, if the document has it there.
fn range_before_caret(ctx: &ITfContext, ec: u32, text: &str) -> Result<Option<ITfRange>> {
    let want: Vec<u16> = text.encode_utf16().collect();
    unsafe {
        let ins: ITfInsertAtSelection = ctx.cast()?;
        let range = ins.InsertTextAtSelection(ec, TF_IAS_QUERYONLY, &[])?;
        range.Collapse(ec, TF_ANCHOR_START)?;
        let mut moved = 0;
        range.ShiftStart(ec, -(want.len() as i32), &mut moved, std::ptr::null())?;
        let mut buf = vec![0u16; want.len() + 1];
        let mut n = 0u32;
        range.GetText(ec, 0, &mut buf, &mut n)?;
        let n = (n as usize).min(buf.len());
        Ok((buf[..n] == want[..]).then_some(range))
    }
}

/// Whether the document has `text` right before the caret, with nothing
/// selected (Backspace then deletes the selection).
pub(super) fn commit_before_caret(ctx: &ITfContext, ec: u32, text: &str) -> bool {
    selection_empty(ctx, ec) && range_before_caret(ctx, ec, text).ok().flatten().is_some()
}

fn selection_empty(ctx: &ITfContext, ec: u32) -> bool {
    unsafe {
        let mut sel = [TF_SELECTION::default()];
        let mut fetched = 0u32;
        if ctx
            .GetSelection(ec, TF_DEFAULT_SELECTION, &mut sel, &mut fetched)
            .is_err()
            || fetched == 0
        {
            return false;
        }
        std::mem::ManuallyDrop::into_inner(std::mem::take(&mut sel[0].range))
            .is_some_and(|range| range.IsEmpty(ec).is_ok_and(|empty| empty.as_bool()))
    }
}

fn delete_before_caret(ctx: &ITfContext, ec: u32, text: &str) -> Result<bool> {
    let Some(range) = range_before_caret(ctx, ec, text)? else {
        return Ok(false);
    };
    unsafe {
        range.SetText(ec, 0, &[])?;
        range.Collapse(ec, TF_ANCHOR_END)?;
        set_selection(ctx, ec, &range)?;
        Ok(true)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FieldKind {
    Normal,
    /// Japanese conversion is allowed, but nothing may be learned (a private
    /// browser window).
    NoLearn,
    /// A password or PIN field: keys pass through to the application.
    Password,
}

fn password_scopes(scopes: &[InputScope]) -> bool {
    scopes.iter().any(|s| {
        matches!(
            *s,
            IS_PASSWORD
                | IS_NUMERIC_PASSWORD
                | IS_NUMERIC_PIN
                | IS_ALPHANUMERIC_PIN
                | IS_ALPHANUMERIC_PIN_SET
        )
    })
}

fn private_scopes(scopes: &[InputScope]) -> bool {
    password_scopes(scopes) || scopes.contains(&IS_PRIVATE)
}

fn classify_scopes(scopes: &[InputScope]) -> FieldKind {
    if password_scopes(scopes) {
        FieldKind::Password
    } else if scopes.contains(&IS_PRIVATE) {
        FieldKind::NoLearn
    } else {
        FieldKind::Normal
    }
}

/// Whether a context with these compartment values refuses keyboard input.
///
/// `GUID_COMPARTMENT_KEYBOARD_DISABLED` is the password signal. Chromium also
/// sets `GUID_COMPARTMENT_EMPTYCONTEXT` on the same context, but Windows 11
/// UWP text fields set the empty-context compartment while they are empty, so
/// it must not be treated as a password by itself.
pub(super) fn compartments_disable_input(disabled: i32, _empty: i32) -> bool {
    disabled != 0
}

/// Whether the field at the selection is a password / PIN or a private
/// browser window (nothing there is learned).
pub(super) fn private_field(ctx: &ITfContext, ec: u32) -> Result<bool> {
    input_scopes(ctx, ec, private_scopes)
}

pub(super) fn field_kind(ctx: &ITfContext, ec: u32) -> Result<FieldKind> {
    input_scopes(ctx, ec, classify_scopes)
}

pub(super) fn feedback_field(ctx: &ITfContext, ec: u32) -> bool {
    input_scopes(ctx, ec, feedback_scopes).unwrap_or(false)
}

fn feedback_scopes(scopes: &[InputScope]) -> bool {
    !scopes.is_empty()
        && scopes
            .iter()
            .all(|s| matches!(*s, IS_DEFAULT | IS_HIRAGANA | IS_KATAKANA_FULLWIDTH))
}

fn input_scopes<T>(
    ctx: &ITfContext,
    ec: u32,
    classify: impl FnOnce(&[InputScope]) -> T,
) -> Result<T> {
    unsafe {
        let ins: ITfInsertAtSelection = ctx.cast()?;
        let range = ins.InsertTextAtSelection(ec, TF_IAS_QUERYONLY, &[])?;
        let value = ctx
            .GetAppProperty(&GUID_PROP_INPUTSCOPE)?
            .GetValue(ec, &range)?;
        // Ordinary editors often have no input scope set on the range.
        if value.is_empty() {
            return Ok(classify(&[]));
        }
        let scope: ITfInputScope = IUnknown::try_from(&value)?.cast()?;
        let mut list: *mut InputScope = std::ptr::null_mut();
        let mut n = 0u32;
        scope.GetInputScopes(&mut list, &mut n)?;
        if list.is_null() {
            return Ok(classify(&[]));
        }
        let value = classify(std::slice::from_raw_parts(list, n as usize));
        windows::Win32::System::Com::CoTaskMemFree(Some(list as *const std::ffi::c_void));
        Ok(value)
    }
}

#[cfg(test)]
#[test]
fn feedback_requires_explicit_non_sensitive_input_scopes() {
    assert!(feedback_scopes(&[IS_DEFAULT]));
    assert!(feedback_scopes(&[IS_HIRAGANA]));
    assert!(!feedback_scopes(&[]));
    assert!(!feedback_scopes(&[IS_DEFAULT, IS_PASSWORD]));
    assert!(!feedback_scopes(&[IS_PRIVATE]));
    assert!(!feedback_scopes(&[IS_ALPHANUMERIC_PIN_SET]));
}

#[cfg(test)]
#[test]
fn only_the_keyboard_disabled_compartment_passes_keys_through() {
    assert!(compartments_disable_input(1, 0));
    assert!(!compartments_disable_input(0, 1));
    assert!(compartments_disable_input(1, 1));
    assert!(!compartments_disable_input(0, 0));
}

#[cfg(test)]
#[test]
fn password_and_private_scopes_are_distinct() {
    assert_eq!(classify_scopes(&[IS_PASSWORD]), FieldKind::Password);
    assert_eq!(classify_scopes(&[IS_NUMERIC_PIN]), FieldKind::Password);
    assert_eq!(classify_scopes(&[IS_PRIVATE]), FieldKind::NoLearn);
    assert_eq!(
        classify_scopes(&[IS_PRIVATE, IS_PASSWORD]),
        FieldKind::Password
    );
    assert_eq!(classify_scopes(&[IS_DEFAULT]), FieldKind::Normal);
    assert_eq!(classify_scopes(&[]), FieldKind::Normal);
    assert!(private_scopes(&[IS_PRIVATE]));
    assert!(private_scopes(&[IS_PASSWORD]));
}

fn update_document_inner(
    this: &ComObject<TextService>,
    st: &mut State,
    ec: u32,
    ctx: &ITfContext,
) -> Result<()> {
    // A new composition: is this field private?
    if st.composition.is_none() {
        let opts = st.session.options;
        let consent = alpha_feedback::consent();
        let need_private = opts.private_fields || opts.show_typed_input;
        let need_feedback = consent.is_some();
        let scopes = (need_private || need_feedback)
            .then(|| {
                input_scopes(ctx, ec, |s| {
                    (private_scopes(s), feedback_scopes(s), classify_scopes(s))
                })
                .ok()
            })
            .flatten();
        let private = need_private.then(|| scopes.map(|(p, _, _)| p)).flatten();
        let kind = need_private.then(|| scopes.map(|(_, _, k)| k)).flatten();
        st.session.private = opts.private_fields && private == Some(true);
        // A settings reload can enable the preview during an existing
        // composition. Only allow it if we checked at composition start.
        st.typed_input_allowed = opts.show_typed_input && kind == Some(FieldKind::Normal);
        let eligible = need_feedback && scopes.is_some_and(|(_, f, _)| f);
        if consent.is_some() {
            alpha_feedback::note_field(if eligible {
                "対象"
            } else {
                "対象外(パスワード・PIN・プライベート欄か、種類を確認できない欄)"
            });
        }
        st.feedback_consent = consent.filter(|_| eligible);
    } else if st.feedback_consent.is_some() && !feedback_field(ctx, ec) {
        st.feedback_consent = None;
    }
    st.session.capture_feedback = st.feedback_consent.is_some();
    if let Some(undo) = st.session.take_undo() {
        // The caret moved or the text changed since: keep the document.
        if st.composition.is_some() || !delete_before_caret(ctx, ec, &undo).unwrap_or(false) {
            st.session.reset();
        }
    }
    let commit = st.session.take_commit();
    let pre = st.session.preedit();
    unsafe {
        let attr_prop = ctx.GetProperty(&GUID_PROP_ATTRIBUTE)?;
        if !commit.is_empty() {
            if st.session.reportable_commit().is_some()
                && private_field(ctx, ec).ok() != Some(false)
            {
                st.session.suppress_commit_report();
            }
            let comp = ensure_composition(this, st, ec, ctx)?;
            let range = comp.GetRange()?;
            let text: Vec<u16> = commit.encode_utf16().collect();
            range.SetText(ec, 0, &text)?;
            let _ = attr_prop.Clear(ec, &range);
            range.Collapse(ec, TF_ANCHOR_END)?;
            set_selection(ctx, ec, &range)?;
            if let Some(c) = read_left_context(ec, &range) {
                st.session.set_left_context(&c);
            }
            comp.EndComposition(ec)?;
            st.composition = None;
            if let Some(consent) = st.feedback_consent.take() {
                if alpha_feedback::consent().as_ref() != Some(&consent) {
                    alpha_feedback::note_skip(
                        "入力を始めた後に同意が変わったため記録しませんでした",
                    );
                } else if let Some((reading, text, original)) =
                    st.session.conversion_feedback(&commit)
                {
                    alpha_feedback::enqueue(consent, reading, text, original);
                } else {
                    alpha_feedback::note_skip(
                        "変換を伴わない確定(ひらがなのまま・予測候補など)か、入力欄を確認できなかったため記録しませんでした",
                    );
                }
            }
            st.session.capture_feedback = false;
        }
        if pre.text.is_empty() {
            st.feedback_consent = None;
            st.session.capture_feedback = false;
            if let Some(comp) = st.composition.take() {
                let range = comp.GetRange()?;
                range.SetText(ec, 0, &[])?;
                comp.EndComposition(ec)?;
            }
            if let Some(w) = &st.window {
                w.hide();
            }
            return Ok(());
        }
        let comp = ensure_composition(this, st, ec, ctx)?;
        let range = comp.GetRange()?;
        if let Some(c) = read_left_context(ec, &range) {
            st.session.set_left_context(&c);
        }
        let text: Vec<u16> = pre.text.encode_utf16().collect();
        range.SetText(ec, 0, &text)?;
        let _ = attr_prop.Clear(ec, &range);
        for &(s, e, attr) in &pre.spans {
            let r = sub_range(&range, ec, u16_at(&pre.text, s), u16_at(&pre.text, e))?;
            let atom = match attr {
                SpanAttr::Input => st.atoms[0],
                SpanAttr::Converted => st.atoms[1],
                SpanAttr::Focused => st.atoms[2],
            };
            let _ = attr_prop.SetValue(ec, &r, &VARIANT::from(atom));
        }
        let caret = u16_at(&pre.text, pre.caret);
        let caret_range = sub_range(&range, ec, caret, caret)?;
        set_selection(ctx, ec, &caret_range)?;

        refresh_candidates_with(this, st, ec, ctx, false, Some((&range, &pre, &caret_range)))?;
    }
    Ok(())
}

/// Looks taken for an unplaced composition, about a second in all.
const RELAYOUT_TRIES: u32 = 8;

pub(super) fn refresh_candidates(
    this: &ComObject<TextService>,
    st: &mut State,
    ec: u32,
    ctx: &ITfContext,
    retry: bool,
) -> Result<()> {
    refresh_candidates_with(this, st, ec, ctx, retry, None)
}

fn refresh_candidates_with(
    this: &ComObject<TextService>,
    st: &mut State,
    ec: u32,
    ctx: &ITfContext,
    retry: bool,
    known: Option<(&ITfRange, &sweet_engine::Preedit, &ITfRange)>,
) -> Result<()> {
    if !retry {
        st.relayout_tries = 0;
    }
    if st.window.as_ref().is_some_and(|window| !window.is_alive()) {
        crate::debug_log!("candidate window: destroyed; creating a replacement");
        this.window_hwnd.set(0);
        st.window = None;
    }
    let list = st.session.candidates();
    let input = (st.session.options.show_typed_input && st.typed_input_allowed)
        .then(|| st.session.typed_input_display());
    let input = input.as_deref().filter(|text| !text.is_empty());
    let Some(comp) = st
        .composition
        .as_ref()
        .filter(|_| list.is_some() || input.is_some())
    else {
        if let Some(w) = &st.window {
            // While typing, predictions may come back on the next key.
            if st.session.is_converting() {
                w.hide()
            } else {
                w.hide_soon()
            }
        }
        return Ok(());
    };
    let low_load =
        st.session.options.auto_low_load && sweet_engine::system_load::state().is_low_load();
    let show = |w: &crate::candidate_window::CandidateWindow, rc| {
        let options = &st.session.options;
        let look = crate::candidate_window::ListLook {
            gaming_mode: options.gaming_mode && !low_load,
            window_fade: options.window_fade && !low_load,
            font_family: &st.candidate_font,
            rows: crate::candidate_window::RowStyle {
                gap: options.candidate_row_gap as f32 / 10.0,
                separator: options.candidate_separator,
                accent_bar: options.candidate_accent_bar,
                accent_bar_width: options.candidate_accent_bar_width as f32 / 10.0,
                font_weight: options.candidate_font_weight,
            },
        };
        w.show(list.as_ref(), input, rc, &look);
    };
    let owned_range;
    let owned_pre;
    let owned_caret;
    let (range, pre, at_caret) = match known {
        Some((range, pre, caret_range)) => (range, pre, Some(caret_range)),
        None => {
            owned_range = unsafe { comp.GetRange()? };
            owned_pre = st.session.preedit();
            let caret = u16_at(&owned_pre.text, owned_pre.caret);
            owned_caret = sub_range(&owned_range, ec, caret, caret).ok();
            (&owned_range, &owned_pre, owned_caret.as_ref())
        }
    };
    let anchor = unsafe {
        ctx.GetActiveView()
            .ok()
            .and_then(|view| {
                let owner = view.GetWnd().ok().filter(|h| !h.is_invalid());
                // Follow the caret, as fcitx5 does with the client's cursor rectangle:
                // the list moves along while typing and stays at the end of the text
                // while moving between segments.
                let bounds = at_caret
                    .and_then(|r| range_bounds(&view, ec, r, owner))
                    .or_else(|| {
                        // Hosts that give no rectangle for an empty range: the right edge of
                        // the character before the caret.
                        let head = pre.text.get(..pre.caret)?;
                        let start = pre.caret - head.chars().next_back()?.len_utf8();
                        let caret = u16_at(&pre.text, pre.caret);
                        let before = sub_range(range, ec, u16_at(&pre.text, start), caret).ok()?;
                        let mut rc = range_bounds(&view, ec, &before, owner)?;
                        rc.left = rc.right;
                        Some(rc)
                    })
                    .or_else(|| {
                        let focused = pre
                            .spans
                            .iter()
                            .find(|span| span.2 == SpanAttr::Focused)
                            .copied();
                        let target = focused.and_then(|(start, end, _)| {
                            sub_range(range, ec, u16_at(&pre.text, start), u16_at(&pre.text, end))
                                .ok()
                        });
                        range_bounds(&view, ec, target.as_ref().unwrap_or(range), owner)
                    });
                bounds.map(|rc| (rc, owner))
            })
            .or_else(|| {
                let caret = gui_caret();
                crate::debug_log!(
                    "caret: no TSF text rect; Win32 caret {:?}",
                    caret.map(|(rc, w)| (crate::rect_text(rc), crate::window_text(w)))
                );
                caret
            })
    };
    crate::debug_log!(
        "caret: anchor {:?}, retry {retry}, tries {}, focus {}",
        anchor.map(|(rc, w)| (crate::rect_text(rc), crate::window_text(w))),
        st.relayout_tries,
        crate::window_text(Some(unsafe { GetFocus() }).filter(|h| !h.is_invalid()))
    );
    let Some((rc, owner)) = anchor else {
        // The host has not laid out the composition yet, and may not say
        // when it has: keep a showing list where it is and look again
        // shortly, then fall back to where the list was last shown.
        if st.window.is_none() {
            st.window = make_window(
                this,
                Some(unsafe { GetFocus() }).filter(|h| !h.is_invalid()),
            );
        }
        if let Some(w) = &st.window {
            st.relayout_tries += 1;
            if let Some(rc) = w.visible_anchor() {
                show(w, rc);
            } else if st.relayout_tries > RELAYOUT_TRIES
                && let Some(rc) = w.last_anchor()
            {
                show(w, rc);
            }
            if st.relayout_tries <= RELAYOUT_TRIES {
                crate::candidate_window::relayout_after(w.raw(), 25 * st.relayout_tries);
            }
        }
        return Ok(());
    };
    st.relayout_tries = 0;
    let owner = owner.or_else(|| Some(unsafe { GetFocus() }).filter(|h| !h.is_invalid()));
    if st.window.is_none() {
        st.window = make_window(this, owner);
    }
    if let Some(w) = &st.window {
        if let Some(owner) = owner {
            w.set_owner(owner);
        }
        show(w, rc);
    }
    Ok(())
}

/// Screen rectangle of the selection (caret) in `ctx`, and the window
/// that shows it.
pub(super) unsafe fn document_caret(ec: u32, ctx: &ITfContext) -> Option<(RECT, Option<HWND>)> {
    unsafe {
        let mut sel = [TF_SELECTION::default()];
        let mut fetched = 0u32;
        ctx.GetSelection(ec, TF_DEFAULT_SELECTION, &mut sel, &mut fetched)
            .ok()?;
        if fetched == 0 {
            return None;
        }
        let range = std::mem::ManuallyDrop::into_inner(std::mem::take(&mut sel[0].range))?;
        let view = ctx.GetActiveView().ok()?;
        let owner = view.GetWnd().ok().filter(|h| !h.is_invalid());
        Some((range_bounds(&view, ec, &range, owner)?, owner))
    }
}

fn range_bounds(
    view: &ITfContextView,
    ec: u32,
    range: &ITfRange,
    owner: Option<HWND>,
) -> Option<RECT> {
    unsafe {
        let mut rc = RECT::default();
        let mut clipped = BOOL(0);
        if let Err(e) = view.GetTextExt(ec, range, &mut rc, &mut clipped) {
            crate::debug_log!("caret: GetTextExt failed: {e}");
            return None;
        }
        // A clipped range (partly scrolled out of view) still places the list.
        if rc.bottom <= rc.top || rc.right < rc.left {
            crate::debug_log!(
                "caret: GetTextExt gave an empty rect {} (clipped {})",
                crate::rect_text(rc),
                clipped.as_bool()
            );
            return None;
        }
        // Ignore bogus coordinates from hosts that have not laid out the text.
        if let Some((w, wr)) = owner.and_then(view_bounds)
            && (rc.left < wr.left - 8
                || rc.left > wr.right + 8
                || rc.bottom < wr.top - 8
                || rc.top > wr.bottom + 8)
        {
            crate::debug_log!(
                "caret: GetTextExt rect {} is outside the view window {} {}",
                crate::rect_text(rc),
                crate::rect_text(wr),
                crate::window_text(Some(w))
            );
            return None;
        }
        Some(rc)
    }
}

/// The screen rectangle that text in the view window `w` should fall in,
/// and the window it belongs to. UWP apps such as Sticky Notes report an
/// empty input-site window, so the top-level window is used instead; with
/// no usable rectangle, nothing is checked.
fn view_bounds(w: HWND) -> Option<(HWND, RECT)> {
    use windows::Win32::UI::WindowsAndMessaging::{GA_ROOT, GetAncestor, GetWindowRect};
    let usable = |w: HWND| {
        let mut wr = RECT::default();
        unsafe { GetWindowRect(w, &mut wr) }
            .is_ok()
            .then_some(wr)
            .filter(|wr| wr.right > wr.left && wr.bottom > wr.top)
            .map(|wr| (w, wr))
    };
    usable(w).or_else(|| {
        let root = unsafe { GetAncestor(w, GA_ROOT) };
        (!root.is_invalid() && root != w)
            .then_some(root)
            .and_then(usable)
    })
}

/// The Win32 caret of this thread (apps without TSF text ranges).
pub(super) fn gui_caret() -> Option<(RECT, Option<HWND>)> {
    use windows::Win32::Graphics::Gdi::ClientToScreen;
    use windows::Win32::System::Threading::GetCurrentThreadId;
    use windows::Win32::UI::WindowsAndMessaging::{GUITHREADINFO, GetGUIThreadInfo};
    unsafe {
        let mut gi = GUITHREADINFO {
            cbSize: std::mem::size_of::<GUITHREADINFO>() as u32,
            ..Default::default()
        };
        GetGUIThreadInfo(GetCurrentThreadId(), &mut gi).ok()?;
        if gi.hwndCaret.is_invalid() {
            return None;
        }
        let mut tl = POINT {
            x: gi.rcCaret.left,
            y: gi.rcCaret.top,
        };
        let mut br = POINT {
            x: gi.rcCaret.right,
            y: gi.rcCaret.bottom,
        };
        let _ = ClientToScreen(gi.hwndCaret, &mut tl);
        let _ = ClientToScreen(gi.hwndCaret, &mut br);
        Some((
            RECT {
                left: tl.x,
                top: tl.y,
                right: br.x,
                bottom: br.y,
            },
            Some(gi.hwndCaret),
        ))
    }
}
