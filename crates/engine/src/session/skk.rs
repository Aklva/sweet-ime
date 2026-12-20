//! Optional desktop key handling. Probing a key must never change the session.
#[cfg(test)]
mod tests;

use super::{ConverterApi, Key, Session};
use crate::keymap::{Action, Chord, Keymap};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    Standard(Action),
    Consume,
    Alphabet(bool),
    Insert(char),
    CancelConversion,
}

impl super::Composing {
    // Derive runs from the edited reading so movement and deletion cannot
    // leave stale byte offsets behind.
    pub(super) fn literal_spans(text: &str) -> Vec<(usize, usize, &str)> {
        let mut spans = Vec::new();
        let mut start = None;
        for (i, c) in text.char_indices() {
            if c.is_ascii() {
                start.get_or_insert(i);
            } else if let Some(from) = start.take() {
                spans.push((from, i, &text[from..i]));
            }
        }
        if let Some(from) = start {
            spans.push((from, text.len(), &text[from..]));
        }
        spans
    }
}

impl Session {
    /// Restore only the input mode of an idle, newly activated context.
    pub fn restore_alphabet(&mut self, alphabet: bool) {
        if !self.is_active() {
            self.alphabet = alphabet;
        }
    }

    pub fn alphabet(&self) -> bool {
        self.alphabet
    }

    /// None passes the event through. Resolve bindings before translating text
    /// so TSF need not touch the keyboard layout for mapped or control keys.
    pub fn desktop_input(
        &self,
        map: &Keymap,
        chord: Chord,
        character: impl FnOnce() -> Option<char>,
    ) -> Option<Input> {
        let active = self.is_active();
        let mapped = map.lookup_in(chord, active, self.is_converting());
        if let Some(action) = mapped {
            // The normal Space action starts conversion in kana mode only.
            if self.alphabet
                && !chord.ctrl
                && !chord.alt
                && chord.vk == 0x20
                && matches!(action, Action::Key(Key::Space | Key::HalfSpace))
            {
                return active.then_some(Input::Insert(' '));
            }
            if self.alphabet
                && !active
                && !chord.ctrl
                && !chord.shift
                && !chord.alt
                && matches!(chord.vk, 0x08 | 0x0D | 0x2E)
                && matches!(
                    action,
                    Action::Key(Key::Backspace | Key::Delete | Key::Enter)
                )
            {
                return None;
            }
            return Some(Input::Standard(action));
        }
        let key = |k| Some(Input::Standard(Action::Key(k)));
        if chord == Chord::ctrl(0x4A) {
            return if self.alphabet {
                Some(Input::Alphabet(false))
            } else if active {
                key(Key::Enter)
            } else {
                Some(Input::Consume)
            };
        }
        if !self.alphabet && active && chord == Chord::ctrl(0x47) {
            let Some(cv) = &self.conv else {
                return key(Key::Escape);
            };
            if cv
                .segs
                .get(cv.focus)
                .is_some_and(|s| s.selected > 0 && s.selected < s.cands.len())
            {
                return key(Key::Up);
            }
            return Some(Input::CancelConversion);
        }
        if chord.ctrl || chord.alt {
            return None;
        }
        let c = character()?;
        if self.alphabet {
            return (active && (c.is_ascii_graphic() || c == ' ')).then_some(Input::Insert(c));
        }
        if active && !chord.shift && c == 'q' {
            return key(Key::ToKatakana);
        }
        if !chord.shift && c == 'l' && !self.comp.composer.continues_with('l') {
            return Some(Input::Alphabet(true));
        }
        key(Key::typed(c, chord.shift)?)
    }

    pub fn handle_desktop(&mut self, conv: &dyn ConverterApi, input: Input) -> bool {
        match input {
            Input::Standard(Action::Key(key)) => return self.handle(conv, key),
            Input::Standard(_) => return false,
            Input::Consume => return true,
            Input::Alphabet(on) => {
                self.alphabet = on;
                if on {
                    // Discard the candidate selection, keeping the original
                    // reading and caret. In particular do not commit a prefix.
                    self.conv = None;
                    self.comp.settle();
                    self.comp.literal = false;
                }
            }
            Input::Insert(c) => {
                self.conv = None;
                self.comp.mixed = true;
                self.comp.before.push(c);
                self.comp.raw.clear();
            }
            Input::CancelConversion => {
                // Skip Escape's window-only step and retain the original
                // composer, including pending n and the insertion point.
                self.conv = None;
                self.comp.live_off = true;
            }
        }
        self.cancel_simeji();
        self.last_commit = None;
        self.note_restriction();
        self.refresh(conv);
        if input == Input::CancelConversion {
            self.comp.suggestions.clear();
        }
        true
    }
}
