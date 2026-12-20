//! Platform-independent input session: turns key events into preedit,
//! candidate list and commit text. Frontends (TSF, fcitx5) only translate
//! keys and render the resulting state.

use crate::converter::ConverterApi;
use crate::english;
use crate::romaji::{self, Composer};
use crate::special;
use crate::width;

mod conversion;
mod live;
pub(crate) mod options;
pub mod skk;
mod url;

use conversion::{Converting, SegState, SegmentSource};
use live::{LiveConversion, LiveTypo};
pub use options::{
    AnimationSpeed, AppIconStyle, AutoCommitSymbol, AutoCommitSymbols, CandidateFontWeight,
    CandidateNumberLabelStyle, ModeIconStyle, Options, PunctuationStyle, ReadingColor,
    TypedInputStyle,
};

const MIN_KANA_TYPO_KEYS: usize = 8;
const KANA_TYPO_MARGIN: i32 = 3200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Key {
    Char(char),
    /// Cycle the kana before the caret through its small and voiced forms.
    KanaVariant,
    /// Select a specific form of the kana before the caret.
    KanaForm(KanaForm),
    /// A letter typed with Shift held, which starts a temporary English word.
    ShiftedLetter(char),
    Space,
    /// Commits active text and inserts an ASCII space.
    HalfSpace,
    Enter,
    Backspace,
    Delete,
    Escape,
    Tab,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    PageUp,
    PageDown,
    /// Ctrl+Backspace removes the last segment regardless of focus.
    DeleteSegment,
    /// Shift+Left / Shift+Right: shrink / extend the focused segment.
    ShrinkSegment,
    ExtendSegment,
    /// F6..F10 style conversions.
    ToHiragana,
    ToKatakana,
    ToHalfKatakana,
    ToFullAscii,
    ToHalfAscii,
    /// Cycles the reading through katakana, half-width katakana and
    /// hiragana on repeated presses (Microsoft IME's 無変換).
    KanaCycle,
    /// Right after a commit: remove the committed text and edit its
    /// reading again (see [`Session::take_undo`]).
    UndoCommit,
    /// Backspace right after committing a reading that still has letters
    /// romaji did not turn into kana (とーkん for トークン typed as to-kn):
    /// takes the commit back like [`Key::UndoCommit`] and deletes its last
    /// key, so the next keys can complete the romaji (see
    /// [`Session::backspace_reopens`]).
    ReopenCommit,
    /// Right after a commit: report it as the conversion wanted for its
    /// reading (see [`Session::take_report`]).
    ReportCommit,
}

impl Key {
    /// The key for the printable ASCII character `c` a frontend got from the
    /// keyboard layout, `None` for anything else (controls, space, non-ASCII),
    /// which the application keeps. A letter typed with `shift` starts an
    /// English word.
    pub fn typed(c: char, shift: bool) -> Option<Self> {
        if !c.is_ascii_graphic() {
            return None;
        }
        Some(if shift && c.is_ascii_alphabetic() {
            Self::ShiftedLetter(c)
        } else {
            Self::Char(c)
        })
    }

    /// Whether the key starts a composition when none is active. Other keys
    /// belong to the application until then.
    pub fn starts_composition(self) -> bool {
        matches!(
            self,
            Self::Char(_) | Self::ShiftedLetter(_) | Self::Space | Self::HalfSpace
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KanaForm {
    Small = 1,
    Voiced = 2,
    SemiVoiced = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpanAttr {
    /// Unconverted input.
    Input,
    /// Converted, not focused.
    Converted,
    /// Converted and focused.
    Focused,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Preedit {
    pub text: String,
    /// Caret position in bytes.
    pub caret: usize,
    /// (start, end, attr) in bytes.
    pub spans: Vec<(usize, usize, SpanAttr)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListKind {
    /// Conversion candidates for the focused segment.
    Conversion,
    /// Predictions shown while typing (Tab to pick).
    Suggestion,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateList {
    pub items: Vec<String>,
    pub selected: usize,
    pub page_size: usize,
    pub kind: ListKind,
}

impl CandidateList {
    pub fn page_start(&self) -> usize {
        let size = self.page_size.max(1);
        self.selected / size * size
    }
}

/// Candidate strings borrowed from the current session.
pub struct CandidateListRef<'a> {
    pub items: &'a [String],
    pub selected: usize,
    pub page_size: usize,
    pub kind: ListKind,
}

impl CandidateListRef<'_> {
    pub fn page_start(&self) -> usize {
        let size = self.page_size.max(1);
        self.selected / size * size
    }

    pub fn page(&self) -> &[String] {
        let start = self.page_start();
        let end = (start + self.page_size).min(self.items.len());
        &self.items[start..end]
    }
}

#[derive(Default)]
struct Composing {
    before: String,
    composer: Composer,
    after: String,
    raw: String,
    /// Store a temporary English word verbatim in before/after.
    literal: bool,
    /// Settled ASCII in a mixed reading is verbatim, including stranded
    /// consonants flushed at the alphabet boundary.
    mixed: bool,
    live: Option<LiveConversion>,
    /// `live` shows the typed keys as an English word (see `Composing::english`).
    live_english: bool,
    /// `live` already includes the pending keys: they end an English word
    /// ("kyouhalinux" shows 今日はLinux, not 今日はぃぬx).
    live_pending: bool,
    /// Live conversion turned off until this composition is committed or cancelled.
    live_off: bool,
    /// The last background-refined live conversion. While the reading only
    /// grows, its text is kept so the display doesn't flip between the
    /// lattice and the refined result on every keystroke.
    refined: Option<LiveConversion>,
    live_typo: Option<LiveTypo>,
    suggestions: Vec<String>,
    typo_suggestion: Option<crate::typo::Correction>,
    /// Keys of this composition were typed while restricted, so it stays
    /// restricted until it ends even if private mode is turned off.
    private: bool,
}

impl Composing {
    fn kana(&self) -> String {
        if self.composer.pending().is_empty() {
            if self.before.is_empty() && self.after.is_empty() {
                return self.composer.kana().to_owned();
            }
            return format!("{}{}{}", self.before, self.composer.kana(), self.after);
        }
        let mut c = self.composer.clone();
        c.flush();
        format!("{}{}{}", self.before, c.kana(), self.after)
    }
    fn settle(&mut self) {
        self.live_typo = None;
        self.composer.flush();
        self.before.push_str(self.composer.kana());
        self.composer.clear();
    }

    fn change_kana_variant(&mut self, form: Option<KanaForm>) -> bool {
        // Base, small, voiced, half-voiced. Spaces indicate unavailable forms.
        const VARIANTS: &[&str] = &[
            "あぁ  ",
            "いぃ  ",
            "うぅゔ ",
            "えぇ  ",
            "おぉ  ",
            "か が ",
            "き ぎ ",
            "く ぐ ",
            "け げ ",
            "こ ご ",
            "さ ざ ",
            "し じ ",
            "す ず ",
            "せ ぜ ",
            "そ ぞ ",
            "た だ ",
            "ち ぢ ",
            "つっづ ",
            "て で ",
            "と ど ",
            "は ばぱ",
            "ひ びぴ",
            "ふ ぶぷ",
            "へ べぺ",
            "ほ ぼぽ",
            "やゃ  ",
            "ゆゅ  ",
            "よょ  ",
            "わゎ  ",
        ];
        if self.literal || !self.composer.pending().is_empty() {
            return false;
        }
        let Some(kana) = self
            .composer
            .kana()
            .chars()
            .next_back()
            .or_else(|| self.before.chars().next_back())
        else {
            return false;
        };
        let Some(group) = VARIANTS
            .iter()
            .find(|group| kana != ' ' && group.contains(kana))
        else {
            return false;
        };
        let next = match form {
            Some(form) => group.chars().nth(form as usize),
            None => group
                .chars()
                .chain(group.chars())
                .skip_while(|&ch| ch != kana)
                .skip(1)
                .find(|&ch| ch != ' '),
        };
        let Some(next) = next.filter(|&ch| ch != ' ' && ch != kana) else {
            return false;
        };
        self.settle();
        self.before.pop();
        self.before.push(next);
        self.raw.clear();
        true
    }

    fn resume_romaji(&mut self) {
        if !self.mixed && self.composer.is_empty() {
            // Moving the caret flushed the composer. Let a stranded key
            // immediately before the caret combine with the next letter.
            let start = self
                .before
                .trim_end_matches(|ch: char| ch.is_ascii_alphabetic())
                .len();
            self.composer.push_str(&self.before[start..]);
            self.before.truncate(start);
        }
    }
    fn is_empty(&self) -> bool {
        self.before.is_empty() && self.composer.is_empty() && self.after.is_empty()
    }

    /// Types `c` as is into an unfinished emoji shortcode at the caret
    /// (`:hugging_f`). Returns false for a key that cannot continue it,
    /// after giving the name back to romaji.
    fn continue_shortcode(&mut self, c: char, halfwidth_symbols: bool) -> bool {
        if !self.after.is_empty()
            || !self.composer.is_empty()
            || self.mixed
            || special::open_shortcode(&self.before).is_none()
        {
            return false;
        }
        if c == ':' || special::is_shortcode_char(c) {
            self.before.push(c);
            self.raw.push(c);
            return true;
        }
        self.reopen_shortcode(halfwidth_symbols);
        false
    }

    /// Lets a `:` (or full-width `：`) just typed start an emoji shortcode, so
    /// the name after it stays in ASCII.
    fn start_shortcode(&mut self) {
        if !self.after.is_empty() {
            return;
        }
        let kana = self.kana();
        if let Some(prefix) = kana.strip_suffix('：') {
            let normalized = format!("{prefix}:");
            if let Some(last) = normalized.len().checked_sub(1)
                && special::open_shortcode(&normalized) == Some(last)
            {
                self.settle();
                if self.before.ends_with('：') {
                    self.before.pop();
                    self.before.push(':');
                }
            }
            return;
        }
        if let Some(last) = kana.len().checked_sub(1)
            && special::open_shortcode(&kana) == Some(last)
        {
            self.settle();
        }
    }

    /// Gives the name of an unfinished shortcode back to romaji
    /// (`:chuui` -> `:ちゅうい`). When no name followed the colon and
    /// `halfwidth_symbols` is off, restores the trailing `:` to `：`.
    /// Returns whether the composition changed.
    fn reopen_shortcode(&mut self, halfwidth_symbols: bool) -> bool {
        if self.mixed || !self.after.is_empty() || !self.composer.is_empty() {
            return false;
        }
        let Some(start) = special::open_shortcode(&self.before) else {
            return false;
        };
        let name = self.before.split_off(start + 1);
        if name.is_empty() {
            if !halfwidth_symbols && self.before.ends_with(':') {
                self.before.pop();
                self.before.push('：');
                return true;
            }
            return false;
        }
        self.composer.push_str(&name);
        true
    }

    fn live_composer(&self) -> &Composer {
        self.live_typo
            .as_ref()
            .map_or(&self.composer, |fix| &fix.composer)
    }

    fn live_kana(&self) -> String {
        self.live_typo
            .as_ref()
            .map_or_else(|| self.kana(), LiveTypo::kana)
    }

    /// Whether `raw` holds the keys of the whole composition, in order.
    fn raw_spells(&self, reading: &str) -> bool {
        self.before.is_empty() && self.after.is_empty() && romaji::to_hiragana(&self.raw) == reading
    }

    fn bundled_candidates(&self, reading: &str) -> Option<Vec<String>> {
        // "amazon" is also the reading あまぞん: katakana first there.
        if !self.raw_spells(reading) || english::katakana_name(reading).is_some() {
            return None;
        }
        let mut candidates = Vec::new();
        for (spelling, kana) in english::matching_spellings(&self.raw) {
            for surface in std::iter::once(spelling).chain(kana) {
                if !candidates.iter().any(|c| c == surface) {
                    candidates.push(surface.to_owned());
                }
            }
        }
        (!candidates.is_empty()).then_some(candidates)
    }

    /// The typed keys as an English word, for keys that are not romaji
    /// ("github" would otherwise read ぎtふb): a bundled spelling, or the
    /// keys themselves unless `corrected` (a typo fix reads as Japanese).
    fn english(&self, reading: &str, corrected: bool, listed: bool) -> Option<String> {
        if !self.raw.bytes().all(|b| b.is_ascii_alphabetic()) {
            return None;
        }
        // Japanese followed by laughter (くさwww), not one word. One w
        // ends English words (show reads しょw).
        let body = reading.trim_end_matches('w');
        if reading.len() - body.len() >= 2
            && !body.is_empty()
            && !body.bytes().any(|b| b.is_ascii_alphabetic())
        {
            return None;
        }
        if let Some(c) = self.bundled_candidates(reading) {
            return c.into_iter().next();
        }
        // A word, not Japanese after a stray letter ("vrchatdeasobu" reads
        // vrちゃtであそぶ): little kana follows the last letter that isn't romaji.
        // Likewise little kana comes before the first one: "kyouhadisc"
        // is Japanese followed by a word being typed, not one word.
        let tail = reading
            .chars()
            .rev()
            .take_while(|c| !c.is_ascii_alphabetic())
            .count();
        let lead = reading
            .chars()
            .take_while(|c| !c.is_ascii_alphabetic())
            .count();
        (!corrected
            && tail <= 2
            && lead <= 2
            && self.raw_spells(reading)
            && !english::has_bundled_part(reading)
            && !(listed && english::has_listed_part(&self.raw, reading)))
        .then(|| self.raw.clone())
    }

    fn backspace(&mut self) {
        if let Some(fix) = &self.live_typo {
            if self.raw.len() > fix.prefix_len {
                self.raw.pop();
                self.composer.clear();
                self.composer.push_str(&self.raw);
                return;
            }
            self.live_typo = None;
        }
        // Delete a key from a mixed spelling. Replaying the remainder can
        // reopen a consonant that the deleted key made the composer emit.
        let mixed = self
            .composer
            .kana()
            .bytes()
            .any(|b| b.is_ascii_alphabetic())
            || (self.composer.pending() != "n"
                && self
                    .composer
                    .pending()
                    .bytes()
                    .any(|b| b.is_ascii_alphabetic()));
        if mixed
            && self.raw.ends_with(|ch: char| ch.is_ascii_alphabetic())
            && self.raw_spells(&self.kana())
        {
            // ん typed as nn goes with both keys: deleting it from とーkん
            // leaves the k waiting for a vowel, not a lone n.
            if self.composer.pending().is_empty()
                && self.composer.kana().ends_with('ん')
                && self.raw.ends_with("nn")
            {
                self.raw.pop();
            }
            self.raw.pop();
            self.composer.clear();
            self.composer.push_str(&self.raw);
        } else {
            if !self.composer.backspace() {
                self.before.pop();
            }
            self.raw.pop();
        }
    }

    fn typo_input(&self, reading: &str) -> Option<&str> {
        // Once the caret splits the composition, the raw keys may be out of order.
        if !self.before.is_empty()
            || !self.after.is_empty()
            || !(5..=96).contains(&self.raw.len())
            || !self.raw.bytes().all(|b| {
                b.is_ascii_lowercase() || matches!(b, b'-' | b'\'' | b',' | b'.' | b'?' | b'!')
            })
            || romaji::to_hiragana(&self.raw) != reading
        {
            return None;
        }
        let kana = reading.chars().filter(|c| matches!(c, 'ぁ'..='ゖ')).count();
        let letters = reading.bytes().filter(u8::is_ascii_alphabetic).count();
        (kana >= 2 && letters <= 3).then_some(&self.raw)
    }
}

/// Whether a repair would overwrite a registered word or an English spelling.
/// Only the words overlapping the affected span count.
fn explicit_spelling_overrides(conv: &dyn ConverterApi, original: &str, repaired: &str) -> bool {
    if original == repaired {
        return false;
    }
    let start: usize = original
        .chars()
        .zip(repaired.chars())
        .take_while(|(a, b)| a == b)
        .map(|(ch, _)| ch.len_utf8())
        .sum();
    let tail: usize = original[start..]
        .chars()
        .rev()
        .zip(repaired[start..].chars().rev())
        .take_while(|(a, b)| a == b)
        .map(|(ch, _)| ch.len_utf8())
        .sum();
    let end = original.len() - tail;
    conv.convert(original, &[], 1).first().is_some_and(|best| {
        let mut offset = 0;
        best.segments
            .iter()
            .flat_map(|segment| &segment.words)
            .any(|word| {
                let word_start = offset;
                offset += word.reading.len();
                word_start < end
                    && start < offset
                    && (word.user
                        || english::is_spelling(&word.reading, &word.surface)
                        || (word.learned && english::typed_word(&word.reading, &word.surface)))
            })
    })
}

/// Particles that end a word typed after Shift at Space or Enter
/// ("Googleha" -> Google + は).
const PARTICLES: &[&str] = &[
    "は", "が", "を", "に", "で", "の", "と", "も", "へ", "や", "か", "って", "から", "まで",
    "より",
];

/// Other short endings that end a word typed after Shift at Space or Enter
/// ("Macdayo" -> Mac + だよ, "Applesan" -> Apple + さん).
const ENDINGS: &[&str] = &[
    "です",
    "でした",
    "だ",
    "だよ",
    "だね",
    "だった",
    "じゃ",
    "さん",
    "くん",
    "ちゃん",
    "など",
    "とか",
    "なら",
    "だけ",
    "しか",
    "でも",
    "には",
    "では",
    "とは",
    "にも",
    "ね",
    "よ",
];

pub struct Session {
    alphabet: bool,
    comp: Composing,
    conv: Option<Converting>,
    commit: String,
    pub page_size: usize,
    pub options: Options,
    /// The text field is private (a password, a private browser window):
    /// nothing typed there is learned. Set by the frontend.
    pub private: bool,
    /// Set by frontends after opt-in and a positive field privacy check.
    pub capture_feedback: bool,
    /// Text before the composition (for context-aware conversion).
    left_context: String,
    /// The last commit, while the next key may still take it back.
    last_commit: Option<LastCommit>,
    /// A commit just taken back (see [`Session::take_undo`]).
    undo: Option<String>,
    /// A commit just reported (see [`Session::take_report`]).
    report: Option<crate::reports::Report>,
    /// Feedback to use in place of the pre-key snapshot after a candidate pick.
    pending_feedback: Option<CommitFeedback>,
    /// Reading/raw adjustment when auto-commit-on-punctuation commits a keystroke
    /// after appending its triggering symbol.
    pending_commit_edit: Option<AutoCommitReading>,
    simeji_request: Option<u64>,
}

enum AutoCommitReading {
    /// Replace the pre-key reading and raw keys (composing -> punctuation, or empty -> symbol).
    Replace { kana: String, raw: String },
    /// Append the auto-committed symbol to a conversion committed earlier in the same keystroke.
    Append { symbol: char, raw: String },
}

struct CommitSnapshot {
    kana: String,
    raw: String,
    literal: bool,
    commit_start: usize,
    restricted: bool,
    feedback: CommitFeedback,
}

enum CommitFeedback {
    Ineligible,
    Eligible { original_candidate: Option<String> },
}

impl CommitFeedback {
    fn capture(allowed: bool, conversion: Option<&Converting>) -> Self {
        if !allowed
            || conversion.is_some_and(|cv| {
                cv.segs.iter().any(|seg| {
                    seg.source != SegmentSource::Conversion || seg.cloud.contains(&seg.selected)
                })
            })
        {
            return Self::Ineligible;
        }
        let original_candidate = conversion
            .filter(|cv| cv.segs.iter().any(|seg| seg.selected != 0))
            .map(|cv| cv.segs.iter().map(|seg| seg.cands[0].as_str()).collect());
        Self::Eligible { original_candidate }
    }
}

/// What a commit replaced, to restore it.
struct LastCommit {
    text: String,
    kana: String,
    raw: String,
    literal: bool,
    reportable: bool,
    /// The composition was typed under restriction (see `Composing::private`).
    private: bool,
    feedback: CommitFeedback,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Session {
    pub fn new() -> Self {
        Self {
            alphabet: false,
            comp: Composing::default(),
            conv: None,
            commit: String::new(),
            page_size: 9,
            options: Options::default(),
            private: false,
            capture_feedback: false,
            left_context: String::new(),
            last_commit: None,
            undo: None,
            report: None,
            pending_feedback: None,
            pending_commit_edit: None,
            simeji_request: None,
        }
    }

    pub fn is_active(&self) -> bool {
        !self.comp.is_empty() || self.conv.is_some()
    }

    /// Whether the numeric keypad key `vk` should reach the application
    /// unchanged: [`Options::numpad_direct`] with no reading in progress.
    /// While a reading is active the key still joins it (1じ -> 1時).
    pub fn numpad_passes_through(&self, vk: u16) -> bool {
        self.options.numpad_direct && !self.is_active() && crate::keymap::is_numpad_key(vk)
    }

    /// Whether nothing typed may be learned, reported or sent anywhere: a
    /// password/private field, or the user's private mode.
    fn is_restricted(&self) -> bool {
        self.private || self.options.private_mode || self.comp.private
    }

    /// Marks the active composition as restricted while keys are typed
    /// under restriction.
    fn note_restriction(&mut self) {
        if (self.private || self.options.private_mode) && self.is_active() {
            self.comp.private = true;
        }
    }

    /// Whether a conversion (Space) is in progress, as opposed to typing.
    pub fn is_converting(&self) -> bool {
        self.conv.is_some()
    }

    /// The original kana reading, including while the candidate list is open.
    pub fn simeji_reading(&self) -> Option<String> {
        (!self.comp.literal && self.is_active() && !self.is_restricted())
            .then(|| self.comp.kana())
            .filter(|reading| {
                (2..=32).contains(&reading.chars().count())
                    && reading.chars().all(|ch| matches!(ch, 'ぁ'..='ゖ' | 'ー'))
            })
    }

    /// Applies this session's punctuation and symbol width to composers until dropped.
    fn punctuation_scope(&self) -> romaji::PunctuationScope {
        romaji::PunctuationScope::enter_with(
            self.options.punctuation_style,
            self.options.halfwidth_symbols,
        )
    }

    pub fn cancel_simeji(&mut self) {
        self.simeji_request = None;
    }

    /// Original keystrokes, or a romaji rendering of the current reading
    /// if a mid-composition edit invalidated their mapping to the text.
    pub fn typed_input(&self) -> std::borrow::Cow<'_, str> {
        let _punctuation = self.punctuation_scope();
        let c = &self.comp;
        let reading = c.kana();
        if !c.raw.is_empty() && c.raw.is_ascii() && romaji::to_hiragana(&c.raw) == reading {
            std::borrow::Cow::Borrowed(&c.raw)
        } else {
            std::borrow::Cow::Owned(romaji::display_romaji(&reading))
        }
    }

    /// The text shown when `show_typed_input` is enabled: either the romaji
    /// keystrokes or the hiragana reading (`typed_input_style`).
    pub fn typed_input_display(&self) -> std::borrow::Cow<'_, str> {
        match self.options.typed_input_style {
            TypedInputStyle::Romaji => self.typed_input(),
            TypedInputStyle::Reading => {
                let _punctuation = self.punctuation_scope();
                std::borrow::Cow::Owned(self.comp.kana())
            }
        }
    }

    /// Sets the document text preceding the composition, bounded to the most recent tail.
    pub fn set_left_context(&mut self, text: &str) {
        self.left_context.clear();
        append_left_context(&mut self.left_context, text);
    }

    /// Text committed since the last call.
    pub fn take_commit(&mut self) -> String {
        std::mem::take(&mut self.commit)
    }

    pub fn reset(&mut self) {
        self.cancel_simeji();
        self.comp = Composing::default();
        self.conv = None;
        self.last_commit = None;
        self.undo = None;
        self.report = None;
        self.pending_commit_edit = None;
    }

    /// Commits the composition as Enter would, or the conversion as shown
    /// (used when focus is lost or the IME is turned off). Pending romaji
    /// resolves to kana instead of staying as typed ("にほn" -> "にほん").
    /// Without a converter, the reading is committed without converting the
    /// resolved kana again.
    pub fn commit_all(&mut self, conv: Option<&dyn ConverterApi>) {
        let _punctuation = self.punctuation_scope();
        if self.conv.is_none()
            && self.options.emoji
            && !self.comp.literal
            && self.comp.reopen_shortcode(self.options.halfwidth_symbols)
        {
            match conv {
                Some(conv) => self.refresh(conv),
                None => self.comp.live = None,
            }
        }
        let text = if self.conv.is_some() {
            self.preedit().text
        } else {
            self.enter_text(conv)
        };
        self.commit.push_str(&text);
        self.reset();
    }

    /// What Enter commits while composing: exactly what is shown, unless
    /// pending romaji resolves to more kana, which is converted again.
    fn enter_text(&self, conv: Option<&dyn ConverterApi>) -> String {
        let kana = self.comp.live_kana();
        match &self.comp.live {
            Some(live)
                if self.comp.live_english
                    || self.comp.live_pending
                    || self.comp.live_composer().pending().is_empty() =>
            {
                live.surface.clone()
            }
            Some(live) if self.comp.mixed => {
                let tail = kana.strip_prefix(&live.reading).unwrap_or_default();
                format!("{}{tail}", live.surface)
            }
            Some(_) => conv
                .and_then(|conv| {
                    if !self.left_context.is_empty() && !conv.has_reranker() {
                        conv.convert_best(&kana, &[], &self.left_context)
                            .into_iter()
                            .next()
                    } else {
                        conv.convert(&kana, &[], 1).into_iter().next()
                    }
                    .map(|r| r.surface())
                })
                .unwrap_or(kana),
            None => kana,
        }
    }

    pub fn preedit(&self) -> Preedit {
        if let Some(cv) = &self.conv {
            let mut p = Preedit::default();
            for (i, s) in cv.segs.iter().enumerate() {
                let st = p.text.len();
                p.text.push_str(&s.cands[s.selected]);
                let attr = if i == cv.focus {
                    SpanAttr::Focused
                } else {
                    SpanAttr::Converted
                };
                p.spans.push((st, p.text.len(), attr));
            }
            p.caret = p.text.len();
            return p;
        }
        let c = &self.comp;
        if let Some(live) = &c.live {
            // An English word already includes the pending keys.
            let pending = if c.live_english || c.live_pending {
                ""
            } else {
                c.live_composer().pending()
            };
            let text = format!("{}{}", live.surface, pending);
            let spans = if text.is_empty() {
                vec![]
            } else {
                vec![(0, text.len(), SpanAttr::Input)]
            };
            return Preedit {
                caret: text.len(),
                text,
                spans,
            };
        }
        let preedit = c.composer.preedit();
        let text = format!("{}{}{}", c.before, preedit, c.after);
        let caret = c.before.len() + preedit.len();
        let spans = if text.is_empty() {
            vec![]
        } else {
            vec![(0, text.len(), SpanAttr::Input)]
        };
        Preedit { text, caret, spans }
    }

    /// Kind of candidate list currently open, without cloning the candidates.
    pub fn candidate_list_kind(&self) -> Option<ListKind> {
        self.candidate_list().map(|list| list.kind)
    }

    pub fn candidates(&self) -> Option<CandidateList> {
        let list = self.candidate_list()?;
        Some(CandidateList {
            items: list.items.to_vec(),
            selected: list.selected,
            page_size: list.page_size,
            kind: list.kind,
        })
    }

    /// Borrows the open list without copying off-page candidates.
    pub fn candidate_list(&self) -> Option<CandidateListRef<'_>> {
        let Some(cv) = self.conv.as_ref() else {
            if self.comp.suggestions.is_empty() {
                return None;
            }
            return Some(CandidateListRef {
                items: &self.comp.suggestions,
                selected: 0,
                page_size: self.page_size,
                kind: ListKind::Suggestion,
            });
        };
        if !cv.window {
            return None;
        }
        let s = &cv.segs[cv.focus];
        Some(CandidateListRef {
            items: &s.cands,
            selected: s.selected,
            page_size: self.page_size,
            kind: ListKind::Conversion,
        })
    }

    /// Picks entry `index` of the list returned by [`Session::candidates`]
    /// (e.g. a mouse click). Returns whether anything changed.
    pub fn select_candidate(&mut self, conv: &dyn ConverterApi, index: usize) -> bool {
        let _punctuation = self.punctuation_scope();
        self.cancel_simeji();
        let before = self.commit_snapshot();
        let changed = if self.conv.is_none() {
            // Suggestion list: commit the prediction directly.
            match self.comp.suggestions.get(index).cloned() {
                Some(text) => {
                    self.learn_selected_typo(conv, &text);
                    self.commit.push_str(&text);
                    self.reset();
                    // A prediction/suggestion pick is not a confirmed
                    // conversion; do not report it as feedback.
                    self.pending_feedback = Some(CommitFeedback::Ineligible);
                    true
                }
                None => false,
            }
        } else if self.conv.as_ref().is_some_and(|cv| cv.window) {
            self.choose(conv, index)
        } else {
            false
        };
        if changed {
            self.remember_commit(before);
        }
        self.refresh(conv);
        changed
    }

    /// Commits the frontend's choice of surface for the current reading.
    pub fn commit_as(&mut self, text: &str) {
        let _punctuation = self.punctuation_scope();
        let before = self.commit_snapshot();
        self.commit.push_str(text);
        self.reset();
        self.remember_commit(before);
    }

    fn learn_selected_typo(&self, conv: &dyn ConverterApi, selected: &str) {
        if let Some(fix) = self
            .comp
            .typo_suggestion
            .as_ref()
            .filter(|fix| !self.is_restricted() && fix.surface == selected)
        {
            conv.learn(&fix.reading, selected);
        }
    }

    /// Selects candidate `idx` of the focused segment, closes the window and
    /// moves on (committing after the last segment).
    fn choose(&mut self, conv: &dyn ConverterApi, idx: usize) -> bool {
        let feedback_allowed = self.capture_feedback && !self.is_restricted();
        let Some(cv) = self.conv.as_mut() else {
            return false;
        };
        let s = &mut cv.segs[cv.focus];
        if idx >= s.cands.len() {
            return false;
        }
        s.selected = idx;
        cv.window = false;
        // A transliteration key after choosing starts over.
        cv.step = None;
        if cv.focus + 1 < cv.segs.len() {
            cv.focus += 1;
        } else {
            // Capture feedback after changing the selection and before the
            // commit clears the conversion.
            self.pending_feedback = Some(CommitFeedback::capture(feedback_allowed, Some(cv)));
            self.commit_conversion(conv);
        }
        true
    }

    /// Opens the candidate list of the focused segment while converting,
    /// keeping the selection (touch keyboards show it at once). Returns
    /// whether it opened.
    pub fn open_candidates(&mut self, conv: &dyn ConverterApi) -> bool {
        let _punctuation = self.punctuation_scope();
        if self.conv.as_ref().is_none_or(|cv| cv.window) {
            return false;
        }
        let Some(cv) = self.expand(conv) else {
            return false;
        };
        cv.window = true;
        true
    }

    /// Opens conversion candidates from a touch keyboard's prediction bar.
    pub fn expand_predictions(&mut self, conv: &dyn ConverterApi) -> bool {
        let _punctuation = self.punctuation_scope();
        if self.conv.is_some() || self.comp.is_empty() || self.comp.literal {
            return false;
        }
        self.handle(conv, Key::Down);
        self.open_candidates(conv)
    }

    /// Whether [`Key::UndoCommit`] would restore the last commit now.
    pub fn can_undo(&self) -> bool {
        self.options.undo_commit && self.last_commit.is_some() && !self.is_active()
    }

    /// Whether Backspace now should send [`Key::ReopenCommit`]: the last
    /// commit can be taken back and keeps the letters that romaji left in its
    /// reading, as typed, next to Japanese (とーkん, 今日wq). A commit that
    /// spells a word in those letters (VRChatで for vrちゃtで) is not reopened.
    pub fn backspace_reopens(&self) -> bool {
        let _punctuation = self.punctuation_scope();
        let letters = |s: &str| -> String { s.chars().filter(char::is_ascii_alphabetic).collect() };
        self.last_commit
            .as_ref()
            .filter(|_| self.can_undo())
            .is_some_and(|last| {
                let left = letters(&last.kana);
                !last.literal
                    && !left.is_empty()
                    && letters(&last.text) == left
                    && !last.text.is_ascii()
                    && romaji::to_hiragana(&last.raw) == last.kana
            })
    }

    /// The exact committed text the frontend must verify before restoring the reading.
    pub fn undoable_commit(&self) -> Option<&str> {
        self.last_commit
            .as_ref()
            .filter(|_| self.can_undo())
            .map(|last| last.text.as_str())
    }

    /// The last commit, while [`Key::ReportCommit`] would report it now.
    /// Nothing is reported from private fields.
    pub fn reportable_commit(&self) -> Option<&str> {
        self.last_commit
            .as_ref()
            .filter(|last| last.reportable && !self.is_restricted() && !self.is_active())
            .map(|last| last.text.as_str())
    }

    /// The commit that [`Key::ReportCommit`] reported, for the frontend to
    /// store (see [`crate::reports::add`]).
    pub fn take_report(&mut self) -> Option<crate::reports::Report> {
        self.report.take().filter(|_| !self.is_restricted())
    }

    /// Prevents the frontend from reporting the last commit when the host
    /// identifies a sensitive field or its privacy check fails.
    pub fn suppress_commit_report(&mut self) {
        if let Some(last) = &mut self.last_commit {
            last.reportable = false;
        }
        self.report = None;
    }

    /// A confirmed Japanese conversion, with the original first candidate
    /// when the user chose an alternative.
    pub fn conversion_feedback(&self, committed: &str) -> Option<(&str, &str, Option<&str>)> {
        let last = self.last_commit.as_ref()?;
        let CommitFeedback::Eligible { original_candidate } = &last.feedback else {
            return None;
        };
        (self.capture_feedback
            && last.reportable
            && !last.literal
            && last.text == committed
            && (last.text != last.kana || original_candidate.is_some()))
        .then_some((&last.kana, &last.text, original_candidate.as_deref()))
    }

    /// Text to remove before the caret: the commit that
    /// [`Key::UndoCommit`] took back. The frontend deletes it (if the
    /// document still has it there) and shows the restored reading.
    pub fn take_undo(&mut self) -> Option<String> {
        self.undo.take()
    }

    fn should_bypass_session(&self, key: Key) -> bool {
        // While composing, the key stays with the reading even when no
        // segment can go; the application would delete text inside it.
        key == Key::DeleteSegment && !self.is_active()
    }

    /// Handles a key. Returns whether the key was consumed.
    pub fn handle(&mut self, conv: &dyn ConverterApi, key: Key) -> bool {
        if self.should_bypass_session(key) {
            return false;
        }
        let _punctuation = self.punctuation_scope();
        self.note_restriction();
        if !matches!(
            key,
            Key::Space | Key::Up | Key::Down | Key::Tab | Key::PageUp | Key::PageDown
        ) {
            self.cancel_simeji();
        }
        // Only the key right after a commit can take it back.
        if key == Key::ReportCommit {
            let Some(last) = self
                .last_commit
                .as_ref()
                .filter(|_| self.reportable_commit().is_some())
            else {
                return false;
            };
            // The commit can still be taken back after reporting it.
            self.report = Some(crate::reports::Report {
                reading: last.kana.clone(),
                text: last.text.clone(),
            });
            return true;
        }
        let reopen = key == Key::ReopenCommit && self.backspace_reopens();
        let last = self.last_commit.take();
        if key == Key::UndoCommit || reopen {
            let Some(last) = last.filter(|_| self.options.undo_commit && !self.is_active()) else {
                return false;
            };
            self.comp = Composing::default();
            // The restored reading keeps the restriction it was typed under.
            self.comp.private = last.private;
            if !last.literal && romaji::to_hiragana(&last.raw) == last.kana {
                for c in last.raw.chars() {
                    self.comp.composer.push(c);
                }
                self.comp.raw = last.raw;
            } else {
                self.comp.before = last.kana;
                self.comp.literal = last.literal;
            }
            self.undo = Some(last.text);
            if reopen {
                // Typing on: the romaji completes and converts as before.
                self.comp.backspace();
            } else {
                // Edit the reading, not the conversion it had.
                self.comp.live_off = true;
            }
            self.refresh(conv);
            return true;
        }
        if key == Key::ReopenCommit {
            return false;
        }
        if self.conv.is_none()
            && (matches!(
                key,
                Key::Backspace
                    | Key::Delete
                    | Key::Left
                    | Key::Right
                    | Key::Home
                    | Key::End
                    | Key::Escape
                    | Key::KanaVariant
                    | Key::KanaForm(_)
            ) || (!self.options.auto_commit_punctuation
                && self.is_active()
                && !self.comp.literal
                && matches!(key, Key::Char(c) if c.is_ascii_lowercase())))
        {
            return self.handle_key(conv, key);
        }
        let before = self.commit_snapshot();
        let consumed = self.handle_key(conv, key);
        self.remember_commit(before);
        // The key may have committed the old composition and started a new one.
        self.note_restriction();
        consumed
    }

    fn commit_snapshot(&self) -> CommitSnapshot {
        // Committing ends the composition and its restriction.
        let restricted = self.is_restricted();
        CommitSnapshot {
            // A live typo correction commits the corrected reading, so use
            // that reading for feedback rather than the raw composition.
            kana: self.comp.live_kana(),
            raw: self.comp.raw.clone(),
            literal: self.comp.literal,
            commit_start: self.commit.len(),
            restricted,
            feedback: CommitFeedback::capture(
                self.capture_feedback && !restricted,
                self.conv.as_ref(),
            ),
        }
    }

    fn remember_commit(&mut self, before: CommitSnapshot) {
        let CommitSnapshot {
            mut kana,
            mut raw,
            literal,
            commit_start,
            restricted,
            feedback,
        } = before;
        let feedback = self.pending_feedback.take().unwrap_or(feedback);
        if let Some(edit) = self.pending_commit_edit.take() {
            match edit {
                AutoCommitReading::Replace {
                    kana: next_kana,
                    raw: next_raw,
                } => {
                    kana = next_kana;
                    raw = next_raw;
                }
                AutoCommitReading::Append {
                    symbol,
                    raw: extra_raw,
                } => {
                    kana.push(symbol);
                    raw.push_str(&extra_raw);
                }
            }
        }
        if self.commit.len() > commit_start && !self.is_active() && !kana.is_empty() {
            self.last_commit = Some(LastCommit {
                text: self.commit[commit_start..].to_string(),
                kana,
                raw,
                literal,
                reportable: !restricted,
                private: restricted,
                feedback,
            });
        }
    }

    fn handle_key(&mut self, conv: &dyn ConverterApi, key: Key) -> bool {
        let commit_start = self.commit.len();
        let half_space = key == Key::HalfSpace;
        let key = if let Key::ShiftedLetter(ch) = key {
            if !self.comp.literal {
                if self.conv.is_some() {
                    self.commit_conversion(conv);
                } else if !self.comp.is_empty() {
                    self.handle_composing(conv, Key::Enter, false);
                }
                self.comp.literal = true;
            }
            Key::Char(ch)
        } else if half_space {
            Key::Enter
        } else {
            key
        };
        let consumed = if self.conv.is_some() {
            self.handle_converting(conv, key)
        } else {
            self.handle_composing(conv, key, false)
        };
        if half_space {
            self.commit.push(' ');
        }
        // A single key can commit the previous text and begin a new reading
        // (for example when Shift-started English gives way to Japanese).
        if self.is_active() && self.commit.len() > commit_start {
            append_left_context(&mut self.left_context, &self.commit[commit_start..]);
        }
        self.refresh(conv);
        consumed || half_space
    }

    /// Keeps a dedicated symbol key in an active URL or bundled spelling.
    /// The frontend handles other symbols as usual.
    pub fn handle_symbol(&mut self, conv: &dyn ConverterApi, ch: char) -> bool {
        let _punctuation = self.punctuation_scope();
        self.note_restriction();
        self.cancel_simeji();
        let c = &self.comp;
        if self.conv.is_some() {
            return false;
        }
        let continues_url = ch.is_ascii_punctuation()
            && c.literal
            && (url::recognizes(&c.before) || url::recognizes(&c.kana()));
        let starts_scheme = ch == ':'
            && c.after.is_empty()
            && if c.literal {
                url::scheme(&c.before)
            } else {
                c.before.is_empty() && url::scheme(&c.raw)
            };
        let spelling = !c.literal
            && c.before.is_empty()
            && c.after.is_empty()
            && english::accepts_spelling_symbol(&c.raw, ch);
        // A colon that starts or ends an emoji shortcode, and the symbols
        // of its name (:+1:, :e-mail:).
        let shortcode = self.options.emoji
            && !c.literal
            && c.after.is_empty()
            && if c.composer.is_empty() && special::open_shortcode(&c.before).is_some() {
                ch == ':' || special::is_shortcode_char(ch)
            } else {
                let kana = c.kana();
                ch == ':' && special::open_shortcode(&format!("{kana}:")) == Some(kana.len())
            };
        (continues_url || starts_scheme || spelling || shortcode)
            && self.handle(conv, Key::Char(ch))
    }

    /// Ends a word typed after Shift once Japanese follows it: when the
    /// letters are a known word followed by romaji for three or more kana
    /// ("Googlehaken" -> Google + はけん), or, at Space or Enter (`ending`),
    /// by a particle ("Googleha"), commits the word and goes on in Japanese
    /// with the rest. Returns whether it did.
    fn end_shift_word(&mut self, ending: bool) -> bool {
        let c = &self.comp;
        if !self.options.shift_one_word
            || !c.literal
            || !c.after.is_empty()
            || !c.before.is_ascii()
            || url::recognizes(&c.before)
        {
            return false;
        }
        let text = c.before.clone();
        if english::is_known_word(&text) || (!ending && english::starts_spelling(&text)) {
            return false;
        }
        // A known word with only romaji after it, once enough Japanese
        // follows: the longest one with a particle after it ("Chromedehiraku"
        // is Chrome + でひらく, "Hellowosa" Hello + をさ, not Hell + おをさ),
        // or else the longest. Capitals before the romaji end a word too
        // ("AIwotukau", "Xdekaku").
        let particle = |kana: &str| PARTICLES.iter().chain(ENDINGS).any(|p| kana.starts_with(p));
        let romaji_after = |end: usize| {
            let rest = &text[end..];
            // A comma can introduce Japanese after a known English word.
            // Exclude it when deciding whether there is enough kana below.
            let rest = if let Some(after_comma) = rest.strip_prefix(',') {
                if !english::is_known_word(&text[..end]) {
                    return None;
                }
                after_comma
            } else {
                rest
            };
            if !rest.bytes().all(|b| b.is_ascii_lowercase() || b == b'-') {
                return None;
            }
            let mut composer = romaji::Composer::new();
            for ch in rest.chars() {
                composer.push(ch);
            }
            let kana = composer.kana();
            if kana.bytes().any(|b| b.is_ascii_alphabetic()) {
                return None;
            }
            // A last n is ん at Space or Enter ("Applesan").
            Some(match composer.pending() {
                "n" => (format!("{kana}ん"), true),
                pending => (kana.to_string(), pending.is_empty()),
            })
        };
        let japanese = |kana: &str, whole: bool| {
            if ending {
                whole && (PARTICLES.contains(&kana) || ENDINGS.contains(&kana))
            } else {
                kana.chars().count() >= 3
            }
        };
        let splits: Vec<(usize, (String, bool))> = (1..text.len())
            .rev()
            .filter_map(|end| romaji_after(end).map(|r| (end, r)))
            .filter(|(end, (kana, _))| {
                let w = &text[..*end];
                english::is_known_word(w)
                    || (w.ends_with(|c: char| c.is_ascii_uppercase()) && particle(kana))
            })
            .collect();
        let known = splits
            .iter()
            .find(|(end, _)| english::canonical_spelling(&text[..*end]).is_some())
            .or_else(|| splits.iter().find(|(_, (kana, _))| particle(kana)))
            .or(splits.first());
        let guess = || {
            // For unregistered identifiers require a digit or a second
            // capital before a clear Japanese separator.
            (1..text.len()).find(|&end| {
                let word = &text[..end];
                word.bytes().all(|b| b.is_ascii_alphanumeric())
                    && word
                        .bytes()
                        .skip(1)
                        .any(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                    && romaji_after(end).is_some_and(|(kana, whole)| {
                        japanese(&kana, whole)
                            && (kana.starts_with(['は', 'が', 'を', 'に', 'で', 'の', 'へ'])
                                || ENDINGS.iter().any(|p| kana.starts_with(p)))
                    })
            })
        };
        let Some(end) = known
            .filter(|(_, (kana, whole))| japanese(kana, *whole))
            .map(|(end, _)| *end)
            .or_else(|| if known.is_none() { guess() } else { None })
        else {
            return false;
        };
        let word = &text[..end];
        self.commit
            .push_str(english::canonical_spelling(word).unwrap_or(word));
        // The rest stays in the composition, with its restriction.
        let private = self.comp.private;
        self.comp = Composing::default();
        self.comp.private = private && end < text.len();
        for ch in text[end..].chars() {
            self.comp.composer.push(ch);
            self.comp.raw.push(ch);
        }
        true
    }

    pub(super) fn handle_composing(
        &mut self,
        conv: &dyn ConverterApi,
        key: Key,
        from_conversion: bool,
    ) -> bool {
        // An unfinished shortcode (:chuui) is romaji after all once another
        // key ends it.
        if self.options.emoji
            && !self.comp.literal
            && !matches!(
                key,
                Key::Char(_) | Key::Backspace | Key::DeleteSegment | Key::KanaForm(_)
            )
            && self.comp.reopen_shortcode(self.options.halfwidth_symbols)
        {
            self.refresh(conv);
        }
        let empty = self.comp.is_empty();
        match key {
            Key::KanaVariant => self.comp.change_kana_variant(None),
            Key::KanaForm(form) => self.comp.change_kana_variant(Some(form)),
            Key::Char(ch) if self.comp.literal && !ch.is_control() => {
                self.comp.before.push(ch);
                self.end_shift_word(false);
                true
            }
            Key::Char(c) if !c.is_control() => {
                if self.options.emoji
                    && self
                        .comp
                        .continue_shortcode(c, self.options.halfwidth_symbols)
                {
                    return true;
                }
                let prev_kana_len = self.comp.composer.kana().len();
                let prev_live_english = self.comp.live_english;
                let prev_had_typo = self.comp.live_typo.is_some();
                let prev_live_kana = prev_had_typo.then(|| self.comp.live_kana());
                let prev_live = self
                    .comp
                    .live
                    .as_ref()
                    .map(|l| (l.reading.clone(), l.surface.clone()));
                if c.is_ascii_alphabetic() {
                    self.comp.resume_romaji();
                }
                self.comp.composer.push(c);
                self.comp.raw.push(c);
                if self.comp.before.is_empty()
                    && self.comp.after.is_empty()
                    && (matches!(c, ':' | '.' | 'a'..='z')
                        || (c.is_ascii_digit() && self.comp.raw.contains(':')))
                    && url::recognizes(&self.comp.raw)
                    // A bare domain spelled only in romaji ("desu.me" for
                    // です。め) is more likely Japanese text, so it also needs
                    // letters that did not become kana. A scheme, port, or
                    // email address is evidence enough.
                    && (self.comp.raw.contains([':', '@'])
                        || self.comp.composer.kana().bytes().any(|b| b.is_ascii_alphabetic()))
                {
                    self.comp.before = std::mem::take(&mut self.comp.raw);
                    self.comp.composer.clear();
                    self.comp.literal = true;
                }
                if c == ':' && self.options.emoji && !self.comp.literal {
                    self.comp.start_shortcode();
                }
                self.try_auto_commit_punctuation(
                    conv,
                    prev_kana_len,
                    prev_live_english,
                    prev_live_kana,
                    prev_live,
                    from_conversion,
                );
                true
            }
            Key::Space if empty => {
                self.commit.push(if self.options.halfwidth_space {
                    ' '
                } else {
                    '\u{3000}'
                });
                true
            }
            _ if empty => false,
            // Space or Enter right after one Japanese kana ("Googleha").
            Key::Space | Key::Enter if self.comp.literal && self.end_shift_word(true) => {
                self.refresh(conv);
                self.handle_composing(conv, key, false)
            }
            Key::Space if self.comp.literal => {
                self.commit_all(Some(conv));
                self.commit.push(' ');
                true
            }
            Key::Down if self.comp.literal => false,
            Key::Space | Key::Down => {
                self.start_conversion(conv);
                true
            }
            Key::Enter => {
                let text = self.enter_text(Some(conv));
                self.commit.push_str(&text);
                self.reset();
                true
            }
            Key::Tab if !self.comp.suggestions.is_empty() => {
                // Flushing pending keys appends to the live reading, so its
                // segment boundary still applies to the full prediction.
                let source = match self.comp.live_segment_prefix() {
                    Some((_, start)) => SegmentSource::PredictionWithLiveSegment { start },
                    None => SegmentSource::PredictionOnly,
                };
                let cands = std::mem::take(&mut self.comp.suggestions);
                self.conv = Some(Converting {
                    segs: vec![SegState {
                        reading: self.comp.live_kana(),
                        cands,
                        expanded: true,
                        selected: 0,
                        source,
                        cloud: 0..0,
                    }],
                    focus: 0,
                    window: true,
                    corrected: self.comp.live_typo.is_some(),
                    step: None,
                });
                true
            }
            Key::Backspace => {
                self.comp.backspace();
                true
            }
            Key::Delete => {
                self.comp.settle();
                if !self.comp.after.is_empty() {
                    self.comp.after.remove(0);
                }
                true
            }
            Key::Escape => {
                if self.comp.live.is_some() {
                    // First Esc shows the reading; the second cancels.
                    self.comp.live_off = true;
                } else {
                    self.reset();
                }
                true
            }
            Key::Left => {
                self.comp.live_off = true;
                self.comp.settle();
                if let Some(ch) = self.comp.before.pop() {
                    self.comp.after.insert(0, ch);
                }
                true
            }
            Key::Right => {
                self.comp.settle();
                if !self.comp.after.is_empty() {
                    let ch = self.comp.after.remove(0);
                    self.comp.before.push(ch);
                }
                true
            }
            Key::Home => {
                self.comp.live_off = true;
                self.comp.settle();
                let b = std::mem::take(&mut self.comp.before);
                self.comp.after.insert_str(0, &b);
                true
            }
            Key::End => {
                self.comp.settle();
                let a = std::mem::take(&mut self.comp.after);
                self.comp.before.push_str(&a);
                true
            }
            Key::ToHiragana
            | Key::ToKatakana
            | Key::ToHalfKatakana
            | Key::ToFullAscii
            | Key::ToHalfAscii
            | Key::KanaCycle => {
                if self.comp.literal {
                    return false;
                }
                let kana = self.comp.kana();
                let raw = self.comp.raw.clone();
                // Collapse to a single segment showing the transliteration.
                let stepwise = self.options.stepwise_transliteration;
                let text = transliteration_stages(key, &kana, &raw, stepwise).swap_remove(0);
                self.conv = Some(Converting {
                    segs: vec![SegState {
                        reading: kana,
                        cands: vec![text],
                        expanded: false,
                        selected: 0,
                        source: SegmentSource::Conversion,
                        cloud: 0..0,
                    }],
                    focus: 0,
                    window: false,
                    corrected: false,
                    step: Some((key, 0)),
                });
                true
            }
            Key::DeleteSegment => self.delete_live_segment(),
            _ => true,
        }
    }

    /// Auto-commits the active composition plus the newly emitted punctuation
    /// or bracket when [`Options::auto_commit_punctuation`] is enabled and the
    /// emitted symbol matches [`Options::auto_commit_symbols`].
    fn try_auto_commit_punctuation(
        &mut self,
        conv: &dyn ConverterApi,
        prev_kana_len: usize,
        prev_live_english: bool,
        prev_live_kana: Option<String>,
        prev_live: Option<(String, String)>,
        from_conversion: bool,
    ) {
        if !self.options.auto_commit_punctuation
            || self.options.auto_commit_symbols.is_empty()
            || self.comp.literal
            || self.comp.live_off
            || !self.comp.after.is_empty()
            || !self.comp.composer.pending().is_empty()
        {
            return;
        }
        let kana_now = self.comp.composer.kana();
        if kana_now.len() <= prev_kana_len {
            return;
        }
        let emitted = &kana_now[prev_kana_len..];
        let Some(trigger) = emitted.chars().next_back() else {
            return;
        };
        let Some(category) = AutoCommitSymbol::from_emitted(trigger) else {
            return;
        };
        if !self.options.auto_commit_symbols.contains(category) {
            return;
        }
        let prefix_composer_end = kana_now.len() - trigger.len_utf8();
        let prefix_composer_kana = &kana_now[..prefix_composer_end];
        let prev_char = prefix_composer_kana
            .chars()
            .next_back()
            .or_else(|| self.comp.before.chars().next_back());
        // Preserve decimal points and thousands separators (3.14, 1,000).
        if matches!(category, AutoCommitSymbol::Comma | AutoCommitSymbol::Period)
            && prev_char.is_some_and(|ch| ch.is_ascii_digit())
        {
            return;
        }
        // Preserve bare domains and email addresses (example.com, user@host.jp).
        if category == AutoCommitSymbol::Period
            && (prev_live_english || self.comp.raw.contains('@'))
        {
            return;
        }
        let prefix_reading = prev_live_kana
            .unwrap_or_else(|| format!("{}{}", self.comp.before, prefix_composer_kana));
        let prefix_surface = if prefix_reading.is_empty() {
            String::new()
        } else if self.options.live_conversion {
            if prev_live_english && let Some((_, surface)) = prev_live {
                surface
            } else if let Some((live_reading, live_surface)) = prev_live
                && live_reading == prefix_reading
            {
                live_surface
            } else if live::is_plain_interjection(&prefix_reading) {
                prefix_reading.clone()
            } else if !self.left_context.is_empty() && !conv.has_reranker() {
                conv.convert_best(&prefix_reading, &[], &self.left_context)
                    .into_iter()
                    .next()
                    .map(|r| r.surface())
                    .unwrap_or_else(|| prefix_reading.clone())
            } else {
                conv.convert(&prefix_reading, &[], 1)
                    .into_iter()
                    .next()
                    .map(|r| r.surface())
                    .unwrap_or_else(|| prefix_reading.clone())
            }
        } else {
            conv.convert_best(&prefix_reading, &[], &self.left_context)
                .into_iter()
                .next()
                .map(|r| r.surface())
                .unwrap_or_else(|| prefix_reading.clone())
        };
        let raw_now = self.comp.raw.clone();
        let preceded_by_conversion = from_conversion && prefix_reading.is_empty();
        self.commit.push_str(&prefix_surface);
        self.commit.push(trigger);
        self.reset();
        if preceded_by_conversion {
            self.pending_commit_edit = Some(AutoCommitReading::Append {
                symbol: trigger,
                raw: raw_now,
            });
            self.pending_feedback = Some(CommitFeedback::Ineligible);
        } else {
            let mut full_kana = prefix_reading;
            full_kana.push(trigger);
            self.pending_commit_edit = Some(AutoCommitReading::Replace {
                kana: full_kana,
                raw: raw_now,
            });
        }
    }
}

fn transliterate(key: Key, kana: &str, raw: &str) -> String {
    let ascii = if !raw.is_empty() && romaji::to_hiragana(raw) == kana {
        raw.to_string()
    } else {
        kana.to_string()
    };
    match key {
        Key::ToHiragana => kana.to_string(),
        Key::ToKatakana => romaji::to_katakana(kana),
        Key::ToHalfKatakana => width::to_half_katakana(&romaji::to_katakana(kana)),
        Key::ToFullAscii => width::to_full_ascii(&ascii),
        Key::ToHalfAscii => ascii,
        _ => kana.to_string(),
    }
}

/// What repeated presses of a transliteration key cycle through, in order.
/// The first entry is what one press gives.
///
/// [`Key::KanaCycle`] always cycles katakana, half-width katakana and
/// hiragana. With `stepwise`, the F6-F10 keys step like Microsoft IME:
/// F6 turns one more character into katakana from the start, F7 and F8 turn
/// one more character back into hiragana from the end, and F9 and F10 cycle
/// the letters through as typed, upper case and capitalized.
fn transliteration_stages(key: Key, kana: &str, raw: &str, stepwise: bool) -> Vec<String> {
    if key == Key::KanaCycle {
        return unique_stages(
            [Key::ToKatakana, Key::ToHalfKatakana, Key::ToHiragana]
                .map(|k| transliterate(k, kana, raw)),
        );
    }
    let first = transliterate(key, kana, raw);
    if !stepwise {
        return vec![first];
    }
    let chars: Vec<&str> = kana
        .char_indices()
        .map(|(i, c)| &kana[i..i + c.len_utf8()])
        .collect();
    let split = |at: usize| (chars[..at].concat(), chars[at..].concat());
    let half_katakana = |s: &str| width::to_half_katakana(&romaji::to_katakana(s));
    let stages: Vec<String> = match key {
        Key::ToHiragana => (0..chars.len().max(1))
            .map(|n| {
                let (head, tail) = split(n);
                romaji::to_katakana(&head) + &tail
            })
            .collect(),
        Key::ToKatakana | Key::ToHalfKatakana => (0..chars.len().max(1))
            .map(|n| {
                let (head, tail) = split(chars.len() - n);
                let head = if key == Key::ToKatakana {
                    romaji::to_katakana(&head)
                } else {
                    half_katakana(&head)
                };
                head + &tail
            })
            .collect(),
        Key::ToFullAscii | Key::ToHalfAscii => {
            let ascii = transliterate(Key::ToHalfAscii, kana, raw);
            let mut capitalized = ascii.to_lowercase();
            if let Some(first) = capitalized.get_mut(..1) {
                first.make_ascii_uppercase();
            }
            [ascii.clone(), ascii.to_uppercase(), capitalized]
                .map(|s| {
                    if key == Key::ToFullAscii {
                        width::to_full_ascii(&s)
                    } else {
                        s
                    }
                })
                .into()
        }
        _ => vec![first],
    };
    unique_stages(stages)
}

fn unique_stages(stages: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in stages {
        if !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

const MAX_LEFT_CONTEXT_CHARS: usize = 256;

fn slice_tail_chars(text: &str, max_chars: usize) -> &str {
    let total = text.chars().count();
    if total <= max_chars {
        return text;
    }
    text.char_indices()
        .nth(total - max_chars)
        .map_or("", |(idx, _)| &text[idx..])
}

fn append_left_context(buf: &mut String, text: &str) {
    let added = text.chars().count();
    if added >= MAX_LEFT_CONTEXT_CHARS {
        buf.clear();
        buf.push_str(slice_tail_chars(text, MAX_LEFT_CONTEXT_CHARS));
        return;
    }
    buf.push_str(text);
    let excess = buf.chars().count().saturating_sub(MAX_LEFT_CONTEXT_CHARS);
    if excess > 0
        && let Some((cut, _)) = buf.char_indices().nth(excess)
    {
        buf.drain(..cut);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn borrowed_candidates_return_a_partial_last_page() {
        let items = ["亜".into(), "阿".into(), "あ".into()];
        let list = CandidateListRef {
            items: &items,
            selected: 2,
            page_size: 2,
            kind: ListKind::Conversion,
        };
        assert_eq!(list.page_start(), 2);
        assert_eq!(list.page(), ["あ"]);
    }

    #[test]
    fn typed_keys_are_printable_ascii() {
        assert_eq!(Key::typed('a', false), Some(Key::Char('a')));
        assert_eq!(Key::typed('a', true), Some(Key::ShiftedLetter('a')));
        assert_eq!(Key::typed('A', true), Some(Key::ShiftedLetter('A')));
        // Shift only starts an English word on letters.
        assert_eq!(Key::typed('!', true), Some(Key::Char('!')));
        for c in [' ', '\t', '\u{7f}', 'あ', 'é'] {
            assert_eq!(Key::typed(c, false), None, "{c:?}");
        }
    }

    #[test]
    fn only_typing_starts_a_composition() {
        for key in [
            Key::Char('a'),
            Key::ShiftedLetter('A'),
            Key::Space,
            Key::HalfSpace,
        ] {
            assert!(key.starts_composition(), "{key:?}");
        }
        for key in [
            Key::Enter,
            Key::Backspace,
            Key::UndoCommit,
            Key::ReportCommit,
        ] {
            assert!(!key.starts_composition(), "{key:?}");
        }
    }

    #[test]
    fn transliteration() {
        assert_eq!(
            transliterate(Key::ToKatakana, "こーひー", "ko-hi-"),
            "コーヒー"
        );
        assert_eq!(
            transliterate(Key::ToHalfAscii, "こーひー", "ko-hi-"),
            "ko-hi-"
        );
        assert_eq!(
            transliterate(Key::ToFullAscii, "こーひー", "ko-hi-"),
            "ｋｏ－ｈｉ－"
        );
        assert_eq!(transliterate(Key::ToHalfKatakana, "がっこう", ""), "ｶﾞｯｺｳ");
    }

    #[test]
    fn transliteration_stages_step_one_character_at_a_time() {
        let stages = |key, stepwise| transliteration_stages(key, "がっこう", "gakkou", stepwise);
        assert_eq!(stages(Key::ToHiragana, false), ["がっこう"]);
        assert_eq!(
            stages(Key::ToHiragana, true),
            ["がっこう", "ガっこう", "ガッこう", "ガッコう"]
        );
        assert_eq!(
            stages(Key::ToKatakana, true),
            ["ガッコウ", "ガッコう", "ガッこう", "ガっこう"]
        );
        assert_eq!(
            stages(Key::ToHalfKatakana, true),
            ["ｶﾞｯｺｳ", "ｶﾞｯｺう", "ｶﾞｯこう", "ｶﾞっこう"]
        );
        assert_eq!(
            stages(Key::ToHalfAscii, true),
            ["gakkou", "GAKKOU", "Gakkou"]
        );
        assert_eq!(
            stages(Key::KanaCycle, false),
            ["ガッコウ", "ｶﾞｯｺｳ", "がっこう"]
        );
        // Readings without letters to change keep one stage.
        assert_eq!(
            transliteration_stages(Key::ToHalfAscii, "123", "123", true),
            ["123"]
        );
        assert_eq!(transliteration_stages(Key::ToHiragana, "", "", true), [""]);
    }

    #[test]
    fn simeji_candidates_keep_the_local_selection() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/system.dict");
        let Ok(dict) = crate::Dictionary::open(path) else {
            return;
        };
        let conv = crate::Converter::new(dict);
        let mut session = Session::new();
        session.comp.before = "えがお".into();
        assert!(session.simeji_conversion_reading(Key::Space).is_none());
        session.options.simeji_cloud = true;
        session.private = true;
        assert!(session.simeji_conversion_reading(Key::Space).is_none());
        session.private = false;
        assert_eq!(
            session.simeji_conversion_reading(Key::Space).as_deref(),
            Some("えがお")
        );
        session.options.private_mode = true;
        assert!(session.simeji_conversion_reading(Key::Space).is_none());
        session.options.private_mode = false;
        assert!(session.simeji_conversion_reading(Key::Tab).is_none());
        assert!(session.handle(&conv, Key::Space));
        assert!(session.simeji_conversion_reading(Key::Space).is_none());

        session.simeji_request = Some(2);
        assert!(session.handle(&conv, Key::Space));
        let local = session.candidates().unwrap();
        let item = "(◕‿◕)".to_string();
        assert!(!session.apply_simeji(
            &conv,
            crate::simeji::Response {
                id: 1,
                items: vec![item.clone()]
            }
        ));
        let mut items = local.items.clone();
        items.push(item.clone());
        assert!(session.apply_simeji(&conv, crate::simeji::Response { id: 2, items }));
        let combined = session.candidates().unwrap();
        assert_eq!(combined.selected, local.selected);
        assert_eq!(combined.items[..local.items.len()], local.items);
        assert_eq!(combined.items.last(), Some(&item));
        assert!(session.select_candidate(&conv, local.items.len()));
        assert_eq!(session.take_commit(), item);
    }

    #[test]
    fn page_start_handles_zero_page_size_and_left_context_caps_tail() {
        let list = CandidateList {
            items: vec!["a".into()],
            selected: 3,
            page_size: 0,
            kind: ListKind::Conversion,
        };
        assert_eq!(list.page_start(), 3);

        let mut session = Session::new();
        let long: String = (0..300)
            .map(|i| if i % 2 == 0 { 'あ' } else { '漢' })
            .collect();
        session.set_left_context(&long);
        assert_eq!(session.left_context.chars().count(), MAX_LEFT_CONTEXT_CHARS);
        let expected_tail: String = long.chars().skip(300 - MAX_LEFT_CONTEXT_CHARS).collect();
        assert_eq!(session.left_context, expected_tail);

        session.comp.before = "えがお".into();
        assert_eq!(session.simeji_reading().as_deref(), Some("えがお"));
        assert!(session.simeji_conversion_reading(Key::Space).is_none());
        session.options.simeji_cloud = true;
        assert_eq!(
            session.simeji_conversion_reading(Key::Space).as_deref(),
            Some("えがお")
        );

        session.private = true;
        assert!(session.simeji_reading().is_none());
        assert!(session.simeji_conversion_reading(Key::Space).is_none());
        session.private = false;

        session.options.private_mode = true;
        assert!(session.simeji_reading().is_none());
        session.options.private_mode = false;

        session.comp.private = true;
        assert!(session.simeji_reading().is_none());
        session.comp.private = false;
        assert_eq!(session.simeji_reading().as_deref(), Some("えがお"));
    }

    #[test]
    fn resize_clamps_focus_if_segments_shrink() {
        let dir =
            std::env::temp_dir().join(format!("sweet-ime-resize-focus-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut bytes = Vec::new();
        crate::dict::build(
            &mut bytes,
            vec![
                crate::dict::SourceEntry {
                    reading: "あい".into(),
                    lid: 0,
                    rid: 0,
                    cost: 100,
                    surface: "愛".into(),
                },
                crate::dict::SourceEntry {
                    reading: "あいう".into(),
                    lid: 0,
                    rid: 0,
                    cost: 100,
                    surface: "相生".into(),
                },
            ],
            &["名詞,一般,*,*,*,*,*".into()],
            &[0i16],
        )
        .unwrap();
        let p = dir.join("tiny.dict");
        std::fs::write(&p, bytes).unwrap();
        let conv = crate::Converter::new(crate::Dictionary::open(&p).unwrap());
        let mut session = Session::new();
        session.conv = Some(Converting {
            segs: vec![
                SegState {
                    reading: "あ".into(),
                    cands: vec!["あ".into()],
                    expanded: false,
                    selected: 0,
                    source: SegmentSource::Conversion,
                    cloud: 0..0,
                },
                SegState {
                    reading: "い".into(),
                    cands: vec!["い".into()],
                    expanded: false,
                    selected: 0,
                    source: SegmentSource::Conversion,
                    cloud: 0..0,
                },
                SegState {
                    reading: "う".into(),
                    cands: vec!["う".into()],
                    expanded: false,
                    selected: 0,
                    source: SegmentSource::Conversion,
                    cloud: 0..0,
                },
            ],
            focus: 2,
            window: false,
            corrected: false,
            step: None,
        });
        session.handle(&conv, Key::ExtendSegment);
        let cv = session.conv.as_ref().unwrap();
        assert!(cv.focus < cv.segs.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resize_ignores_an_empty_last_segment() {
        let dir =
            std::env::temp_dir().join(format!("sweet-ime-resize-empty-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut bytes = Vec::new();
        crate::dict::build(&mut bytes, vec![], &["名詞,一般,*,*,*,*,*".into()], &[0i16]).unwrap();
        let p = dir.join("empty.dict");
        std::fs::write(&p, bytes).unwrap();
        let conv = crate::Converter::new(crate::Dictionary::open(&p).unwrap());
        let seg = |reading: &str| SegState {
            reading: reading.into(),
            cands: vec![reading.into()],
            expanded: false,
            selected: 0,
            source: SegmentSource::Conversion,
            cloud: 0..0,
        };
        for key in [Key::ExtendSegment, Key::ShrinkSegment] {
            let mut session = Session::new();
            session.conv = Some(Converting {
                segs: vec![seg("あ"), seg("")],
                focus: 1,
                window: false,
                corrected: false,
                step: None,
            });
            session.handle(&conv, key);
            let cv = session.conv.as_ref().unwrap();
            assert_eq!(cv.segs.len(), 2);
            assert_eq!(cv.focus, 1);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
