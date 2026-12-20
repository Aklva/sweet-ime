//! Incremental romaji -> hiragana composer.
//!
//! The built-in table follows the common Japanese IME conventions (Hepburn +
//! Kunrei variants, `x`/`l` small kana, `nn`/`n'` for ん, doubled consonants
//! for っ). Users can replace it with their own table (see [`set_rules`]).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, OnceLock, RwLock};

#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0 ^ 0xcbf2_9ce4_8422_2325;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        self.0 = h;
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;
type FastSet<K> = HashSet<K, BuildHasherDefault<FastHasher>>;

/// (input, output) rows of the built-in table.
const BASE: &[(&str, &str)] = &[
    ("a", "あ"),
    ("i", "い"),
    ("u", "う"),
    ("e", "え"),
    ("o", "お"),
    ("ka", "か"),
    ("ki", "き"),
    ("ku", "く"),
    ("ke", "け"),
    ("ko", "こ"),
    ("sa", "さ"),
    ("si", "し"),
    ("shi", "し"),
    ("su", "す"),
    ("se", "せ"),
    ("so", "そ"),
    ("ta", "た"),
    ("ti", "ち"),
    ("chi", "ち"),
    ("tu", "つ"),
    ("tsu", "つ"),
    ("te", "て"),
    ("to", "と"),
    ("na", "な"),
    ("ni", "に"),
    ("nu", "ぬ"),
    ("ne", "ね"),
    ("no", "の"),
    ("ha", "は"),
    ("hi", "ひ"),
    ("hu", "ふ"),
    ("fu", "ふ"),
    ("he", "へ"),
    ("ho", "ほ"),
    ("ma", "ま"),
    ("mi", "み"),
    ("mu", "む"),
    ("me", "め"),
    ("mo", "も"),
    ("ya", "や"),
    ("yu", "ゆ"),
    ("yo", "よ"),
    ("ye", "いぇ"),
    ("yi", "い"),
    ("ra", "ら"),
    ("ri", "り"),
    ("ru", "る"),
    ("re", "れ"),
    ("ro", "ろ"),
    ("wa", "わ"),
    ("wi", "うぃ"),
    ("wu", "う"),
    ("we", "うぇ"),
    ("wo", "を"),
    ("ga", "が"),
    ("gi", "ぎ"),
    ("gu", "ぐ"),
    ("ge", "げ"),
    ("go", "ご"),
    ("za", "ざ"),
    ("zi", "じ"),
    ("ji", "じ"),
    ("zu", "ず"),
    ("ze", "ぜ"),
    ("zo", "ぞ"),
    ("da", "だ"),
    ("di", "ぢ"),
    ("du", "づ"),
    ("de", "で"),
    ("do", "ど"),
    ("ba", "ば"),
    ("bi", "び"),
    ("bu", "ぶ"),
    ("be", "べ"),
    ("bo", "ぼ"),
    ("pa", "ぱ"),
    ("pi", "ぴ"),
    ("pu", "ぷ"),
    ("pe", "ぺ"),
    ("po", "ぽ"),
    ("va", "ゔぁ"),
    ("vi", "ゔぃ"),
    ("vu", "ゔ"),
    ("ve", "ゔぇ"),
    ("vo", "ゔぉ"),
    // Yoon
    ("kya", "きゃ"),
    ("kyi", "きぃ"),
    ("kyu", "きゅ"),
    ("kye", "きぇ"),
    ("kyo", "きょ"),
    ("gya", "ぎゃ"),
    ("gyi", "ぎぃ"),
    ("gyu", "ぎゅ"),
    ("gye", "ぎぇ"),
    ("gyo", "ぎょ"),
    ("sya", "しゃ"),
    ("syi", "しぃ"),
    ("syu", "しゅ"),
    ("sye", "しぇ"),
    ("syo", "しょ"),
    ("sha", "しゃ"),
    ("shu", "しゅ"),
    ("she", "しぇ"),
    ("sho", "しょ"),
    ("zya", "じゃ"),
    ("zyi", "じぃ"),
    ("zyu", "じゅ"),
    ("zye", "じぇ"),
    ("zyo", "じょ"),
    ("ja", "じゃ"),
    ("ju", "じゅ"),
    ("je", "じぇ"),
    ("jo", "じょ"),
    ("jya", "じゃ"),
    ("jyi", "じぃ"),
    ("jyu", "じゅ"),
    ("jye", "じぇ"),
    ("jyo", "じょ"),
    ("tya", "ちゃ"),
    ("tyi", "ちぃ"),
    ("tyu", "ちゅ"),
    ("tye", "ちぇ"),
    ("tyo", "ちょ"),
    ("cha", "ちゃ"),
    ("chu", "ちゅ"),
    ("che", "ちぇ"),
    ("cho", "ちょ"),
    ("cya", "ちゃ"),
    ("cyi", "ちぃ"),
    ("cyu", "ちゅ"),
    ("cye", "ちぇ"),
    ("cyo", "ちょ"),
    ("dya", "ぢゃ"),
    ("dyi", "ぢぃ"),
    ("dyu", "ぢゅ"),
    ("dye", "ぢぇ"),
    ("dyo", "ぢょ"),
    ("nya", "にゃ"),
    ("nyi", "にぃ"),
    ("nyu", "にゅ"),
    ("nye", "にぇ"),
    ("nyo", "にょ"),
    ("hya", "ひゃ"),
    ("hyi", "ひぃ"),
    ("hyu", "ひゅ"),
    ("hye", "ひぇ"),
    ("hyo", "ひょ"),
    ("bya", "びゃ"),
    ("byi", "びぃ"),
    ("byu", "びゅ"),
    ("bye", "びぇ"),
    ("byo", "びょ"),
    ("pya", "ぴゃ"),
    ("pyi", "ぴぃ"),
    ("pyu", "ぴゅ"),
    ("pye", "ぴぇ"),
    ("pyo", "ぴょ"),
    ("mya", "みゃ"),
    ("myi", "みぃ"),
    ("myu", "みゅ"),
    ("mye", "みぇ"),
    ("myo", "みょ"),
    ("rya", "りゃ"),
    ("ryi", "りぃ"),
    ("ryu", "りゅ"),
    ("rye", "りぇ"),
    ("ryo", "りょ"),
    ("fa", "ふぁ"),
    ("fi", "ふぃ"),
    ("fe", "ふぇ"),
    ("fo", "ふぉ"),
    ("fya", "ふゃ"),
    ("fyu", "ふゅ"),
    ("fyo", "ふょ"),
    ("tsa", "つぁ"),
    ("tsi", "つぃ"),
    ("tse", "つぇ"),
    ("tso", "つぉ"),
    ("thi", "てぃ"),
    ("thu", "てゅ"),
    ("dhi", "でぃ"),
    ("dhu", "でゅ"),
    ("twu", "とぅ"),
    ("dwu", "どぅ"),
    ("whi", "うぃ"),
    ("whe", "うぇ"),
    ("who", "うぉ"),
    ("wyi", "ゐ"),
    ("wye", "ゑ"),
    ("qa", "くぁ"),
    ("qi", "くぃ"),
    ("qu", "くぅ"),
    ("qe", "くぇ"),
    ("qo", "くぉ"),
    ("kwa", "くぁ"),
    ("gwa", "ぐぁ"),
    // Small kana
    ("xa", "ぁ"),
    ("xi", "ぃ"),
    ("xu", "ぅ"),
    ("xe", "ぇ"),
    ("xo", "ぉ"),
    ("la", "ぁ"),
    ("li", "ぃ"),
    ("lu", "ぅ"),
    ("le", "ぇ"),
    ("lo", "ぉ"),
    ("xya", "ゃ"),
    ("xyu", "ゅ"),
    ("xyo", "ょ"),
    ("lya", "ゃ"),
    ("lyu", "ゅ"),
    ("lyo", "ょ"),
    ("xtu", "っ"),
    ("xtsu", "っ"),
    ("ltu", "っ"),
    ("ltsu", "っ"),
    ("xwa", "ゎ"),
    ("lwa", "ゎ"),
    ("xka", "ゕ"),
    ("xke", "ゖ"),
    // N
    ("nn", "ん"),
    ("n'", "ん"),
    ("xn", "ん"),
    // Symbols
    ("-", "ー"),
    (",", "、"),
    (".", "。"),
    ("[", "「"),
    ("]", "」"),
    ("~", "〜"),
    ("/", "・"),
    ("z/", "・"),
    ("z.", "…"),
    ("z,", "‥"),
    ("zh", "←"),
    ("zj", "↓"),
    ("zk", "↑"),
    ("zl", "→"),
    ("z-", "〜"),
    ("z[", "『"),
    ("z]", "』"),
    ("!", "！"),
    ("?", "？"),
    ("(", "（"),
    (")", "）"),
    ("@", "＠"),
    ("#", "＃"),
    ("$", "＄"),
    ("%", "％"),
    ("^", "＾"),
    ("&", "＆"),
    ("*", "＊"),
    ("_", "＿"),
    ("+", "＋"),
    ("=", "＝"),
    ("{", "｛"),
    ("}", "｝"),
    ("|", "｜"),
    ("\\", "￥"),
    (";", "；"),
    (":", "："),
    ("'", "’"),
    ("\"", "”"),
    ("<", "＜"),
    (">", "＞"),
    ("`", "‘"),
];

/// One table row, as in Mozc's romaji table: typing `input` emits `output`
/// and pushes `next` back as the start of the following input
/// (`tt` -> `っ` + `t`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rule {
    pub input: String,
    pub output: String,
    pub next: String,
}

impl Rule {
    pub fn new(input: &str, output: &str, next: &str) -> Self {
        Self {
            input: input.into(),
            output: output.into(),
            next: next.into(),
        }
    }
}

/// The built-in table as editable rows, including the generated doubled
/// consonant and `n` + consonant rows.
pub fn default_rules() -> Vec<Rule> {
    let mut rules: Vec<Rule> = BASE.iter().map(|(k, v)| Rule::new(k, v, "")).collect();
    // A lone n is ん when nothing can follow it (end of input, digits).
    rules.push(Rule::new("n", "ん", ""));
    // Doubled consonants -> っ + consonant.
    for c in "bcdfghjklmpqrstvxyz".chars() {
        rules.push(Rule::new(&format!("{c}{c}"), "っ", &c.to_string()));
    }
    // Repeated w is laughter (wwww), not っ + わ, which no word starts with.
    rules.push(Rule::new("ww", "w", "w"));
    // n + consonant -> ん + consonant.
    for c in "bcdfghjklmpqrstvwxz".chars() {
        rules.push(Rule::new(&format!("n{c}"), "ん", &c.to_string()));
    }
    rules
}

/// Longest `input` or `next` a table row may have, in characters. The table
/// stores every prefix of every input, so long keys would cost memory.
pub const MAX_KEY_CHARS: usize = 32;

/// Longest `output` a table row may have, in characters. Prevents a single
/// keystroke from expanding into an unbounded preedit string.
pub const MAX_OUTPUT_CHARS: usize = 64;

/// Largest romaji table file that is read, in bytes.
pub const MAX_TABLE_BYTES: u64 = 1 << 20;

/// Returns a short Japanese reason if `rule` cannot be loaded by [`parse_rules_counted`],
/// or `None` when the row is valid.
pub fn validate_rule(rule: &Rule) -> Option<&'static str> {
    if rule.input.is_empty() {
        return Some("入力が空です");
    }
    for field in [&rule.input, &rule.output, &rule.next] {
        if field.contains(['\0', '\t', '\r', '\n']) {
            return Some("タブ・改行・NUL は使えません");
        }
    }
    if rule.input.starts_with('\u{feff}') {
        return Some("入力の先頭に BOM (U+FEFF) は使えません");
    }
    if rule.input.chars().count() > MAX_KEY_CHARS {
        return Some("入力は 32 文字以内にしてください");
    }
    if rule.output.chars().count() > MAX_OUTPUT_CHARS {
        return Some("出力は 64 文字以内にしてください");
    }
    if rule.next.chars().count() > MAX_KEY_CHARS {
        return Some("次の入力は 32 文字以内にしてください");
    }
    None
}

/// Reads tab-separated rows (`input`, `output`, optional `next`), the format
/// Mozc and Google Japanese Input export. Lines without a tab are ignored.
/// Rows rejected by [`validate_rule`] (empty `input`, `input`/`next` longer than
/// [`MAX_KEY_CHARS`], `output` longer than [`MAX_OUTPUT_CHARS`], or NUL) are skipped.
pub fn parse_rules(text: &str) -> Vec<Rule> {
    parse_rules_counted(text).0
}

/// [`parse_rules`], also returning how many rows it skipped.
pub fn parse_rules_counted(text: &str) -> (Vec<Rule>, usize) {
    let mut skipped = 0;
    let rules = text
        .trim_start_matches('\u{feff}')
        .lines()
        .filter_map(|line| {
            let mut cols = line.split('\t');
            let input = cols.next()?;
            let output = cols.next()?;
            let next = cols.next().unwrap_or("");
            let rule = Rule::new(input, output, next);
            let ok = !line.contains('\0') && validate_rule(&rule).is_none();
            skipped += usize::from(!ok);
            ok.then_some(rule)
        })
        .collect();
    (rules, skipped)
}

/// Writes rows in the format [`parse_rules`] reads.
pub fn format_rules(rules: &[Rule]) -> String {
    let mut out = String::new();
    for r in rules.iter().filter(|r| validate_rule(r).is_none()) {
        out.push_str(&r.input);
        out.push('\t');
        out.push_str(&r.output);
        if !r.next.is_empty() {
            out.push('\t');
            out.push_str(&r.next);
        }
        out.push('\n');
    }
    out
}

/// The most common built-in composer states are empty or one pending
/// consonant. Store their letter transitions in one compact string.
#[derive(Debug, Default)]
struct Letters {
    text: String,
    offsets: Vec<[u16; 3]>,
}

impl Letters {
    fn compile(table: &Table) -> Self {
        let mut steps = Self::default();
        for pending in std::iter::once(None).chain(('a'..='z').map(Some)) {
            for ch in 'a'..='z' {
                let mut c = Composer::new();
                if let Some(prev) = pending {
                    c.pending.push(prev);
                }
                c.pending.push(ch);
                c.resolve(table, false);
                let start = steps.text.len();
                steps.text.push_str(c.kana());
                let middle = steps.text.len();
                steps.text.push_str(c.pending());
                let end = steps.text.len();
                assert!(end <= u16::MAX as usize);
                steps
                    .offsets
                    .push([start as u16, middle as u16, end as u16]);
            }
        }
        steps
    }
}

/// A compiled romaji table.
#[derive(Debug)]
pub struct Table {
    letters: Letters,
    exact: FastMap<Box<str>, (Box<str>, Box<str>)>,
    /// All proper prefixes of every input key.
    prefixes: FastSet<Box<str>>,
}

impl Table {
    /// Later rows win over earlier rows with the same input. Inputs are
    /// lowercased because the composer lowercases keystrokes.
    pub fn new(rules: &[Rule]) -> Self {
        let mut exact = FastMap::default();
        for r in rules.iter().filter(|r| !r.input.is_empty()) {
            exact.insert(
                r.input.to_ascii_lowercase().into_boxed_str(),
                (
                    r.output.as_str().into(),
                    r.next.to_ascii_lowercase().into_boxed_str(),
                ),
            );
        }
        let mut prefixes = FastSet::default();
        for k in exact.keys() {
            for (i, _) in k.char_indices().skip(1) {
                prefixes.insert(k[..i].into());
            }
        }
        Self {
            exact,
            prefixes,
            letters: Letters::default(),
        }
    }

    /// Converts a whole romaji string with this table.
    pub fn to_hiragana(&self, romaji: &str) -> String {
        let mut c = Composer {
            kana: String::with_capacity(romaji.len() * 3 / 2),
            pending: String::with_capacity(8),
        };
        for ch in romaji.chars() {
            c.push_with(self, ch);
        }
        c.resolve(self, true);
        c.kana
    }
}

fn builtin() -> &'static Arc<Table> {
    static TABLE: OnceLock<Arc<Table>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = Table::new(&default_rules());
        t.letters = Letters::compile(&t);
        Arc::new(t)
    })
}

pub(crate) static HAS_CUSTOM: AtomicBool = AtomicBool::new(false);
static CUSTOM: RwLock<Option<Arc<Table>>> = RwLock::new(None);

/// Runs `f` with the active table without locking or refcounting when the
/// built-in table is in use.
#[inline]
pub(crate) fn with_active<R>(f: impl FnOnce(&Table) -> R) -> R {
    if !HAS_CUSTOM.load(std::sync::atomic::Ordering::Acquire) {
        return f(builtin());
    }
    let custom = CUSTOM.read().unwrap_or_else(|e| e.into_inner()).clone();
    match custom {
        Some(t) => f(&t),
        None => f(builtin()),
    }
}

/// Comma and period used in Japanese input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PunctuationStyle {
    #[default]
    Japanese,
    Fullwidth,
    JapaneseComma,
    JapanesePeriod,
}

impl PunctuationStyle {
    pub const ALL: [Self; 4] = [
        Self::Japanese,
        Self::Fullwidth,
        Self::JapaneseComma,
        Self::JapanesePeriod,
    ];

    pub const fn id(self) -> &'static str {
        match self {
            Self::Japanese => "japanese",
            Self::Fullwidth => "fullwidth",
            Self::JapaneseComma => "japanese_comma",
            Self::JapanesePeriod => "japanese_period",
        }
    }

    /// The pair as shown in the settings ("、。").
    pub const fn label(self) -> &'static str {
        match self {
            Self::Japanese => "、。",
            Self::Fullwidth => "，．",
            Self::JapaneseComma => "、．",
            Self::JapanesePeriod => "，。",
        }
    }

    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|style| style.id() == id.trim())
    }

    pub const fn comma(self) -> &'static str {
        match self {
            Self::Japanese | Self::JapaneseComma => "、",
            Self::Fullwidth | Self::JapanesePeriod => "，",
        }
    }

    pub const fn period(self) -> &'static str {
        match self {
            Self::Japanese | Self::JapanesePeriod => "。",
            Self::Fullwidth | Self::JapaneseComma => "．",
        }
    }
}

thread_local! {
    static PUNCTUATION: Cell<PunctuationStyle> = const { Cell::new(PunctuationStyle::Japanese) };
    static HALFWIDTH_SYMBOLS: Cell<bool> = const { Cell::new(false) };
}

/// Makes composers on this thread emit `style`'s comma/period and optionally
/// half-width ASCII symbols until the scope drops. Per thread, so sessions
/// with different options (and tests running in parallel) do not mix.
pub(crate) struct PunctuationScope(PunctuationStyle, bool);

impl PunctuationScope {
    #[cfg(test)]
    pub(crate) fn enter(style: PunctuationStyle) -> Self {
        Self::enter_with(style, false)
    }

    pub(crate) fn enter_with(style: PunctuationStyle, halfwidth_symbols: bool) -> Self {
        Self(
            PUNCTUATION.replace(style),
            HALFWIDTH_SYMBOLS.replace(halfwidth_symbols),
        )
    }
}

impl Drop for PunctuationScope {
    fn drop(&mut self) {
        PUNCTUATION.set(self.0);
        HALFWIDTH_SYMBOLS.set(self.1);
    }
}

impl PunctuationScope {
    /// The table's own 、 and 。 with full-width symbols, for readings cached
    /// across sessions.
    pub(crate) fn canonical() -> Self {
        Self::enter_with(PunctuationStyle::Japanese, false)
    }
}

/// Returns the half-width ASCII string for a single-key symbol input when
/// `halfwidth_symbols` is enabled. Leaves `,`/`.` to `PunctuationStyle`, `-`
/// as `ー`, and `[`/`]` as `「`/`」`.
fn halfwidth_symbol(input: &str) -> Option<&'static str> {
    match input {
        "!" => Some("!"),
        "?" => Some("?"),
        "(" => Some("("),
        ")" => Some(")"),
        "@" => Some("@"),
        "#" => Some("#"),
        "$" => Some("$"),
        "%" => Some("%"),
        "^" => Some("^"),
        "&" => Some("&"),
        "*" => Some("*"),
        "_" => Some("_"),
        "+" => Some("+"),
        "=" => Some("="),
        "{" => Some("{"),
        "}" => Some("}"),
        "|" => Some("|"),
        "\\" => Some("\\"),
        ";" => Some(";"),
        ":" => Some(":"),
        "'" => Some("'"),
        "\"" => Some("\""),
        "<" => Some("<"),
        ">" => Some(">"),
        "`" => Some("`"),
        "~" => Some("~"),
        "/" => Some("/"),
        _ => None,
    }
}

fn emit_output<'a>(
    input: &str,
    out: &'a str,
    style: PunctuationStyle,
    halfwidth_symbols: bool,
) -> &'a str {
    if halfwidth_symbols && let Some(half) = halfwidth_symbol(input) {
        return half;
    }
    punctuate(out, style)
}

/// `text` with ， and ． as the 、 and 。 they stand for. Byte offsets do
/// not change (each is three bytes in UTF-8).
pub(crate) fn canonical_punctuation(text: &str) -> std::borrow::Cow<'_, str> {
    if text.contains(['，', '．']) {
        std::borrow::Cow::Owned(text.replace('，', "、").replace('．', "。"))
    } else {
        std::borrow::Cow::Borrowed(text)
    }
}

fn punctuate(out: &str, style: PunctuationStyle) -> &str {
    match out {
        "、" => style.comma(),
        "。" => style.period(),
        _ => out,
    }
}

/// Replaces the table every composer in this process uses. `None` or a
/// list without rows restores the built-in table.
pub fn set_rules(rules: Option<&[Rule]>) {
    let table = rules
        .filter(|r| r.iter().any(|r| !r.input.is_empty()))
        .map(|r| Arc::new(Table::new(r)));
    let has_custom = table.is_some();
    *CUSTOM.write().unwrap_or_else(|e| e.into_inner()) = table;
    HAS_CUSTOM.store(has_custom, std::sync::atomic::Ordering::Release);
}

/// Incremental composer. Feed ASCII keystrokes, read the hiragana text plus
/// the still-unresolved romaji tail.
#[derive(Default, Debug)]
pub struct Composer {
    kana: String,
    pending: String,
}

impl Clone for Composer {
    fn clone(&self) -> Self {
        Self {
            kana: self.kana.clone(),
            pending: self.pending.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.kana.clone_from(&source.kana);
        self.pending.clone_from(&source.pending);
    }
}

impl Composer {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn continues_with(&self, ch: char) -> bool {
        if self.pending().is_empty() {
            return false;
        }
        let next = format!("{}{ch}", self.pending());
        with_active(|table| {
            // The generated nl -> ん + l rule starts a new syllable.
            // A user override or a longer prefix still takes precedence.
            table.prefixes.contains(next.as_str())
                || table.exact.get(next.as_str()).is_some_and(|(out, carry)| {
                    !(next == "nl" && out.as_ref() == "ん" && carry.as_ref() == "l")
                })
        })
    }

    pub fn push(&mut self, ch: char) {
        with_active(|t| self.push_with(t, ch));
    }

    #[inline]
    pub(crate) fn push_with(&mut self, t: &Table, ch: char) {
        let ch = ch.to_ascii_lowercase();
        if ch.is_ascii_lowercase() && !t.letters.offsets.is_empty() && self.pending.len() <= 1 {
            let row = match self.pending.as_bytes() {
                [] => Some(0),
                &[c @ b'a'..=b'z'] => Some(usize::from(c - b'a') + 1),
                _ => None,
            };
            if let Some(row) = row {
                let [start, mid, end] = t.letters.offsets[row * 26 + ch as usize - 'a' as usize];
                self.kana
                    .push_str(&t.letters.text[start as usize..mid as usize]);
                self.pending.clear();
                self.pending
                    .push_str(&t.letters.text[mid as usize..end as usize]);
                return;
            }
        }
        self.pending.push(ch);
        self.resolve(t, false);
        if is_digit(ch) {
            self.number_separator();
        }
    }

    /// Between digits, 。 / ．, 、 / ，, and ： become ASCII `.`, `,`, and `:`
    /// ("5.5", "1,000", "10:30"); elsewhere they stay Japanese ("5。").
    fn number_separator(&mut self) {
        let mut tail = self.kana.chars().rev();
        let (Some(last), Some(sep), Some(before)) = (tail.next(), tail.next(), tail.next()) else {
            return;
        };
        if !is_digit(last) || !is_digit(before) {
            return;
        }
        let ascii = match sep {
            '。' | '．' => '.',
            '、' | '，' => ',',
            '：' => ':',
            _ => return,
        };
        let at = self.kana.len() - last.len_utf8() - sep.len_utf8();
        self.kana
            .replace_range(at..at + sep.len_utf8(), ascii.encode_utf8(&mut [0; 4]));
    }

    pub fn push_str(&mut self, s: &str) {
        with_active(|t| {
            for ch in s.chars() {
                self.push_with(t, ch);
            }
        });
    }

    fn resolve(&mut self, t: &Table, flush: bool) {
        // A user table can push back its own input forever ("a" -> "" + "a").
        let mut budget = 64 + 4 * self.pending.len();
        let style = PUNCTUATION.get();
        let halfwidth_symbols = HALFWIDTH_SYMBOLS.get();
        while !self.pending.is_empty() {
            if budget == 0 {
                self.kana.push_str(&self.pending);
                self.pending.clear();
                return;
            }
            budget -= 1;
            let is_prefix = t.prefixes.contains(self.pending.as_str());
            if !flush && is_prefix {
                return; // wait for more input
            }
            if let Some((out, rest)) = t.exact.get(self.pending.as_str()) {
                self.kana.push_str(emit_output(
                    self.pending.as_str(),
                    out,
                    style,
                    halfwidth_symbols,
                ));
                self.pending.clear();
                self.pending.push_str(rest);
                continue;
            }
            // No row matches the whole input: take the longest row that
            // matches its start ("n" in "n1"), or else emit one character.
            let longest = self
                .pending
                .char_indices()
                .rev()
                .map(|(i, _)| i)
                .filter(|&i| i > 0)
                .find_map(|i| t.exact.get(&self.pending[..i]).map(|e| (i, e)));
            if let Some((len, (out, rest))) = longest {
                self.kana.push_str(emit_output(
                    &self.pending[..len],
                    out,
                    style,
                    halfwidth_symbols,
                ));
                self.pending.replace_range(..len, rest);
            } else {
                let first = self.pending.remove(0);
                let mut buf = [0; 4];
                self.kana
                    .push_str(punctuate(first.encode_utf8(&mut buf), style));
            }
        }
    }

    /// Resolve trailing input (e.g. a lone `n` becomes `ん`).
    pub fn flush(&mut self) {
        with_active(|t| self.resolve(t, true));
    }

    #[inline]
    pub(crate) fn flush_with(&mut self, t: &Table) {
        self.resolve(t, true);
    }

    pub fn backspace(&mut self) -> bool {
        if self.pending.pop().is_some() {
            return true;
        }
        self.kana.pop().is_some()
    }

    pub fn kana(&self) -> &str {
        &self.kana
    }

    pub(crate) fn append_resolved(&mut self, suffix: &str) {
        self.kana.push_str(suffix);
    }

    pub fn pending(&self) -> &str {
        &self.pending
    }

    /// Text to display in the preedit: resolved kana + raw pending romaji.
    pub fn preedit(&self) -> String {
        format!("{}{}", self.kana, self.pending)
    }

    pub fn is_empty(&self) -> bool {
        self.kana.is_empty() && self.pending.is_empty()
    }

    pub fn clear(&mut self) {
        self.kana.clear();
        self.pending.clear();
    }
}

fn is_digit(c: char) -> bool {
    c.is_ascii_digit() || ('０'..='９').contains(&c)
}

/// Convert a whole romaji string to hiragana.
pub fn to_hiragana(romaji: &str) -> String {
    with_active(|t| t.to_hiragana(romaji))
}

/// Reconstructs a readable spelling when the original keystrokes are unavailable.
pub(crate) fn display_romaji(reading: &str) -> String {
    static REVERSE: OnceLock<HashMap<&str, &str>> = OnceLock::new();
    let table = REVERSE.get_or_init(|| {
        let mut table = HashMap::new();
        for &(keys, kana) in BASE {
            table.entry(kana).or_insert(keys);
        }
        table.extend([
            ("し", "shi"),
            ("ち", "chi"),
            ("つ", "tsu"),
            ("ふ", "fu"),
            ("じ", "ji"),
            ("しゃ", "sha"),
            ("しゅ", "shu"),
            ("しょ", "sho"),
            ("しぇ", "she"),
            ("ちゃ", "cha"),
            ("ちゅ", "chu"),
            ("ちょ", "cho"),
            ("ちぇ", "che"),
            ("じゃ", "ja"),
            ("じゅ", "ju"),
            ("じょ", "jo"),
            ("じぇ", "je"),
            ("，", ","),
            ("．", "."),
        ]);
        table
    });
    let kana: String = reading
        .chars()
        .map(|ch| match ch {
            'ァ'..='ヶ' => char::from_u32(ch as u32 - 0x60).unwrap(),
            _ => ch,
        })
        .collect();
    let syllable = |text: &str| {
        let mut ends = text
            .char_indices()
            .skip(1)
            .map(|(i, _)| i)
            .chain([text.len()]);
        let first = ends.next()?;
        ends.next()
            .and_then(|second| table.get(&text[..second]).map(|&keys| (keys, second)))
            .or_else(|| table.get(&text[..first]).map(|&keys| (keys, first)))
    };
    let mut rest = kana.as_str();
    let mut out = String::with_capacity(kana.len());
    while let Some(ch) = rest.chars().next() {
        let tail = &rest[ch.len_utf8()..];
        match ch {
            'ん' => {
                let next = syllable(tail).map_or(tail, |(keys, _)| keys);
                out.push_str(if next.starts_with(['a', 'i', 'u', 'e', 'o', 'n', 'y']) {
                    "n'"
                } else {
                    "n"
                });
                rest = tail;
            }
            'っ' => {
                let next = syllable(tail).and_then(|(keys, _)| keys.chars().next());
                if let Some(c) = next.filter(|&c| "bcdfghjklmpqrstvwxyz".contains(c)) {
                    out.push(c);
                } else {
                    out.push_str("xtsu");
                }
                rest = tail;
            }
            _ => {
                if let Some((keys, len)) = syllable(rest) {
                    out.push_str(keys);
                    rest = &rest[len..];
                } else {
                    out.push(ch);
                    rest = tail;
                }
            }
        }
    }
    out
}

/// Hiragana -> katakana (other characters pass through).
pub fn to_katakana(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            'ぁ'..='ゖ' => char::from_u32(c as u32 + 0x60).unwrap(),
            _ => c,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_letter_steps_match_general_composition() {
        let general = Table::new(&default_rules());
        for first in 'a'..='z' {
            for second in 'a'..='z' {
                for third in 'a'..='z' {
                    let keys = format!("{first}{second}{third}");
                    assert_eq!(
                        builtin().to_hiragana(&keys),
                        general.to_hiragana(&keys),
                        "{keys}"
                    );
                }
            }
        }
    }

    #[test]
    fn basic() {
        assert_eq!(to_hiragana("konnnichiha"), "こんにちは");
        assert_eq!(to_hiragana("kannji"), "かんじ");
        assert_eq!(to_hiragana("kanji"), "かんじ");
        assert_eq!(to_hiragana("gakkou"), "がっこう");
        assert_eq!(to_hiragana("shinbun"), "しんぶん");
        assert_eq!(to_hiragana("hon"), "ほん");
        assert_eq!(to_hiragana("kon'ya"), "こんや");
        assert_eq!(to_hiragana("tyotto"), "ちょっと");
        assert_eq!(to_hiragana("ra-menn"), "らーめん");
        assert_eq!(to_hiragana("watashiha,"), "わたしは、");
    }

    #[test]
    fn separators_between_digits() {
        assert_eq!(to_hiragana("5.5"), "5.5");
        assert_eq!(to_hiragana("1,000en"), "1,000えん");
        assert_eq!(to_hiragana("3.14"), "3.14");
        // Not between digits: Japanese punctuation.
        assert_eq!(to_hiragana("5."), "5。");
        assert_eq!(to_hiragana("5.desu"), "5。です");
        assert_eq!(to_hiragana("a.5"), "あ。5");
        // Typed one key at a time, the point turns once the digit comes.
        let mut c = Composer::new();
        c.push_str("5.");
        assert_eq!(c.preedit(), "5。");
        c.push('5');
        assert_eq!(c.preedit(), "5.5");
    }

    #[test]
    fn incremental() {
        let mut c = Composer::new();
        c.push_str("ky");
        assert_eq!(c.preedit(), "ky");
        c.push('o');
        assert_eq!(c.preedit(), "きょ");
        c.push('n');
        assert_eq!(c.preedit(), "きょn");
        c.flush();
        assert_eq!(c.kana(), "きょん");
    }

    #[test]
    fn katakana() {
        assert_eq!(to_katakana("こーひー"), "コーヒー");
    }

    #[test]
    fn display_romaji_handles_combined_kana_and_preserves_literal_input() {
        assert_eq!(
            display_romaji("こんにちは、がっこう！コーヒー Qwen3.6"),
            "kon'nichiha,gakkou!ko-hi- Qwen3.6"
        );
        assert_eq!(display_romaji("しゃちょっ"), "shachoxtsu");
        assert_eq!(display_romaji("ゐゑ"), "wyiwye");
        assert_eq!(display_romaji("うぃうぇ"), "wiwe");
    }

    #[test]
    fn default_rules_keep_the_builtin_behavior() {
        let t = Table::new(&default_rules());
        assert_eq!(t.to_hiragana("konnnichiha"), "こんにちは");
        assert_eq!(t.to_hiragana("kon'ya"), "こんや");
        assert_eq!(t.to_hiragana("shinbun"), "しんぶん");
        assert_eq!(t.to_hiragana("n1"), "ん1");
        assert_eq!(t.to_hiragana("ky"), "ky");
        assert_eq!(t.to_hiragana("xk"), "xk");
        assert_eq!(t.to_hiragana("kusawwwww"), "くさwwwww");
        assert_eq!(t.to_hiragana("wwa"), "wわ");
        assert_eq!(t.to_hiragana("wyiwye"), "ゐゑ");
        // wi and we stay うぃ and うぇ, which is why ゐ and ゑ need wy.
        assert_eq!(t.to_hiragana("wiwe"), "うぃうぇ");
        assert_eq!(t.to_hiragana("kitte"), "きって");
    }

    #[test]
    fn rules_round_trip_through_tsv() {
        let rules = default_rules();
        assert_eq!(parse_rules(&format_rules(&rules)), rules);
        let mozc = "\u{feff}a\tあ\r\nkk\tっ\tk\r\n\r\nno tab\n";
        assert_eq!(
            parse_rules(mozc),
            vec![Rule::new("a", "あ", ""), Rule::new("kk", "っ", "k")]
        );
        let long = "k".repeat(MAX_KEY_CHARS + 1);
        let long_out = "あ".repeat(MAX_OUTPUT_CHARS + 1);
        let text = format!("{long}\tか\nka\tか\t{long}\nka\t{long_out}\na\0\tあ\n\tえ\nko\tこ\n");
        assert_eq!(
            parse_rules_counted(&text),
            (vec![Rule::new("ko", "こ", "")], 5)
        );
    }

    #[test]
    fn custom_rules_compose_with_next_input() {
        let mut rules = default_rules();
        rules.push(Rule::new("t'i", "てぃ", ""));
        rules.push(Rule::new("ka", "カ", ""));
        rules.push(Rule::new("q", "ん", ""));
        rules.push(Rule::new(";", "っ", ""));
        rules.push(Rule::new("zz", "ざ", "z"));
        let t = Table::new(&rules);
        assert_eq!(t.to_hiragana("t'i"), "てぃ");
        assert_eq!(t.to_hiragana("kaq"), "カん");
        assert_eq!(t.to_hiragana("ki;te"), "きって");
        assert_eq!(t.to_hiragana("zza"), "ざざ");
    }

    #[test]
    fn flush_uses_a_shorter_rule_when_the_longer_rule_is_incomplete() {
        let table = Table::new(&[Rule::new("a", "あ", ""), Rule::new("abc", "え", "")]);
        assert_eq!(table.to_hiragana("ab"), "あb");
        assert_eq!(table.to_hiragana("abc"), "え");
    }

    #[test]
    fn rows_that_push_back_their_own_input_do_not_hang() {
        let t = Table::new(&[Rule::new("a", "", "a")]);
        assert_eq!(t.to_hiragana("ab"), "ab");
    }

    #[test]
    fn qu_composes_small_u_incrementally() {
        let mut composer = Composer::new();
        composer.push('q');
        assert_eq!(composer.pending(), "q");
        composer.push('u');
        assert_eq!(composer.kana(), "くぅ");
        assert!(composer.pending().is_empty());
    }
}
