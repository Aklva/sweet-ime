//! JNI bindings over the Sweet IME engine, used by the Android input method
//! (`android/`, class `io.github.sweetime.Native`).
//!
//! One `Context` per keyboard. Every call that changes the state returns a
//! snapshot string (see [`Context::snapshot`]); the Java side parses it and
//! updates the composing text and the candidate bar.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use sweet_engine::{
    Converter, Dictionary, KanaForm, Key, ListKind, Session, SpanAttr, alpha_feedback, paths,
};

mod ffi;
pub use ffi::*;

/// Key codes the Java side sends for keys that are not characters.
pub const KEY_BACKSPACE: i32 = -1;
pub const KEY_ENTER: i32 = -2;
pub const KEY_SPACE: i32 = -3;
pub const KEY_LEFT: i32 = -4;
pub const KEY_RIGHT: i32 = -5;
pub const KEY_ESCAPE: i32 = -6;
pub const KEY_EXPAND: i32 = -7;
pub const KEY_KANA_VARIANT: i32 = -8;
pub const KEY_HALF_SPACE: i32 = -9;
pub const KEY_UP: i32 = -10;
pub const KEY_DOWN: i32 = -11;
pub const KEY_DELETE: i32 = -12;
pub const KEY_TAB: i32 = -13;
pub const KEY_HOME: i32 = -14;
pub const KEY_END: i32 = -15;
pub const KEY_PAGE_UP: i32 = -16;
pub const KEY_PAGE_DOWN: i32 = -17;
pub const KEY_SHRINK_SEGMENT: i32 = -18;
pub const KEY_EXTEND_SEGMENT: i32 = -19;
pub const KEY_TO_HIRAGANA: i32 = -20;
pub const KEY_TO_KATAKANA: i32 = -21;
pub const KEY_TO_HALF_KATAKANA: i32 = -22;
pub const KEY_TO_FULL_ASCII: i32 = -23;
pub const KEY_TO_HALF_ASCII: i32 = -24;
pub const KEY_KANA_SMALL: i32 = -25;
pub const KEY_KANA_VOICED: i32 = -26;
pub const KEY_KANA_SEMI_VOICED: i32 = -27;
/// Added to a letter typed with Shift.
pub const SHIFTED: i32 = 0x4000_0000;

/// Field and item separators in a snapshot.
const FIELD: char = '\u{1f}';
const ITEM: char = '\u{1e}';

static DICT_PATH: OnceLock<PathBuf> = OnceLock::new();

/// Whether the last field started may send Alpha feedback, for the debug menu.
static FEEDBACK_FIELD: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

/// The Alpha feedback state for the settings screen's debug menu.
pub fn feedback_debug(consent_file: &Path) -> String {
    let field = FEEDBACK_FIELD
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let field = if field.is_empty() {
        "まだ入力欄を開いていません".to_string()
    } else {
        field
    };
    format!(
        "最後に開いた入力欄: {field}\n{}",
        alpha_feedback::debug_report(alpha_feedback::consent_at(consent_file).is_some())
    )
}

/// The converter shared by every keyboard in the process, rebuilt when the
/// zenz model is installed or removed.
static CONV: RwLock<Option<Shared>> = RwLock::new(None);

struct Shared {
    conv: Arc<Converter>,
    /// The model file the reranker was loaded from, if any.
    zenz: Option<PathBuf>,
}

/// The zenz model to use: installed and turned on in the settings.
fn wanted_zenz(neural: bool) -> Option<PathBuf> {
    paths::zenz_file().filter(|p| neural && p.is_file())
}

fn build(dict: &Path, zenz: Option<&Path>) -> Option<Converter> {
    let mut conv = paths::with_user_data(Converter::new(Dictionary::open(dict).ok()?));
    // The cache saves quantizing the model each time the process starts.
    let cache = paths::zenz_cache_dir();
    if let Some(z) = zenz.and_then(|p| sweet_zenz::Zenz::load_with_cache(p, cache.as_deref()).ok())
    {
        conv = conv.with_reranker(Box::new(sweet_zenz::ZenzReranker::new(z)));
    }
    let o = paths::load_options();
    conv.apply_options(&o);
    Some(conv)
}

/// Frees what the loaded converter keeps only to speed up the next
/// conversion (the AI model's prompt state and scratch buffers), while the
/// keyboard is hidden. Does not load the converter.
pub fn release_memory() {
    if let Some(s) = CONV.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        s.conv.release_memory();
    }
}

/// The shared converter; `None` before `init` names the dictionary.
pub fn converter() -> Option<Arc<Converter>> {
    if let Some(s) = CONV.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
        return Some(s.conv.clone());
    }
    refresh_converter();
    CONV.read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|s| s.conv.clone())
}

/// Loads the converter, or loads it again when the model to use changed
/// (downloaded, removed, or AI conversion turned on or off), and applies
/// the settings.
pub fn refresh_converter() {
    let _ = refresh_converter_with_options();
}

fn refresh_converter_with_options() -> Option<sweet_engine::Options> {
    let dict = DICT_PATH.get()?;
    paths::apply_romaji_table();
    let o = paths::load_options();
    let zenz = wanted_zenz(o.neural);
    {
        let slot = CONV.read().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = slot.as_ref()
            && s.zenz == zenz
        {
            s.conv.apply_options(&o);
            return Some(o);
        }
    }
    // Build outside CONV.write() so heavy model loading does not block readers.
    // A model that fails to load leaves the dictionary-only converter.
    let conv = build(dict, zenz.as_deref());
    let loaded = conv.as_ref().is_some_and(|c| c.reranker_loaded());
    if let Some(conv) = conv {
        let mut slot = CONV.write().unwrap_or_else(|e| e.into_inner());
        *slot = Some(Shared {
            conv: Arc::new(conv),
            zenz: zenz.filter(|_| loaded),
        });
    }
    Some(o)
}

/// Converts `hf_dir` (config.json, model.safetensors, vocab.json,
/// merges.txt from Hugging Face) or a GPT-2 `.gguf` file into the model file the IME loads, then
/// checks that it loads. Returns an error message on failure.
pub fn pack_zenz(hf_dir: &Path, out: &Path) -> Result<(), String> {
    let tmp = out.with_extension("swz.new");
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let result = (|| -> Result<(), String> {
        sweet_zenz::Zenz::pack(hf_dir, &tmp).map_err(|e| e.to_string())?;
        let z = sweet_zenz::Zenz::load(&tmp).map_err(|e| e.to_string())?;
        if z.generate(&sweet_zenz::Zenz::prompt("きょう", ""), 4)
            .is_empty()
        {
            return Err("the model produced no text".into());
        }
        drop(z);
        std::fs::rename(&tmp, out).map_err(|e| e.to_string())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// The best conversion of `reading` (with the model when loaded): runs on
/// a background thread for live conversion.
pub fn refine(reading: &str, left_context: &str) -> Option<String> {
    let conv = converter()?;
    let flag = Arc::new(AtomicBool::new(false));
    *REFINING.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&flag));
    let surface =
        sweet_engine::cancel::with_flag(&flag, || conv.refine_live(reading, left_context));
    let mut refining = REFINING.lock().unwrap_or_else(|e| e.into_inner());
    if refining
        .as_ref()
        .is_some_and(|current| Arc::ptr_eq(current, &flag))
    {
        *refining = None;
    }
    surface.filter(|_| !flag.load(Ordering::Relaxed))
}

/// The cancellation flag of the running [`refine`].
static REFINING: Mutex<Option<Arc<AtomicBool>>> = Mutex::new(None);

/// Stops the running [`refine`] between model layers; it then returns `None`.
pub fn cancel_refine() {
    if let Some(flag) = REFINING.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
        flag.store(true, Ordering::Relaxed);
    }
}

/// Points the per-user files at `files_dir` (the app's private storage)
/// and loads the dictionary at `dict`. Returns whether it loaded.
pub fn init(dict: PathBuf, files_dir: &str) -> bool {
    let _ = DICT_PATH.get_or_init(|| {
        let base = Path::new(files_dir).join("sweet-ime");
        paths::set_config_dir_override(base.clone());
        paths::set_data_dir_override(base);
        paths::set_cache_dir_override(Path::new(files_dir).join("cache").join("sweet-ime"));
        dict
    });
    converter().is_some()
}

pub struct Context {
    session: Session,
    /// Candidates shown before the suggestions while typing: the text as
    /// shown and its reading, each committed as is when tapped.
    typed: Vec<String>,
    cloud: Vec<String>,
    /// For each candidate after `typed` and `cloud`, its session list index.
    listed: Vec<usize>,
    /// The field is a password or asks not to be learned from (a private
    /// browser tab); the session learns nothing there if the option is on.
    private_field: bool,
    /// The field may contribute Alpha feedback (an ordinary text field), as
    /// the Java side judged from its input type.
    feedback_field: bool,
    /// The field's Android input type; 0 when no editor is focused.
    input_type: i32,
    /// The consent in effect for this field, read when the field started.
    feedback: Option<alpha_feedback::Consent>,
}

impl Default for Context {
    fn default() -> Self {
        Self::new()
    }
}

impl Context {
    pub fn new() -> Self {
        let mut session = Session::new();
        session.options = paths::load_options();
        Self {
            session,
            typed: Vec::new(),
            cloud: Vec::new(),
            listed: Vec::new(),
            private_field: false,
            feedback_field: false,
            input_type: 0,
            feedback: None,
        }
    }

    pub fn set_private(&mut self, on: bool) {
        self.private_field = on;
        self.session.private = on && self.session.options.private_fields;
        if on {
            self.cloud.clear();
            self.session.set_left_context("");
        }
        self.refresh_feedback();
    }

    pub fn private_mode(&self) -> bool {
        self.session.options.private_mode
    }

    /// Whether the new field is an ordinary text field that may send
    /// feedback; the consent file is read again here.
    pub fn set_feedback_field(&mut self, on: bool, input_type: i32) {
        self.feedback_field = on;
        self.input_type = input_type;
        self.refresh_feedback();
    }

    fn refresh_feedback(&mut self) {
        let consent = alpha_feedback::consent();
        let status = if consent.is_none() {
            "同意なし"
        } else if self.private_field {
            "対象外(パスワード欄か、学習しないよう求める欄)"
        } else if !self.feedback_field {
            "対象外(ふつうの文章以外の入力欄)"
        } else {
            "対象"
        };
        // A window without an editor (such as this settings screen) also
        // starts input; keep the last real field's status for the debug menu.
        if self.input_type != 0 {
            *FEEDBACK_FIELD.lock().unwrap_or_else(|e| e.into_inner()) =
                format!("{status} [inputType=0x{:x}]", self.input_type);
        }
        self.feedback = consent.filter(|_| self.feedback_field && !self.private_field);
        self.session.capture_feedback = self.feedback.is_some();
    }

    /// Queues the conversion just committed, if this field takes part and
    /// the consent has not been withdrawn since the field started.
    fn report_feedback(&self, commit: &str) {
        let Some(consent) = &self.feedback else {
            return;
        };
        if alpha_feedback::consent().as_ref() != Some(consent) {
            alpha_feedback::note_skip("入力欄を開いた後に同意が変わったため記録しませんでした");
            return;
        }
        match self.session.conversion_feedback(commit) {
            Some((reading, text, original)) => {
                alpha_feedback::enqueue(consent.clone(), reading, text, original)
            }
            None => alpha_feedback::note_skip(
                "変換を伴わない確定(ひらがなのまま・予測候補・クラウド候補など)のため記録しませんでした",
            ),
        }
    }

    pub fn key_of(code: i32) -> Option<Key> {
        Some(match code {
            KEY_BACKSPACE => Key::Backspace,
            KEY_ENTER => Key::Enter,
            KEY_SPACE => Key::Space,
            KEY_LEFT => Key::Left,
            KEY_RIGHT => Key::Right,
            KEY_ESCAPE => Key::Escape,
            KEY_KANA_VARIANT => Key::KanaVariant,
            KEY_KANA_SMALL => Key::KanaForm(KanaForm::Small),
            KEY_KANA_VOICED => Key::KanaForm(KanaForm::Voiced),
            KEY_KANA_SEMI_VOICED => Key::KanaForm(KanaForm::SemiVoiced),
            KEY_HALF_SPACE => Key::HalfSpace,
            KEY_UP => Key::Up,
            KEY_DOWN => Key::Down,
            KEY_DELETE => Key::Delete,
            KEY_TAB => Key::Tab,
            KEY_HOME => Key::Home,
            KEY_END => Key::End,
            KEY_PAGE_UP => Key::PageUp,
            KEY_PAGE_DOWN => Key::PageDown,
            KEY_SHRINK_SEGMENT => Key::ShrinkSegment,
            KEY_EXTEND_SEGMENT => Key::ExtendSegment,
            KEY_TO_HIRAGANA => Key::ToHiragana,
            KEY_TO_KATAKANA => Key::ToKatakana,
            KEY_TO_HALF_KATAKANA => Key::ToHalfKatakana,
            KEY_TO_FULL_ASCII => Key::ToFullAscii,
            KEY_TO_HALF_ASCII => Key::ToHalfAscii,
            c if c >= 0 && c & SHIFTED != 0 => {
                Key::ShiftedLetter(char::from_u32((c & !SHIFTED) as u32)?)
            }
            c if c >= 0 => Key::Char(char::from_u32(c as u32)?),
            _ => return None,
        })
    }

    /// Handles a key; `None` when the app should get it.
    pub fn key(&mut self, code: i32) -> Option<String> {
        let conv = converter()?;
        let conv = &*conv;
        if code == KEY_EXPAND {
            return self
                .session
                .expand_predictions(conv)
                .then(|| self.snapshot());
        }
        let key = Self::key_of(code)?;
        if !self.session.is_active() && !key.starts_composition() {
            return None;
        }
        // With the list open, digits pick candidates on the desktop; on the
        // number row they type digits.
        let listed = self.session.candidate_list_kind() == Some(ListKind::Conversion);
        if listed && matches!(key, Key::Char(c) if c.is_ascii_digit()) {
            // The commit text stays queued for the snapshot.
            self.session.commit_all(Some(conv));
            self.session.handle(conv, key);
            return Some(self.snapshot());
        }
        if !self.session.handle(conv, key) {
            return None;
        }
        if key != Key::Space {
            self.cloud.clear();
        }
        // A touch keyboard shows the candidates as soon as it converts.
        self.session.open_candidates(conv);
        Some(self.snapshot())
    }

    pub fn symbol(&mut self, ch: char) -> Option<String> {
        let conv = converter()?;
        self.session.handle_symbol(conv.as_ref(), ch).then(|| {
            self.cloud.clear();
            self.snapshot()
        })
    }

    pub fn select(&mut self, index: usize) -> String {
        if let Some(text) = self.typed.get(index).cloned() {
            self.session.commit_as(&text);
            return self.snapshot();
        }
        let index = index - self.typed.len();
        if let Some(text) = self.cloud.get(index).cloned() {
            if !self.private_field {
                self.session.commit_as(&text);
            }
            return self.snapshot();
        }
        let Some(&index) = self.listed.get(index - self.cloud.len()) else {
            return self.snapshot();
        };
        if let Some(conv) = converter() {
            self.session.select_candidate(conv.as_ref(), index);
            self.session.open_candidates(conv.as_ref());
        }
        self.snapshot()
    }

    /// What `typed` holds for the current state: nothing while converting
    /// or idle, else the preedit and (if it differs) the reading.
    fn typed_items(&self) -> Vec<String> {
        if self.session.is_converting() || !self.session.is_active() {
            return Vec::new();
        }
        let shown = self.session.preedit().text;
        if shown.is_empty() {
            return Vec::new();
        }
        let mut items = vec![shown];
        if let Some((reading, _)) = self.session.live_request()
            && !items.contains(&reading)
            && !reading.is_empty()
        {
            items.push(reading);
        }
        items
    }

    pub fn commit_all(&mut self) -> String {
        let conv = converter();
        self.session.commit_all(
            conv.as_deref()
                .map(|c| c as &dyn sweet_engine::ConverterApi),
        );
        self.snapshot()
    }

    /// Restores an idle composition after the editor verified the commit.
    pub fn undo_commit(&mut self, text: &str) -> Option<String> {
        self.take_back(text, Key::UndoCommit)
    }

    /// Whether Backspace should take back the last commit and delete its
    /// last key (とーkん typed as to-kn): see `Session::backspace_reopens`.
    pub fn backspace_reopens(&self) -> bool {
        !self.private_field && self.session.backspace_reopens()
    }

    /// Backspace on such a commit, after the editor verified it.
    pub fn reopen_commit(&mut self, text: &str) -> Option<String> {
        if !self.backspace_reopens() {
            return None;
        }
        self.take_back(text, Key::ReopenCommit)
    }

    fn take_back(&mut self, text: &str, key: Key) -> Option<String> {
        if self.private_field || self.session.undoable_commit() != Some(text) {
            return None;
        }
        let conv = converter()?;
        if !self.session.handle(conv.as_ref(), key) {
            return None;
        }
        self.session.take_undo();
        Some(self.snapshot())
    }

    pub fn reset(&mut self) {
        self.session.reset();
        self.session.take_commit();
        self.session.set_left_context("");
        self.typed.clear();
        self.cloud.clear();
        self.listed.clear();
    }

    /// Reads the settings file again (the settings screen wrote it).
    pub fn reload_options(&mut self) {
        self.session.options = refresh_converter_with_options().unwrap_or_else(paths::load_options);
        self.set_private(self.private_field);
    }

    /// The live conversion to refine in the background, when the model is
    /// loaded: (reading, left context).
    pub fn live_request(&self) -> Option<(String, String)> {
        converter().filter(|c| c.has_reranker())?;
        self.session.live_request()
    }

    pub fn cloud_reading(&self) -> Option<String> {
        if self.private_field || self.session.options.private_mode {
            return None;
        }
        self.session.simeji_reading()
    }

    pub fn apply_cloud(&mut self, reading: &str, items: &str) -> Option<String> {
        if self.cloud_reading().as_deref() != Some(reading) {
            return None;
        }
        self.cloud.clear();
        for item in items.split(ITEM).take(24) {
            // The same check as desktop cloud candidates, for every source.
            if sweet_engine::simeji::acceptable(item) && !self.cloud.iter().any(|word| word == item)
            {
                self.cloud.push(item.to_owned());
            }
        }
        Some(self.snapshot())
    }

    pub fn live_commit_request(&self) -> Option<(String, String)> {
        converter().filter(|c| c.has_reranker())?;
        self.session.live_commit_request()
    }

    /// Commits the result only for the same reading and editor context.
    pub fn commit_refined_live(
        &mut self,
        reading: &str,
        left: &str,
        surface: &str,
    ) -> Option<String> {
        let (current, context) = self.session.live_commit_request()?;
        if current != reading || context != left || surface.is_empty() {
            return None;
        }
        self.session.commit_as(surface);
        Some(self.snapshot())
    }

    /// Shows the refined live conversion if the reading is still the one
    /// typed; `None` when nothing changed.
    pub fn apply_live(&mut self, reading: &str, surface: &str) -> Option<String> {
        self.session
            .apply_live(reading, surface)
            .then(|| self.snapshot())
    }

    /// Whether a conversion is shown (Space picks the next candidate).
    pub fn converting(&self) -> bool {
        self.session.candidate_list_kind() == Some(ListKind::Conversion)
    }

    pub fn set_left_context(&mut self, text: &str) {
        self.session.set_left_context(text);
    }

    /// The state for the Java side, fields joined by U+001F: commit text,
    /// preedit, caret, spans, candidate kind, selected candidate, then the
    /// candidates joined by U+001E and a flag for an undoable commit.
    /// While typing, the candidates start with
    /// the text as shown and its reading. Offsets are UTF-16 units; spans are
    /// `start,end,attr` joined by `;` (attr 0 input, 1 converted, 2
    /// focused); kind is 0 for conversion and 1 for predictions; the
    /// selected candidate is -1 for predictions.
    pub fn snapshot(&mut self) -> String {
        let commit = self.session.take_commit();
        if !commit.is_empty() {
            self.report_feedback(&commit);
        }
        let undoable =
            !self.private_field && self.session.undoable_commit() == Some(commit.as_str());
        if !self.cloud.is_empty() && (!commit.is_empty() || self.cloud_reading().is_none()) {
            self.cloud.clear();
        }
        self.typed = self.typed_items();
        let p = self.session.preedit();
        let u16_at = |byte: usize| p.text[..byte.min(p.text.len())].encode_utf16().count();
        let (kind, selected, session_items) = match self.session.candidates() {
            Some(list) => match list.kind {
                ListKind::Conversion => (0u8, Some(list.selected), list.items),
                ListKind::Suggestion => (1u8, None, list.items),
            },
            None => (1u8, None, Vec::new()),
        };
        self.listed.clear();
        self.listed.extend((0..session_items.len()).filter(|&i| {
            !self.typed.contains(&session_items[i]) && !self.cloud.contains(&session_items[i])
        }));
        self.cloud.retain(|item| !self.typed.contains(item));
        let items: Vec<&String> = self
            .typed
            .iter()
            .chain(&self.cloud)
            .chain(self.listed.iter().map(|&i| &session_items[i]))
            .collect();
        let selected = selected
            .and_then(|index| session_items.get(index))
            .and_then(|item| items.iter().position(|shown| *shown == item))
            .map_or(-1, |index| index as i64);
        let push_clean = |out: &mut String, s: &str| {
            if !s.contains([FIELD, ITEM]) {
                out.push_str(s);
            } else {
                for ch in s.chars() {
                    if ch != FIELD && ch != ITEM {
                        out.push(ch);
                    }
                }
            }
        };
        use std::fmt::Write as _;
        let mut out = String::with_capacity(commit.len() + p.text.len() + items.len() * 12 + 32);
        push_clean(&mut out, &commit);
        out.push(FIELD);
        push_clean(&mut out, &p.text);
        out.push(FIELD);
        let _ = write!(out, "{}", u16_at(p.caret));
        out.push(FIELD);
        for (idx, &(a, b, attr)) in p.spans.iter().enumerate() {
            if idx > 0 {
                out.push(';');
            }
            let attr = match attr {
                SpanAttr::Input => 0u8,
                SpanAttr::Converted => 1u8,
                SpanAttr::Focused => 2u8,
            };
            let _ = write!(out, "{},{},{attr}", u16_at(a), u16_at(b));
        }
        let _ = write!(out, "{FIELD}{kind}{FIELD}{selected}{FIELD}");
        for (idx, item) in items.iter().enumerate() {
            if idx > 0 {
                out.push(ITEM);
            }
            push_clean(&mut out, item);
        }
        let _ = write!(out, "{FIELD}{}", u8::from(undoable));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_candidates_follow_the_current_public_reading() {
        let dict = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/system.dict"
        ));
        if !dict.exists() {
            return;
        }
        let dir = std::env::temp_dir().join("sweet-android-test");
        assert!(init(dict, dir.to_str().unwrap()));
        let mut context = Context::new();
        context.session.options.live_conversion = false;
        context.session.options.suggestions = false;
        for ch in "kao".chars() {
            context.key(ch as i32).unwrap();
        }
        assert_eq!(context.cloud_reading().as_deref(), Some("かお"));
        assert!(context.apply_cloud("かおう", "(^^)").is_none());
        // Duplicates and words with hidden characters (U+202E, U+FEFF) are dropped.
        let snapshot = context
            .apply_cloud("かお", "(^^)\u{1e}(^^)\u{1e}\u{202e}(^^)\u{1e}\u{feff}")
            .unwrap();
        assert_eq!(snapshot.split(FIELD).nth(6), Some("かお\u{1e}(^^)"));

        let snapshot = context.key(KEY_EXPAND).unwrap();
        let fields: Vec<_> = snapshot.split(FIELD).collect();
        let items: Vec<_> = fields[6].split(ITEM).collect();
        assert_eq!(fields[4], "0");
        assert_eq!(items[0], "(^^)");
        let selected: usize = fields[5].parse().unwrap();
        assert_eq!(items[selected], fields[1]);

        // A request can finish after the normal candidate list opens.
        let snapshot = context.apply_cloud("かお", "(・ω・)").unwrap();
        assert_eq!(
            snapshot.split(FIELD).nth(6).unwrap().split(ITEM).next(),
            Some("(・ω・)")
        );
        let snapshot = context.key(KEY_SPACE).unwrap();
        assert!(snapshot.split(FIELD).nth(6).unwrap().contains("(・ω・)"));
        let snapshot = context.select(0);
        assert_eq!(snapshot.split(FIELD).next(), Some("(・ω・)"));
        for ch in "かお".chars() {
            context.key(ch as i32).unwrap();
        }
        context.apply_cloud("かお", "(^^)").unwrap();
        let snapshot = context.key('う' as i32).unwrap();
        assert!(!snapshot.contains("(^^)"));
        context.session.options.private_fields = false;
        context.set_private(true);
        assert!(context.cloud_reading().is_none());
        assert!(context.apply_cloud("かおう", "(^^)").is_none());
    }

    #[test]
    fn key_codes_map_to_keys() {
        assert_eq!(Context::key_of('a' as i32), Some(Key::Char('a')));
        assert_eq!(
            Context::key_of('G' as i32 | SHIFTED),
            Some(Key::ShiftedLetter('G'))
        );
        assert_eq!(Context::key_of(KEY_SPACE), Some(Key::Space));
        assert_eq!(Context::key_of(KEY_HALF_SPACE), Some(Key::HalfSpace));
        assert_eq!(Context::key_of(KEY_KANA_VARIANT), Some(Key::KanaVariant));
        assert_eq!(Context::key_of(KEY_UP), Some(Key::Up));
        assert_eq!(Context::key_of(KEY_DOWN), Some(Key::Down));
        assert_eq!(Context::key_of(KEY_DELETE), Some(Key::Delete));
        assert_eq!(Context::key_of(KEY_TAB), Some(Key::Tab));
        assert_eq!(Context::key_of(KEY_HOME), Some(Key::Home));
        assert_eq!(Context::key_of(KEY_END), Some(Key::End));
        assert_eq!(Context::key_of(KEY_PAGE_UP), Some(Key::PageUp));
        assert_eq!(Context::key_of(KEY_PAGE_DOWN), Some(Key::PageDown));
        assert_eq!(
            Context::key_of(KEY_SHRINK_SEGMENT),
            Some(Key::ShrinkSegment)
        );
        assert_eq!(
            Context::key_of(KEY_EXTEND_SEGMENT),
            Some(Key::ExtendSegment)
        );
        assert_eq!(Context::key_of(KEY_TO_HIRAGANA), Some(Key::ToHiragana));
        assert_eq!(Context::key_of(KEY_TO_KATAKANA), Some(Key::ToKatakana));
        assert_eq!(
            Context::key_of(KEY_TO_HALF_KATAKANA),
            Some(Key::ToHalfKatakana)
        );
        assert_eq!(Context::key_of(KEY_TO_FULL_ASCII), Some(Key::ToFullAscii));
        assert_eq!(Context::key_of(KEY_TO_HALF_ASCII), Some(Key::ToHalfAscii));
        assert_eq!(Context::key_of(-100), None);
    }

    #[test]
    fn hardware_keyboard_conversion_and_transliteration_keys() {
        let dict = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/system.dict"
        ));
        if !dict.exists() {
            return;
        }
        let dir = std::env::temp_dir().join("sweet-android-test");
        assert!(init(dict, dir.to_str().unwrap()));
        let mut c = Context::new();
        c.session.options.live_conversion = false;
        c.session.options.suggestions = false;

        // While idle, navigation and transliteration keys pass through to the app.
        for key in [
            KEY_UP,
            KEY_DOWN,
            KEY_DELETE,
            KEY_TAB,
            KEY_HOME,
            KEY_END,
            KEY_PAGE_UP,
            KEY_PAGE_DOWN,
            KEY_SHRINK_SEGMENT,
            KEY_EXTEND_SEGMENT,
            KEY_TO_HIRAGANA,
            KEY_TO_KATAKANA,
            KEY_TO_HALF_KATAKANA,
            KEY_TO_FULL_ASCII,
            KEY_TO_HALF_ASCII,
        ] {
            assert_eq!(c.key(key), None, "idle key {key} should pass through");
        }

        // F6..F10 transliterate the current reading.
        for ch in "kanji".chars() {
            c.key(ch as i32).unwrap();
        }
        let kata = c.key(KEY_TO_KATAKANA).unwrap();
        assert_eq!(kata.split(FIELD).nth(1), Some("カンジ"));
        let half_kata = c.key(KEY_TO_HALF_KATAKANA).unwrap();
        assert_eq!(half_kata.split(FIELD).nth(1), Some("ｶﾝｼﾞ"));
        let full_ascii = c.key(KEY_TO_FULL_ASCII).unwrap();
        assert_eq!(full_ascii.split(FIELD).nth(1), Some("ｋａｎｊｉ"));
        let half_ascii = c.key(KEY_TO_HALF_ASCII).unwrap();
        assert_eq!(half_ascii.split(FIELD).nth(1), Some("kanji"));
        let hira = c.key(KEY_TO_HIRAGANA).unwrap();
        assert_eq!(hira.split(FIELD).nth(1), Some("かんじ"));
        let done = c.key(KEY_ENTER).unwrap();
        assert_eq!(done.split(FIELD).next(), Some("かんじ"));

        // Down / Up navigate conversion candidates.
        for ch in "kanji".chars() {
            c.key(ch as i32).unwrap();
        }
        let first = c.key(KEY_SPACE).unwrap();
        let first_sel: usize = first.split(FIELD).nth(5).unwrap().parse().unwrap();
        let second = c.key(KEY_DOWN).unwrap();
        let second_sel: usize = second.split(FIELD).nth(5).unwrap().parse().unwrap();
        assert_ne!(first_sel, second_sel);
        let back = c.key(KEY_UP).unwrap();
        let back_sel: usize = back.split(FIELD).nth(5).unwrap().parse().unwrap();
        assert_eq!(back_sel, first_sel);
        c.key(KEY_ESCAPE).unwrap();
    }

    #[test]
    fn flick_kana_stays_in_the_reading_and_can_be_edited() {
        let dict = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/system.dict"
        ));
        if !dict.exists() {
            return;
        }
        let dir = std::env::temp_dir().join("sweet-android-test");
        assert!(init(dict, dir.to_str().unwrap()));
        let mut c = Context::new();
        c.session.options.live_conversion = false;
        c.session.options.suggestions = false;
        c.session.options.halfwidth_space = false;
        let idle_space = c.key(KEY_SPACE).unwrap();
        assert_eq!(idle_space.split(FIELD).next(), Some("\u{3000}"));
        let shifted_space = c.key(KEY_HALF_SPACE).unwrap();
        assert_eq!(shifted_space.split(FIELD).next(), Some(" "));
        c.session.options.halfwidth_space = true;
        let idle_space = c.key(KEY_SPACE).unwrap();
        assert_eq!(idle_space.split(FIELD).next(), Some(" "));
        assert_eq!(c.key(KEY_KANA_VARIANT), None);
        assert_eq!(c.key(KEY_KANA_SMALL), None);
        for kana in "かつはう".chars() {
            c.key(kana as i32).unwrap();
        }
        let state = c.key(KEY_BACKSPACE).unwrap();
        assert_eq!(state.split(FIELD).nth(1), Some("かつは"));
        for expected in ["かつば", "かつぱ", "かつは"] {
            let state = c.key(KEY_KANA_VARIANT).unwrap();
            assert_eq!(state.split(FIELD).nth(1), Some(expected));
        }
        for (key, expected) in [
            (KEY_KANA_SEMI_VOICED, "かつぱ"),
            (KEY_KANA_VOICED, "かつば"),
            (KEY_KANA_VARIANT, "かつぱ"),
            (KEY_KANA_VARIANT, "かつは"),
        ] {
            let state = c.key(key).unwrap();
            assert_eq!(state.split(FIELD).nth(1), Some(expected));
        }
        assert_eq!(c.key(KEY_KANA_SMALL), None);
        c.key(KEY_LEFT).unwrap();
        assert_eq!(c.key(KEY_KANA_SEMI_VOICED), None);
        let voiced = c.key(KEY_KANA_VOICED).unwrap();
        assert_eq!(voiced.split(FIELD).nth(1), Some("かづは"));
        let state = c.key(KEY_KANA_SMALL).unwrap();
        assert_eq!(
            state.split(FIELD).take(3).collect::<Vec<_>>(),
            ["", "かっは", "2"]
        );
        c.key(KEY_RIGHT).unwrap();
        c.key(KEY_BACKSPACE).unwrap();
        c.key('こ' as i32).unwrap();
        let state = c.key('う' as i32).unwrap();
        assert_eq!(state.split(FIELD).nth(1), Some("かっこう"));
        let state = c.key(KEY_SPACE).unwrap();
        let fields: Vec<_> = state.split(FIELD).collect();
        assert_eq!(fields[4], "0");
        assert!(!fields[6].is_empty());
        assert_eq!(c.key(KEY_KANA_VARIANT), None);
        assert_eq!(c.key(KEY_KANA_VOICED), None);
        let state = c.key(KEY_ENTER).unwrap();
        assert_eq!(state.split(FIELD).next(), Some(fields[1]));

        c.key('ゔ' as i32).unwrap();
        let small = c.key(KEY_KANA_SMALL).unwrap();
        assert_eq!(small.split(FIELD).nth(1), Some("ぅ"));
        c.key('ぢ' as i32).unwrap();
        assert_eq!(c.key(KEY_KANA_SMALL), None);
        assert_eq!(c.snapshot().split(FIELD).nth(1), Some("ぅぢ"));
        c.key(KEY_ESCAPE).unwrap();

        c.session.options.suggestions = true;
        c.set_left_context("シオン");
        for kana in "なかぐろ".chars() {
            c.key(kana as i32).unwrap();
        }
        let state = c.snapshot();
        let items = state.split(FIELD).nth(6).unwrap();
        let halfwidth_dot = items.split(ITEM).position(|item| item == "･").unwrap();
        assert_eq!(c.select(halfwidth_dot).split(FIELD).next(), Some("･"));
    }

    #[test]
    fn types_and_commits_with_the_dictionary() {
        let dict = PathBuf::from(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../data/system.dict"
        ));
        if !dict.exists() {
            return;
        }
        let dir = std::env::temp_dir().join("sweet-android-test");
        assert!(init(dict, dir.to_str().unwrap()));
        let mut c = Context::new();
        c.session.options.live_conversion = false;
        c.session.options.suggestions = false;
        c.session.options.undo_commit = true;
        let mut last = String::new();
        for ch in "kana".chars() {
            last = c.key(ch as i32).unwrap();
        }
        let fields: Vec<&str> = last.split(FIELD).collect();
        assert_eq!(fields[..3], ["", "かな", "2"]);
        let done = c.key(KEY_ENTER).unwrap();
        assert!(done.starts_with("かな\u{1f}\u{1f}0"));
        assert_eq!(done.split(FIELD).nth(7), Some("1"));
        assert!(c.undo_commit("別の文字").is_none());
        let restored = c.undo_commit("かな").unwrap();
        assert_eq!(
            restored.split(FIELD).take(3).collect::<Vec<_>>(),
            ["", "かな", "2"]
        );
        assert!(c.undo_commit("かな").is_none());
        c.reset();
        // Backspace right after committing とーkん (トークン typed as to-kn)
        // edits the reading again without its last key.
        for ch in "to-kn".chars() {
            c.key(ch as i32);
        }
        c.key(KEY_ENTER);
        assert!(c.backspace_reopens());
        let reopened = c.reopen_commit("とーkん").unwrap();
        assert_eq!(reopened.split(FIELD).nth(1), Some("とーk"));
        let completed = c.key('u' as i32).unwrap();
        assert_eq!(completed.split(FIELD).nth(1), Some("とーく"));
        c.reset();
        // Space converts and shows the candidates at once; a digit then
        // commits and types the digit.
        for ch in "kisya".chars() {
            c.key(ch as i32);
        }
        let shown = c.key(KEY_SPACE).unwrap();
        let fields: Vec<&str> = shown.split(FIELD).collect();
        assert_eq!(fields[4], "0");
        assert!(fields[6].split(ITEM).count() > 1, "{shown}");
        let typed = c.key('1' as i32).unwrap();
        let fields: Vec<&str> = typed.split(FIELD).collect();
        assert!(!fields[0].is_empty() && fields[1] == "1", "{typed}");
        c.reset();
        // Nothing to compose: the app gets Enter.
        assert_eq!(c.key(KEY_ENTER), None);
        // While typing, the text as shown and its reading come first and
        // commit as they are.
        c.session.options.live_conversion = true;
        for ch in "kawaii".chars() {
            c.key(ch as i32);
        }
        let typing = c.snapshot();
        let fields: Vec<&str> = typing.split(FIELD).collect();
        let items: Vec<&str> = fields[6].split(ITEM).collect();
        assert_eq!(items[0], fields[1], "{typing}");
        assert_eq!(items[1], "かわいい", "{typing}");
        let done = c.select(1);
        assert!(done.starts_with("かわいい\u{1f}\u{1f}0"), "{done}");
        assert_eq!(done.split(FIELD).nth(7), Some("1"));
        assert!(c.undo_commit("かわいい").is_some());
        c.reset();

        for ch in "kikai".chars() {
            c.key(ch as i32);
        }
        c.key(KEY_SPACE).unwrap();
        let done = c.select(0);
        let fields: Vec<_> = done.split(FIELD).collect();
        assert_eq!(fields[7], "1", "{done}");
        c.set_private(true);
        assert!(c.undo_commit(fields[0]).is_none());
        c.set_private(false);
        let restored = c.undo_commit(fields[0]).unwrap();
        assert_eq!(restored.split(FIELD).nth(1), Some("きかい"));
        c.reset();

        for ch in "kana".chars() {
            c.key(ch as i32);
        }
        c.key(KEY_ENTER).unwrap();
        c.reset();
        assert!(c.undo_commit("かな").is_none());
    }

    #[test]
    fn confirms_neural_result_for_the_current_reading() {
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
        let Ok(dict) = Dictionary::open(data.join("system.dict")) else {
            return;
        };
        let mut conv = Converter::new(dict);
        let model = sweet_zenz::Zenz::load(data.join("zenz-v3.1-xsmall.swz")).ok();
        let has_model = model.is_some();
        if let Some(model) = model {
            conv = conv.with_reranker(Box::new(sweet_zenz::ZenzReranker::new(model)));
        }
        let mut ctx = Context::new();
        ctx.session.options = sweet_engine::Options::default();
        ctx.session.set_left_context("資料を探しています。");
        for ch in "kinounokaiginoshiryou".chars() {
            ctx.session.handle(&conv, Key::Char(ch));
        }
        let (reading, left) = ctx.session.live_commit_request().unwrap();
        assert_eq!(reading, "きのうのかいぎのしりょう");
        let surface = if has_model {
            conv.refine_live(&reading, &left).unwrap()
        } else {
            "昨日の会議の資料".into()
        };
        assert_ne!(ctx.session.preedit().text, surface);
        assert!(
            ctx.commit_refined_live(&reading, "別の文脈", &surface)
                .is_none()
        );
        let snapshot = ctx.commit_refined_live(&reading, &left, &surface).unwrap();
        assert_eq!(snapshot.split(FIELD).next(), Some("昨日の会議の資料"));
        assert_eq!(snapshot.split(FIELD).nth(7), Some("1"));
        assert!(ctx.commit_refined_live(&reading, &left, &surface).is_none());

        for ch in "kouen".chars() {
            ctx.session.handle(&conv, Key::Char(ch));
        }
        assert_eq!(ctx.session.live_request().unwrap().0, "こうえ");
        assert_eq!(ctx.session.live_commit_request().unwrap().0, "こうえん");
        ctx.session.handle(&conv, Key::Space);
        assert!(ctx.session.live_commit_request().is_none());

        ctx.reset();
        for ch in "kouen".chars() {
            ctx.session.handle(&conv, Key::Char(ch));
        }
        let (preview, _) = ctx.session.live_request().unwrap();
        let (reading, left) = ctx.session.live_commit_request().unwrap();
        assert!(ctx.commit_refined_live(&preview, &left, "公演").is_none());
        let snapshot = ctx.commit_refined_live(&reading, &left, "公演").unwrap();
        assert_eq!(snapshot.split(FIELD).next(), Some("公演"));
    }
}
