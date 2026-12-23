//! User dictionary: words the user registered by hand. Unlike the learning
//! history these are kept until the user deletes them, and they carry a part
//! of speech so they connect to the surrounding words.
//!
//! Persisted as TSV, one word per line: `reading \t word \t pos \t comment`.
//! This is also the export format of the Mozc and Google Japanese Input user
//! dictionary tools, so their files can be imported as is. Lines starting
//! with `#` or `!` (Microsoft IME headers) are ignored.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

/// Parts of speech offered for user words: (label, id.def feature). The
/// labels follow Mozc's user dictionary so imported files keep their POS.
pub const POS: &[(&str, &str)] = &[
    ("名詞", "名詞,一般,*,*,*,*,*"),
    ("固有名詞", "名詞,固有名詞,一般,*,*,*,*"),
    ("人名", "名詞,固有名詞,人名,一般,*,*,*"),
    ("姓", "名詞,固有名詞,人名,姓,*,*,*"),
    ("名", "名詞,固有名詞,人名,名,*,*,*"),
    ("地名", "名詞,固有名詞,地域,一般,*,*,*"),
    ("組織", "名詞,固有名詞,組織,*,*,*,*"),
    ("名詞サ変", "名詞,サ変接続,*,*,*,*,*"),
    ("形容動詞", "名詞,形容動詞語幹,*,*,*,*,*"),
    ("感動詞", "感動詞,*,*,*,*,*,*"),
    ("記号", "記号,一般,*,*,*,*,*"),
    ("顔文字", "記号,一般,*,*,*,*,*"),
    ("短縮よみ", "名詞,一般,*,*,*,*,*"),
    ("サジェストのみ", ""),
];

/// The default part of speech.
pub const DEFAULT_POS: &str = "名詞";

/// Part-of-speech labels used by other IMEs, mapped to ours.
fn canonical_pos(label: &str) -> &'static str {
    let label = label.trim();
    if let Some(&(l, _)) = POS.iter().find(|(l, _)| *l == label) {
        return l;
    }
    match label {
        "人名姓" | "姓のみ" => "姓",
        "人名名" | "名のみ" => "名",
        "地名その他" | "地域" => "地名",
        "組織名" | "会社名" => "組織",
        "さ変名詞" | "サ変名詞" | "名詞サ変接続" => "名詞サ変",
        "形動名詞" | "形容動詞語幹" => "形容動詞",
        "感動詞" | "間投詞" => "感動詞",
        "抑制単語" | "サジェストのみ" => "サジェストのみ",
        _ => DEFAULT_POS,
    }
}

/// Whether words with this POS label are abbreviations (あり for
/// ありがとうございます。): offered only when their whole reading is
/// converted explicitly, never inside a longer conversion or live
/// conversion.
pub fn is_abbreviation(label: &str) -> bool {
    canonical_pos(label) == "短縮よみ"
}

/// The id.def feature for a POS label, or `None` for words that are only
/// suggested (never placed in the conversion lattice).
pub fn pos_feature(label: &str) -> Option<&'static str> {
    let label = canonical_pos(label);
    POS.iter()
        .find(|(l, _)| *l == label)
        .map(|(_, f)| *f)
        .filter(|f| !f.is_empty())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UserWord {
    pub reading: String,
    pub surface: String,
    pub pos: String,
    pub comment: String,
}

/// Why a word could not be added.
#[derive(Debug, PartialEq, Eq)]
pub enum AddError {
    EmptyReading,
    EmptySurface,
    /// The reading has characters other than kana, digits or symbols typed
    /// from the keyboard.
    BadReading,
    /// Tabs and newlines cannot be stored.
    BadCharacter,
    Duplicate,
    WordChanged,
    LoadFailed,
    SaveFailed,
}

impl std::fmt::Display for AddError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            AddError::EmptyReading => "読みを入力してください",
            AddError::EmptySurface => "単語を入力してください",
            AddError::BadReading => "読みはひらがなで入力してください",
            AddError::BadCharacter => "タブや改行は使えません",
            AddError::Duplicate => "同じ読みと単語がすでに登録されています",
            AddError::WordChanged => {
                "編集中の単語が変更または削除されました。一覧から選び直してください"
            }
            AddError::LoadFailed => "ユーザー辞書を読み込めませんでした",
            AddError::SaveFailed => "ユーザー辞書を保存できませんでした",
        })
    }
}

/// Normalizes a reading as typed: katakana becomes hiragana, and full-width
/// ASCII becomes half-width (the converter sees half-width ASCII).
pub fn normalize_reading(reading: &str) -> String {
    reading
        .trim()
        .chars()
        .map(|c| match c {
            'ァ'..='ヶ' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
            '！'..='～' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            '\u{3000}' => ' ',
            _ => c,
        })
        .collect()
}

fn valid_reading(reading: &str) -> bool {
    reading.chars().all(|c| {
        matches!(
            c,
            'ぁ'..='ゖ' | 'ー' | 'ゝ' | 'ゞ' | '、' | '。' | '「' | '」' | '・' | '〜'
        ) || c.is_ascii_graphic()
    })
}

#[derive(Default)]
pub struct UserDictionary {
    words: Vec<UserWord>,
    /// Head of each reading's chain of word indices, in file order.
    index: HashMap<Box<str>, usize>,
    next: Vec<usize>,
    max_reading_len: usize,
    /// `(max_byte_len, char_len_mask)` for readings starting with each char.
    by_first: HashMap<char, (usize, u64)>,
    path: Option<PathBuf>,
    mtime: Option<SystemTime>,
    /// When the file was last checked for changes.
    checked: Option<Instant>,
}

impl UserDictionary {
    /// An empty dictionary kept in memory (tests, or no storage).
    pub fn new() -> Self {
        Self::default()
    }

    /// The dictionary stored at `path` (created on first save).
    pub fn with_file(path: impl Into<PathBuf>) -> Self {
        let mut d = Self {
            path: Some(path.into()),
            ..Self::default()
        };
        d.reload_if_changed();
        d
    }

    /// Loads a dictionary for editing. A missing file is an empty dictionary.
    pub fn try_with_file(path: impl Into<PathBuf>) -> io::Result<Self> {
        let mut d = Self {
            path: Some(path.into()),
            ..Self::default()
        };
        d.try_reload_if_changed()?;
        Ok(d)
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    #[inline]
    pub(crate) fn is_configured(&self) -> bool {
        self.path.is_some() || !self.words.is_empty()
    }

    /// All words in file order.
    pub fn words(&self) -> &[UserWord] {
        &self.words
    }

    fn file_mtime(path: &Path) -> Option<SystemTime> {
        std::fs::metadata(path).and_then(|m| m.modified()).ok()
    }

    /// Re-reads the file if it changed (another process, or a hand edit).
    pub fn reload_if_changed(&mut self) {
        let _ = self.try_reload_if_changed();
    }

    /// Like [`Self::reload_if_changed`], unless the file was checked within
    /// [`crate::user_file::RECHECK_AFTER`]. For reading only: edits check
    /// first so that they never save over newer changes.
    pub fn reload_if_stale(&mut self) {
        if self
            .checked
            .is_none_or(|t| t.elapsed() >= crate::user_file::RECHECK_AFTER)
        {
            self.reload_if_changed();
        }
    }

    fn try_reload_if_changed(&mut self) -> io::Result<()> {
        self.checked = Some(Instant::now());
        let Some(path) = self.path.clone() else {
            return Ok(());
        };
        let mtime = match std::fs::metadata(&path) {
            Ok(metadata) => Some(metadata.modified()?),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };
        if mtime == self.mtime {
            return Ok(());
        }
        self.reload()
    }

    /// Reads the file even when its mtime is unchanged. Destructive edits use
    /// this so a writer that preserves the timestamp cannot be overwritten.
    fn reload(&mut self) -> io::Result<()> {
        let Some(path) = self.path.clone() else {
            return Ok(());
        };
        let mtime = match std::fs::metadata(&path) {
            Ok(metadata) => Some(metadata.modified()?),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };
        let text = if mtime.is_some() {
            crate::user_file::read(&path)?
        } else {
            String::new()
        };
        self.words = Vec::new();
        self.index = HashMap::new();
        self.next = Vec::new();
        self.parse_into(&text);
        drop(text);
        self.words.shrink_to_fit();
        self.rebuild_index();
        self.mtime = mtime;
        Ok(())
    }

    /// The valid words in `text` (TSV as written by [`Self::export`], Mozc,
    /// Google Japanese Input or Microsoft IME), without duplicates.
    pub fn parse(text: &str) -> Vec<UserWord> {
        let mut d = Self::new();
        d.parse_into(text);
        d.words
    }

    /// Parses TSV lines, skipping comments, malformed rows and duplicates.
    /// Returns how many words were added.
    fn parse_into(&mut self, text: &str) -> usize {
        use std::borrow::Cow;
        // Borrow unchanged keys and discard repeated rows as we read them.
        let mut seen: std::collections::HashSet<(Cow<'_, str>, &str)> = self
            .words
            .iter()
            .map(|w| (Cow::Borrowed(w.reading.as_str()), w.surface.as_str()))
            .collect();
        let mut added = Vec::new();
        for line in text.lines() {
            let line = line.trim_start_matches('\u{feff}');
            if line.trim().is_empty() || line.starts_with('#') || line.starts_with('!') {
                continue;
            }
            let mut f = line.split('\t');
            let (Some(reading), Some(surface)) = (f.next(), f.next()) else {
                continue;
            };
            let pos = f.next().unwrap_or(DEFAULT_POS);
            let comment = f.next().unwrap_or("");
            let word = UserWord {
                reading: normalize_reading(reading),
                surface: surface.trim().to_string(),
                pos: canonical_pos(pos).to_string(),
                comment: comment.trim().to_string(),
            };
            if Self::check(&word).is_err() {
                continue;
            }
            let key = if word.reading == reading {
                Cow::Borrowed(reading)
            } else {
                Cow::Owned(word.reading.clone())
            };
            if seen.insert((key, surface.trim())) {
                added.push(word);
            }
        }
        drop(seen);
        let count = added.len();
        if self.words.is_empty() {
            self.words = added;
        } else {
            self.words.extend(added);
        }
        count
    }

    fn contains(&self, reading: &str, surface: &str) -> bool {
        self.words
            .iter()
            .any(|w| w.reading == reading && w.surface == surface)
    }

    fn rebuild_index(&mut self) {
        self.index.clear();
        self.by_first.clear();
        self.next.clear();
        self.next.resize(self.words.len(), usize::MAX);
        self.max_reading_len = 0;
        for (i, w) in self.words.iter().enumerate().rev() {
            self.max_reading_len = self.max_reading_len.max(w.reading.len());
            if let Some(first) = w.reading.chars().next() {
                let char_bit = 1u64 << w.reading.chars().count().saturating_sub(1).min(63);
                let entry = self.by_first.entry(first).or_insert((0, 0));
                entry.0 = entry.0.max(w.reading.len());
                entry.1 |= char_bit;
            }
            if let Some(head) = self.index.get_mut(w.reading.as_str()) {
                self.next[i] = std::mem::replace(head, i);
            } else {
                self.index.insert(w.reading.as_str().into(), i);
            }
        }
    }

    fn check(w: &UserWord) -> Result<(), AddError> {
        if w.reading.is_empty() {
            return Err(AddError::EmptyReading);
        }
        if w.surface.is_empty() {
            return Err(AddError::EmptySurface);
        }
        let bad = |s: &str| s.contains(['\t', '\n', '\r']);
        if bad(&w.reading) || bad(&w.surface) || bad(&w.comment) {
            return Err(AddError::BadCharacter);
        }
        if !valid_reading(&w.reading) {
            return Err(AddError::BadReading);
        }
        Ok(())
    }

    /// Adds a word and saves. The reading is normalized first.
    pub fn add(
        &mut self,
        reading: &str,
        surface: &str,
        pos: &str,
        comment: &str,
    ) -> Result<(), AddError> {
        self.try_reload_if_changed()
            .map_err(|_| AddError::LoadFailed)?;
        let word = UserWord {
            reading: normalize_reading(reading),
            surface: surface.trim().to_string(),
            pos: canonical_pos(pos).to_string(),
            comment: comment.trim().to_string(),
        };
        Self::check(&word)?;
        if self.contains(&word.reading, &word.surface) {
            return Err(AddError::Duplicate);
        }
        self.words.push(word);
        self.rebuild_index();
        if self.save().is_err() {
            self.words.pop();
            self.rebuild_index();
            return Err(AddError::SaveFailed);
        }
        Ok(())
    }

    /// Replaces the word at `index` (as in [`UserDictionary::words`]).
    pub fn replace(
        &mut self,
        index: usize,
        reading: &str,
        surface: &str,
        pos: &str,
        comment: &str,
    ) -> Result<(), AddError> {
        let Some(original) = self.words.get(index).cloned() else {
            return Ok(());
        };
        self.replace_word(&original, reading, surface, pos, comment)
    }

    /// Updates a previously selected word after checking for external edits.
    pub fn replace_word(
        &mut self,
        original: &UserWord,
        reading: &str,
        surface: &str,
        pos: &str,
        comment: &str,
    ) -> Result<(), AddError> {
        self.reload().map_err(|_| AddError::LoadFailed)?;
        let index = self
            .words
            .iter()
            .position(|word| word == original)
            .ok_or(AddError::WordChanged)?;
        let word = UserWord {
            reading: normalize_reading(reading),
            surface: surface.trim().to_string(),
            pos: canonical_pos(pos).to_string(),
            comment: comment.trim().to_string(),
        };
        Self::check(&word)?;
        if self
            .words
            .iter()
            .enumerate()
            .any(|(i, w)| i != index && w.reading == word.reading && w.surface == word.surface)
        {
            return Err(AddError::Duplicate);
        }
        let original = std::mem::replace(&mut self.words[index], word);
        self.rebuild_index();
        if self.save().is_err() {
            self.words[index] = original;
            self.rebuild_index();
            return Err(AddError::SaveFailed);
        }
        Ok(())
    }

    /// Removes the word at `index` and saves.
    pub fn remove(&mut self, index: usize) -> io::Result<()> {
        if let Some(original) = self.words.get(index).cloned() {
            self.reload()?;
            let index = self
                .words
                .iter()
                .position(|word| word == &original)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, AddError::WordChanged.to_string())
                })?;
            let word = self.words.remove(index);
            self.rebuild_index();
            if let Err(error) = self.save() {
                self.words.insert(index, word);
                self.rebuild_index();
                return Err(error);
            }
        }
        Ok(())
    }

    /// Adds every valid word in `text` (TSV as written by [`Self::export`],
    /// Mozc, Google Japanese Input or Microsoft IME) and saves. Returns how
    /// many were new.
    pub fn import(&mut self, text: &str) -> io::Result<usize> {
        self.try_reload_if_changed()?;
        let original_len = self.words.len();
        let n = self.parse_into(text);
        if n > 0 {
            if let Err(error) = self.save() {
                self.words.truncate(original_len);
                return Err(error);
            }
            self.rebuild_index();
        }
        Ok(n)
    }

    /// The dictionary as TSV.
    pub fn export(&self) -> String {
        let mut s =
            String::from("# Sweet IME user dictionary: reading\tword\tpart of speech\tcomment\n");
        for w in &self.words {
            // A full-width leading marker is normalized back on load.
            if let Some(rest) = w.reading.strip_prefix('#') {
                s.push('＃');
                s.push_str(rest);
            } else if let Some(rest) = w.reading.strip_prefix('!') {
                s.push('！');
                s.push_str(rest);
            } else {
                s.push_str(&w.reading);
            }
            for field in [&w.surface, &w.pos, &w.comment] {
                s.push('\t');
                s.push_str(field);
            }
            s.push('\n');
        }
        s
    }

    fn save(&mut self) -> io::Result<()> {
        let Some(path) = self.path.clone() else {
            return Ok(());
        };
        crate::user_file::write(&path, &self.export())?;
        self.mtime = Self::file_mtime(&path);
        Ok(())
    }

    /// Words with exactly `reading`.
    pub fn lookup(&self, reading: &str) -> impl Iterator<Item = &UserWord> {
        std::iter::successors(self.index.get(reading).copied(), |&i| {
            let next = self.next[i];
            (next != usize::MAX).then_some(next)
        })
        .map(|i| &self.words[i])
    }

    /// Calls `f(len_bytes, word)` for words whose reading is a prefix of `text`.
    pub fn common_prefix(&self, text: &str, mut f: impl FnMut(usize, &UserWord)) {
        if self.words.is_empty() {
            return;
        }
        let Some(first) = text.chars().next() else {
            return;
        };
        let Some(&(max_len, len_mask)) = self.by_first.get(&first) else {
            return;
        };
        for (char_idx, (i, c)) in text.char_indices().enumerate() {
            let end = i + c.len_utf8();
            if end > max_len {
                break;
            }
            if len_mask & (1u64 << char_idx.min(63)) == 0 {
                continue;
            }
            for w in self.lookup(&text[..end]) {
                f(end, w);
            }
        }
    }

    /// Words whose reading starts with `prefix` (including equal), shortest
    /// reading first.
    pub fn predictive(&self, prefix: &str) -> Vec<&UserWord> {
        if self.words.is_empty() {
            return Vec::new();
        }
        let mut v: Vec<&UserWord> = self
            .words
            .iter()
            .filter(|w| w.reading.starts_with(prefix))
            .collect();
        v.sort_by_key(|w| w.reading.len());
        v
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn lookup_preserves_interleaved_order_after_import_and_removal() {
        let mut dict = UserDictionary::new();
        assert_eq!(
            dict.import("あお\t青\nあか\t赤\nアオ\t蒼\nあお\t 青 ")
                .unwrap(),
            3
        );
        assert_eq!(dict.import("アオ\t蒼\nあお\t碧").unwrap(), 1);
        let surfaces = |dict: &UserDictionary| {
            dict.lookup("あお")
                .map(|w| w.surface.clone())
                .collect::<Vec<_>>()
        };
        assert_eq!(surfaces(&dict), ["青", "蒼", "碧"]);
        dict.remove(0).unwrap();
        assert_eq!(surfaces(&dict), ["蒼", "碧"]);
    }

    use super::*;

    #[test]
    fn add_save_reload_and_import() {
        let dir = std::env::temp_dir().join(format!("sweet-ime-userdict-{}", std::process::id()));
        let path = dir.join("user_dict.tsv");
        let _ = std::fs::remove_dir_all(&dir);
        let mut d = UserDictionary::with_file(&path);
        assert!(d.add("スイート", "Sweet", "固有名詞", "").is_ok());
        assert_eq!(
            d.add("すいーと", "Sweet", "名詞", ""),
            Err(AddError::Duplicate)
        );
        assert_eq!(d.add("abc漢字", "x", "名詞", ""), Err(AddError::BadReading));
        assert_eq!(d.add("", "x", "名詞", ""), Err(AddError::EmptyReading));
        let d2 = UserDictionary::with_file(&path);
        assert_eq!(d2.words()[0].reading, "すいーと");
        assert_eq!(d2.words()[0].pos, "固有名詞");
        let mut d3 = UserDictionary::with_file(&path);
        let n = d3
            .import("!Microsoft IME Dictionary Tool\nかおもじ\t(^^)\t顔文字\t\nたなか\t田中\t人名姓\nすいーと\tSweet\t名詞\t\n")
            .unwrap();
        assert_eq!(n, 2);
        assert_eq!(d3.lookup("たなか").next().unwrap().pos, "姓");
        let mut seen = Vec::new();
        d3.common_prefix("たなかさん", |l, w| seen.push((l, w.surface.clone())));
        assert_eq!(seen, vec![("たなか".len(), "田中".to_string())]);
        d3.replace(0, "スイート", "Sweet IME", "固有名詞", "")
            .unwrap();
        assert_eq!(
            UserDictionary::with_file(&path).words()[0].surface,
            "Sweet IME"
        );
        d3.remove(0).unwrap();
        assert_eq!(UserDictionary::with_file(&path).len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pos_labels_map_to_features() {
        assert_eq!(pos_feature("人名"), Some("名詞,固有名詞,人名,一般,*,*,*"));
        assert_eq!(pos_feature("さ変名詞"), Some("名詞,サ変接続,*,*,*,*,*"));
        assert_eq!(pos_feature("サジェストのみ"), None);
        assert_eq!(pos_feature("???"), Some("名詞,一般,*,*,*,*,*"));
    }

    #[test]
    fn preserves_comment_markers_at_the_start_of_readings() {
        let mut d = UserDictionary::new();
        d.add("#", "番号", DEFAULT_POS, "").unwrap();
        d.add("!test", "感嘆符", DEFAULT_POS, "").unwrap();
        let mut reopened = UserDictionary::new();
        assert_eq!(reopened.import(&d.export()).unwrap(), 2);
        assert_eq!(reopened.words(), d.words());
    }

    #[test]
    fn editing_a_deleted_word_preserves_the_remaining_words() {
        let path = std::env::temp_dir().join(format!(
            "sweet-ime-stale-userdict-{}.tsv",
            std::process::id()
        ));
        std::fs::write(&path, "ほん\t本\nはな\t花\n").unwrap();
        let mut dict = UserDictionary::try_with_file(&path).unwrap();
        let original = dict.words()[0].clone();

        let mut external = UserDictionary::try_with_file(&path).unwrap();
        external.remove(0).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(SystemTime::now() - std::time::Duration::from_secs(60))
            .unwrap();
        assert_eq!(
            dict.replace_word(&original, "ほん", "書籍", DEFAULT_POS, ""),
            Err(AddError::WordChanged)
        );
        let reopened = UserDictionary::try_with_file(&path).unwrap();
        assert_eq!(reopened.len(), 1);
        assert_eq!(reopened.words()[0].surface, "花");
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn destructive_edit_rereads_even_when_the_mtime_is_unchanged() {
        let path = std::env::temp_dir().join(format!(
            "sweet-ime-same-mtime-userdict-{}.tsv",
            std::process::id()
        ));
        std::fs::write(&path, "ほん\t本\nはな\t花\n").unwrap();
        let mut dict = UserDictionary::try_with_file(&path).unwrap();
        let original = dict.words()[0].clone();

        std::fs::write(&path, "ほん\t書籍\nはな\t花\n").unwrap();
        // Pretend the cached copy saw this file's timestamp, so only reading
        // the content can notice the external edit.
        dict.mtime = Some(std::fs::metadata(&path).unwrap().modified().unwrap());
        assert_eq!(
            dict.replace_word(&original, "ほん", "本", DEFAULT_POS, ""),
            Err(AddError::WordChanged)
        );
        assert_eq!(
            UserDictionary::try_with_file(&path).unwrap().words()[0].surface,
            "書籍"
        );
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn refuses_to_overwrite_an_unreadable_dictionary() {
        let path = std::env::temp_dir().join(format!(
            "sweet-ime-invalid-userdict-{}.tsv",
            std::process::id()
        ));
        let bytes = [0xff, 0xfe, 0x00];
        std::fs::write(&path, bytes).unwrap();
        assert_eq!(
            UserDictionary::try_with_file(&path).err().unwrap().kind(),
            io::ErrorKind::InvalidData
        );
        let mut d = UserDictionary::with_file(&path);
        assert_eq!(
            d.add("てすと", "テスト", DEFAULT_POS, ""),
            Err(AddError::LoadFailed)
        );
        assert_eq!(
            d.import("てすと\tテスト\n").unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert!(d.is_empty());
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn common_prefix_handles_short_multi_and_over_64_char_readings() {
        let mut d = UserDictionary::new();
        let long = "あ".repeat(66);
        let input = format!("{long}い");
        d.add("あ", "亜", DEFAULT_POS, "").unwrap();
        d.add("あい", "愛", DEFAULT_POS, "").unwrap();
        d.add(&long, "長", DEFAULT_POS, "").unwrap();
        let mut hits = Vec::new();
        d.common_prefix(&input, |l, w| hits.push((l, w.surface.clone())));
        assert_eq!(
            hits,
            vec![("あ".len(), "亜".into()), (long.len(), "長".into())]
        );
        hits.clear();
        d.common_prefix("あいえ", |l, w| hits.push((l, w.surface.clone())));
        assert_eq!(
            hits,
            vec![("あ".len(), "亜".into()), ("あい".len(), "愛".into())]
        );
        hits.clear();
        d.common_prefix("んんん", |l, w| hits.push((l, w.surface.clone())));
        assert!(hits.is_empty());
    }
}
