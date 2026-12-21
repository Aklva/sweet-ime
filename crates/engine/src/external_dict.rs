//! External dictionaries: extra word lists added as compiled lexicons
//! (`*.dict` files with the magic `SWLEX001`) in the dictionaries folder
//! ([`crate::paths::external_dict_dir`]).
//!
//! A lexicon stores its own POS feature table and is mapped to the system
//! dictionary's POS ids when it is opened, so a lexicon keeps working after
//! the system dictionary is rebuilt. Lexicons are memory-mapped like the
//! system dictionary, opened only when a conversion first needs them, and
//! opened again when the folder or the on/off settings change.
//!
//! Lexicons are compiled from the user dictionary's TSV format
//! (`reading \t word \t part of speech`), which also reads the exports of
//! Mozc, Google Japanese Input and Microsoft IME.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

use crate::dict::{Dictionary, SourceEntry};

/// Cost of an external word. User words cost at most 2000, so they win. A
/// word the system dictionary also has is left to the system dictionary.
pub const EXTERNAL_WORD_COST: i16 = 3500;

/// File name extension of compiled lexicons.
pub const EXTENSION: &str = "dict";

/// The largest external dictionary this app opens (64 MiB).
const MAX_LEXICON_BYTES: u64 = 64 * 1024 * 1024;

/// An opened lexicon whose POS ids are mapped to the system dictionary.
pub struct ExternalDictionary {
    name: String,
    lexicon: Dictionary,
    /// Lexicon POS id -> system POS id; `None` for words only suggested.
    ids: Box<[Option<u16>]>,
}

/// A word found in an external dictionary.
pub(crate) struct ExternalWord<'a> {
    pub id: u16,
    pub cost: i16,
    pub surface: &'a str,
}

impl ExternalDictionary {
    /// Opens the lexicon at `path` for `system`'s POS ids. A lexicon is a
    /// downloaded or shared file: limit its size, reject panics from the
    /// structure checks, and never let a malformed file crash a lookup.
    pub fn open(path: &Path, system: &Dictionary) -> io::Result<Self> {
        let mut file = crate::user_file::open_regular(path)?;
        let size = file.metadata()?.len();
        if size > MAX_LEXICON_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "external dictionary is too large",
            ));
        }
        crate::trust::verify_sidecar_file(path, &mut file)?;
        let name = file_name(path);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Self::open_file_inner(file, name, system)
        }))
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "external dictionary is invalid"))?
    }

    fn open_file_inner(file: std::fs::File, name: String, system: &Dictionary) -> io::Result<Self> {
        let lexicon = Dictionary::from_file(file)?;
        if !lexicon.is_lexicon() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "not an external dictionary",
            ));
        }
        let mut by_feature: HashMap<&str, u16> = HashMap::new();
        for id in 0..system.pos_count() {
            if let Some(feature) = system.feature(id as u16) {
                by_feature.entry(feature).or_insert(id as u16);
            }
        }
        let ids = (0..lexicon.pos_count())
            .map(|id| {
                let feature = lexicon.feature(id as u16)?;
                if feature.is_empty() {
                    return None;
                }
                Some(
                    by_feature
                        .get(feature)
                        .copied()
                        .unwrap_or_else(|| system.unknown_id()),
                )
            })
            .collect();
        Ok(Self { name, lexicon, ids })
    }

    /// The file name, which also identifies the dictionary in the settings.
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn word_count(&self) -> usize {
        self.lexicon.entry_count()
    }

    /// Calls `f(reading_len_bytes, word)` for words placed in the lattice
    /// whose reading is a prefix of `text`.
    pub(crate) fn common_prefix<'s>(
        &'s self,
        text: &str,
        mut f: impl FnMut(usize, ExternalWord<'s>),
    ) {
        self.lexicon.common_prefix(text, |len, e| {
            if let Some(Some(id)) = self.ids.get(usize::from(e.lid)) {
                f(
                    len,
                    ExternalWord {
                        id: *id,
                        cost: e.cost,
                        surface: e.surface,
                    },
                );
            }
        });
    }

    /// Words whose reading starts with `prefix`, including words only
    /// suggested, for up to `limit` readings.
    pub(crate) fn predictive(&self, prefix: &str, limit: usize) -> Vec<String> {
        self.lexicon
            .predictive(prefix, limit)
            .into_iter()
            .map(|(_, e)| e.surface.to_owned())
            .collect()
    }
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Compiles a word list in the user dictionary's TSV format into a lexicon.
/// Returns the file contents and the number of words.
pub fn compile(text: &str) -> io::Result<(Vec<u8>, usize)> {
    let mut features: Vec<String> = Vec::new();
    let mut entries = Vec::new();
    for w in crate::user_dict::UserDictionary::parse(text) {
        // Suggestion-only words get the empty feature: predicted, never
        // placed in the lattice.
        let feature = crate::user_dict::pos_feature(&w.pos).unwrap_or("");
        let id = match features.iter().position(|f| f == feature) {
            Some(i) => i,
            None => {
                features.push(feature.to_owned());
                features.len() - 1
            }
        } as u16;
        entries.push(SourceEntry {
            reading: w.reading,
            lid: id,
            rid: id,
            cost: EXTERNAL_WORD_COST,
            surface: w.surface,
        });
    }
    if entries.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "no words to add",
        ));
    }
    let count = entries.len();
    let mut out = Vec::new();
    crate::dict::build_lexicon(&mut out, entries, &features)?;
    Ok((out, count))
}

/// Whether `bytes` start like a compiled lexicon.
pub fn is_lexicon(bytes: &[u8]) -> bool {
    bytes.starts_with(b"SWLEX001")
}

fn is_toml_settings(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
}

/// The dictionaries turned off in the settings file (`config.toml` or legacy
/// `dictionaries.txt`).
pub fn disabled(settings: &Path) -> HashSet<String> {
    if is_toml_settings(settings) {
        let table = if settings
            .file_name()
            .is_some_and(|n| n == crate::config_toml::CONFIG_FILE_NAME)
            && let Some(dir) = settings.parent()
        {
            crate::config_toml::load_table_in(dir).0
        } else {
            crate::config_toml::read_table_file(settings).unwrap_or_default()
        };
        return table
            .get("dictionaries")
            .and_then(toml::Value::as_table)
            .map(crate::config_toml::disabled_dictionaries_from_table)
            .unwrap_or_default();
    }
    crate::user_file::read(settings)
        .map(|text| {
            text.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty() && !l.starts_with('#'))
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// Turns the dictionary `name` on or off in the settings file.
pub fn set_enabled(settings: &Path, name: &str, on: bool) -> io::Result<()> {
    if is_toml_settings(settings) {
        let update = |t: &mut toml::Table| {
            let mut off = t
                .get("dictionaries")
                .and_then(toml::Value::as_table)
                .map(crate::config_toml::disabled_dictionaries_from_table)
                .unwrap_or_default();
            if on {
                off.remove(name);
            } else {
                off.insert(name.to_owned());
            }
            if off.is_empty() {
                t.remove("dictionaries");
            } else {
                t.insert(
                    "dictionaries".into(),
                    toml::Value::Table(crate::config_toml::disabled_dictionaries_to_table(&off)),
                );
            }
        };
        return if settings
            .file_name()
            .is_some_and(|n| n == crate::config_toml::CONFIG_FILE_NAME)
            && let Some(dir) = settings.parent()
        {
            crate::config_toml::update_in(dir, update)
        } else {
            crate::config_toml::update_file(settings, update)
        };
    }
    let mut off = disabled(settings);
    if on {
        off.remove(name);
    } else {
        off.insert(name.to_owned());
    }
    let mut names: Vec<_> = off.into_iter().collect();
    names.sort();
    let mut text = String::from("# Sweet IME: external dictionaries that are turned off\n");
    for n in names {
        text.push_str(&n);
        text.push('\n');
    }
    crate::user_file::write(settings, &text)
}

/// The lexicon files in `dir`, sorted by name.
pub fn files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .is_some_and(|x| x.eq_ignore_ascii_case(EXTENSION))
        })
        .collect();
    files.sort();
    files
}

/// What decides which lexicons are open: each file's name, size and
/// modification time, and the settings file's modification time.
#[derive(PartialEq)]
struct Stamp {
    files: BTreeMap<String, (u64, Option<SystemTime>)>,
    settings: Option<SystemTime>,
}

impl Stamp {
    fn read(dir: &Path, settings: &Path) -> Self {
        let files = files(dir)
            .iter()
            .filter_map(|p| {
                let m = std::fs::metadata(p).ok()?;
                Some((file_name(p), (m.len(), m.modified().ok())))
            })
            .collect();
        Self {
            files,
            settings: std::fs::metadata(settings).and_then(|m| m.modified()).ok(),
        }
    }
}

/// The external dictionaries a converter uses. Nothing is opened until
/// [`ExternalDictionaries::refresh`] first runs.
#[derive(Default)]
pub struct ExternalDictionaries {
    dir: Option<PathBuf>,
    settings: Option<PathBuf>,
    dicts: Vec<ExternalDictionary>,
    stamp: Option<Stamp>,
    checked: Option<Instant>,
    /// When to try again a lexicon that could not be opened (a file being
    /// written, or one another process is replacing).
    retry_at: Option<Instant>,
}

/// How long to wait before opening a lexicon that failed again.
const RETRY_AFTER: std::time::Duration = std::time::Duration::from_secs(5);

impl ExternalDictionaries {
    /// Lexicons in `dir`, turned on or off in the `settings` file.
    pub fn new(dir: PathBuf, settings: PathBuf) -> Self {
        Self {
            dir: Some(dir),
            settings: Some(settings),
            ..Self::default()
        }
    }

    #[inline]
    pub(crate) fn is_configured(&self) -> bool {
        self.dir.is_some() || !self.dicts.is_empty()
    }

    /// Opens the lexicons on first use, and again when the folder or the
    /// settings changed (checked at most every
    /// [`crate::user_file::RECHECK_AFTER`]).
    pub(crate) fn refresh(&mut self, system: &Dictionary) {
        let (Some(dir), Some(settings)) = (&self.dir, &self.settings) else {
            return;
        };
        let now = Instant::now();
        if self
            .checked
            .is_some_and(|t| now.saturating_duration_since(t) < crate::user_file::RECHECK_AFTER)
        {
            return;
        }
        self.checked = Some(now);
        let stamp = Stamp::read(dir, settings);
        if self.stamp.as_ref() == Some(&stamp) && self.retry_at.is_none_or(|t| now < t) {
            return;
        }
        let off = disabled(settings);
        // Unmap the old files first, so a replaced file is not kept open.
        self.dicts.clear();
        let mut failed = false;
        for name in stamp.files.keys().filter(|name| !off.contains(*name)) {
            match ExternalDictionary::open(&dir.join(name), system) {
                Ok(d) => self.dicts.push(d),
                Err(_) => failed = true,
            }
        }
        self.retry_at = failed.then(|| now + RETRY_AFTER);
        self.stamp = Some(stamp);
    }

    pub(crate) fn dicts(&self) -> &[ExternalDictionary] {
        &self.dicts
    }

    /// Whether any lexicon has been opened (for tests of the lazy loading).
    pub fn is_loaded(&self) -> bool {
        self.stamp.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_a_word_list_into_a_lexicon_with_its_own_pos_table() {
        let text = "# comment\nすいーと\tSweet IME\t固有名詞\nさじぇ\tサジェ\tサジェストのみ\nすいーと\tスイート\t名詞\n";
        let (bytes, count) = compile(text).unwrap();
        assert_eq!(count, 3);
        assert!(is_lexicon(&bytes));
        assert!(compile("# nothing\n").is_err());

        let dir = std::env::temp_dir().join(format!("sweet-ime-lexicon-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("test.dict");
        std::fs::write(&path, &bytes).unwrap();
        let lexicon = Dictionary::open(&path).unwrap();
        assert!(lexicon.is_lexicon());
        assert_eq!(lexicon.entry_count(), 3);
        assert_eq!(lexicon.connection(0, 0), 0);
        let mut surfaces: Vec<_> = lexicon
            .lookup("すいーと")
            .iter()
            .map(|e| e.surface.to_owned())
            .collect();
        surfaces.sort();
        assert_eq!(surfaces, ["Sweet IME", "スイート"]);
        let features: Vec<_> = (0..lexicon.pos_count())
            .map(|i| lexicon.feature(i as u16).unwrap())
            .collect();
        assert!(features.contains(&"名詞,固有名詞,一般,*,*,*,*"));
        assert!(features.contains(&""));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn settings_turn_dictionaries_off_and_on() {
        let dir =
            std::env::temp_dir().join(format!("sweet-ime-lexicon-settings-{}", std::process::id()));
        let settings = dir.join("dictionaries.txt");
        assert!(disabled(&settings).is_empty());
        set_enabled(&settings, "a.dict", false).unwrap();
        set_enabled(&settings, "b.dict", false).unwrap();
        set_enabled(&settings, "a.dict", true).unwrap();
        assert_eq!(disabled(&settings), HashSet::from(["b.dict".to_owned()]));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn toml_settings_turn_dictionaries_off_and_preserve_other_sections() {
        let dir =
            std::env::temp_dir().join(format!("sweet-ime-lexicon-toml-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let settings = dir.join("config.toml");
        std::fs::write(&settings, "[options]\nlive_conversion = false\n").unwrap();
        set_enabled(&settings, "a.dict", false).unwrap();
        set_enabled(&settings, "b.dict", false).unwrap();
        set_enabled(&settings, "a.dict", true).unwrap();
        assert_eq!(disabled(&settings), HashSet::from(["b.dict".to_owned()]));
        let text = std::fs::read_to_string(&settings).unwrap();
        assert!(text.contains("live_conversion = false"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_verifies_sidecar_and_rejects_mismatched_hash() {
        let dir = std::env::temp_dir().join(format!("sweet-ime-ext-open-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut sys_bytes = Vec::new();
        crate::dict::build(
            &mut sys_bytes,
            vec![crate::dict::SourceEntry {
                reading: "あ".into(),
                lid: 0,
                rid: 0,
                cost: 100,
                surface: "亜".into(),
            }],
            &["名詞,一般,*,*,*,*,*".into()],
            &[0i16],
        )
        .unwrap();
        let sys_path = dir.join("sys.dict");
        std::fs::write(&sys_path, sys_bytes).unwrap();
        let system = Dictionary::open(&sys_path).unwrap();

        let (lex_bytes, _) = compile("ぽむ\tぽむ車\t名詞\n").unwrap();
        let lex_path = dir.join("words.dict");
        std::fs::write(&lex_path, lex_bytes).unwrap();
        crate::trust::write_sidecar(&lex_path).unwrap();

        let opened = ExternalDictionary::open(&lex_path, &system).unwrap();
        assert_eq!(opened.word_count(), 1);

        std::fs::write(
            crate::trust::sidecar_path(&lex_path),
            format!("{}\n", "0".repeat(64)),
        )
        .unwrap();
        assert!(ExternalDictionary::open(&lex_path, &system).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
