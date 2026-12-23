//! User learning: remembers the candidates the user picked and prefers them
//! in later conversions. Persisted as TSV so every process using the IME
//! shares it (reloaded when the file changes).
//!
//! Line format: `reading \t surface \t lid \t rid \t count \t last_used_unix`

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Maximum number of remembered entries (least recently used are dropped).
const MAX_ENTRIES: usize = 20_000;
/// Maximum entries remembered for one reading. A crafted history file can
/// otherwise make loading quadratic.
const MAX_PER_READING: usize = 64;
const BLOOM_MIN_BITS: usize = 256;
const BLOOM_MAX_BITS: usize = 1 << 19;

#[inline]
fn bloom_hashes(bytes: &[u8]) -> (u64, u64) {
    let mut h1 = 0xcbf2_9ce4_8422_2325u64;
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
    for &b in bytes {
        h1 = (h1 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        h2 = h2
            .rotate_left(5)
            .wrapping_add(u64::from(b))
            .wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    h1 ^= h1 >> 33;
    h2 ^= h2 >> 29;
    (h1, h2)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Learned {
    pub surface: String,
    pub lid: u16,
    pub rid: u16,
    pub count: u32,
    pub last: u64,
}

#[derive(Default)]
pub struct UserHistory {
    entries: BTreeMap<Box<str>, Vec<Learned>>,
    /// Total number of `Learned` items across all readings.
    total_entries: usize,
    max_reading_len: usize,
    /// `(max_byte_len, char_len_mask)` for learned readings starting with each char.
    /// Bit `(char_len - 1).min(63)` is set when a reading of that char length exists.
    by_first: HashMap<char, (usize, u64)>,
    bloom: Vec<u64>,
    bloom_mask: usize,
    path: Option<PathBuf>,
    mtime: Option<SystemTime>,
    /// The file exists but could not be read, so it must not be saved over.
    unreadable: bool,
    /// History that another version keeps elsewhere, merged in when it changes.
    legacy: Option<PathBuf>,
    legacy_mtime: Option<SystemTime>,
    /// When the files were last checked for changes.
    checked: Option<Instant>,
}

/// A history line: `reading \t surface \t lid \t rid \t count \t last`.
fn parse_line(line: &str) -> Option<(&str, Learned)> {
    let mut f = line.splitn(6, '\t');
    let reading = f.next()?;
    let surface = f.next()?;
    let lid = f.next()?.parse().ok()?;
    let rid = f.next()?.parse().ok()?;
    let count = f.next()?.parse().ok()?;
    let last = f.next()?.parse().ok()?;
    Some((
        reading,
        Learned {
            surface: surface.to_string(),
            lid,
            rid,
            count,
            last,
        },
    ))
}

/// Milliseconds since the Unix epoch.
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

impl UserHistory {
    /// In-memory history (tests, or when no storage is available).
    pub fn new() -> Self {
        Self::default()
    }

    /// History persisted at `path` (created on first write).
    pub fn with_file(path: impl Into<PathBuf>) -> Self {
        let mut h = Self {
            path: Some(path.into()),
            ..Self::default()
        };
        h.reload_if_changed();
        h
    }

    pub fn len(&self) -> usize {
        self.total_entries
    }

    fn bloom_insert(&mut self, bytes: &[u8]) {
        if self.bloom.is_empty() {
            return;
        }
        let (h1, h2) = bloom_hashes(bytes);
        let b1 = (h1 as usize) & self.bloom_mask;
        let b2 = (h2 as usize) & self.bloom_mask;
        self.bloom[b1 >> 6] |= 1u64 << (b1 & 63);
        self.bloom[b2 >> 6] |= 1u64 << (b2 & 63);
    }

    fn bloom_may_contain(&self, bytes: &[u8]) -> bool {
        if self.bloom.is_empty() {
            return false;
        }
        let (h1, h2) = bloom_hashes(bytes);
        let b1 = (h1 as usize) & self.bloom_mask;
        let b2 = (h2 as usize) & self.bloom_mask;
        (self.bloom[b1 >> 6] & (1u64 << (b1 & 63))) != 0
            && (self.bloom[b2 >> 6] & (1u64 << (b2 & 63))) != 0
    }

    fn rebuild_bloom(&mut self) {
        if self.entries.is_empty() {
            self.bloom.clear();
            self.bloom_mask = 0;
            return;
        }
        let bits = self
            .entries
            .len()
            .saturating_mul(16)
            .next_power_of_two()
            .clamp(BLOOM_MIN_BITS, BLOOM_MAX_BITS);
        self.bloom.clear();
        self.bloom.resize(bits / 64, 0);
        self.bloom_mask = bits - 1;
        let mask = self.bloom_mask;
        for reading in self.entries.keys() {
            let (h1, h2) = bloom_hashes(reading.as_bytes());
            let b1 = (h1 as usize) & mask;
            let b2 = (h2 as usize) & mask;
            self.bloom[b1 >> 6] |= 1u64 << (b1 & 63);
            self.bloom[b2 >> 6] |= 1u64 << (b2 & 63);
        }
    }

    fn record_first(&mut self, reading: &str) {
        if let Some(first) = reading.chars().next() {
            let char_bit = 1u64 << reading.chars().count().saturating_sub(1).min(63);
            let entry = self.by_first.entry(first).or_insert((0, 0));
            entry.0 = entry.0.max(reading.len());
            entry.1 |= char_bit;
        }
    }

    fn rebuild_stats(&mut self) {
        self.total_entries = 0;
        self.max_reading_len = 0;
        self.by_first.clear();
        for (reading, v) in &mut self.entries {
            v.shrink_to_fit();
            self.total_entries += v.len();
            self.max_reading_len = self.max_reading_len.max(reading.len());
            if let Some(first) = reading.chars().next() {
                let char_bit = 1u64 << reading.chars().count().saturating_sub(1).min(63);
                let entry = self.by_first.entry(first).or_insert((0, 0));
                entry.0 = entry.0.max(reading.len());
                entry.1 |= char_bit;
            }
        }
        self.by_first.shrink_to_fit();
        self.rebuild_bloom();
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline]
    pub(crate) fn is_configured(&self) -> bool {
        self.path.is_some() || self.legacy.is_some() || !self.entries.is_empty()
    }

    fn file_mtime(path: &Path) -> Option<SystemTime> {
        std::fs::metadata(path).and_then(|m| m.modified()).ok()
    }

    /// Also takes in the history that another version keeps at `legacy`
    /// (v1.0.0-beta.8 wrote an encrypted `history.dat`). Its entries are
    /// merged into this history, which is saved, and the file is removed.
    /// Apps still running that version may write it again, so it is merged
    /// whenever it changes. A file that cannot be read yet (its key is not
    /// available) is kept and tried again.
    pub fn with_legacy_file(mut self, legacy: impl Into<PathBuf>) -> Self {
        self.legacy = Some(legacy.into());
        self.reload_if_changed();
        self
    }

    /// Re-reads the file if another process changed it.
    pub fn reload_if_changed(&mut self) {
        self.checked = Some(Instant::now());
        self.reload_main();
        self.merge_legacy();
    }

    /// Like [`Self::reload_if_changed`], unless the files were checked
    /// within [`crate::user_file::RECHECK_AFTER`]. For reading only: edits
    /// check first so that they never save over newer changes.
    pub fn reload_if_stale(&mut self) {
        if self
            .checked
            .is_none_or(|t| t.elapsed() >= crate::user_file::RECHECK_AFTER)
        {
            self.reload_if_changed();
        }
    }

    fn reload_main(&mut self) {
        let Some(path) = self.path.clone() else {
            return;
        };
        let mtime = match std::fs::metadata(&path).and_then(|metadata| metadata.modified()) {
            Ok(mtime) => Some(mtime),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                if self.mtime.take().is_some() || self.unreadable {
                    self.entries.clear();
                    self.total_entries = 0;
                    self.max_reading_len = 0;
                    self.by_first.clear();
                    self.bloom.clear();
                    self.bloom_mask = 0;
                    self.unreadable = false;
                }
                return;
            }
            Err(_) => {
                self.unreadable = true;
                return;
            }
        };
        if !self.unreadable && mtime == self.mtime {
            return;
        }
        let text = match crate::user_file::read(&path) {
            Ok(text) => text,
            // The file vanished after the metadata check: drop the cache, as
            // if it had already been gone when metadata ran.
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                self.entries.clear();
                self.total_entries = 0;
                self.max_reading_len = 0;
                self.by_first.clear();
                self.bloom.clear();
                self.bloom_mask = 0;
                self.mtime = None;
                self.unreadable = false;
                return;
            }
            Err(_) => {
                self.unreadable = true;
                return;
            }
        };
        self.entries.clear();
        self.total_entries = 0;
        self.max_reading_len = 0;
        self.by_first.clear();
        self.bloom.clear();
        self.bloom_mask = 0;
        for (reading, e) in text.lines().filter_map(parse_line) {
            self.entries
                .entry(reading.into())
                .or_insert_with(|| Vec::with_capacity(1))
                .push(e);
        }
        drop(text);
        for v in self.entries.values_mut() {
            if v.len() == 1 {
                continue;
            }
            // Sort once per reading, deduplicate surfaces in O(N), then keep at
            // most MAX_PER_READING newest items.
            v.sort_by_key(|a| std::cmp::Reverse(a.last));
            let mut kept = Vec::with_capacity(v.len().min(MAX_PER_READING));
            let mut seen = HashSet::with_capacity(v.len().min(MAX_PER_READING));
            for e in std::mem::take(v) {
                if seen.insert(e.surface.clone()) {
                    kept.push(e);
                    if kept.len() == MAX_PER_READING {
                        break;
                    }
                }
            }
            *v = kept;
            v.shrink_to_fit();
        }
        self.rebuild_stats();
        self.evict();
        self.unreadable = false;
        self.mtime = mtime;
    }

    fn merge_legacy(&mut self) {
        let (Some(legacy), Some(_)) = (self.legacy.clone(), &self.path) else {
            return;
        };
        let mtime = Self::file_mtime(&legacy);
        if self.unreadable || mtime.is_none() || mtime == self.legacy_mtime {
            return;
        }
        let Ok(text) = crate::user_file::read(&legacy) else {
            return;
        };
        for (reading, e) in text.lines().filter_map(parse_line) {
            let known = self
                .entries
                .get_mut(reading)
                .and_then(|v| v.iter_mut().find(|x| x.surface == e.surface));
            match known {
                Some(x) if x.last >= e.last => x.count = x.count.max(e.count),
                Some(x) => {
                    let count = x.count.max(e.count);
                    self.insert(reading, Learned { count, ..e });
                }
                None => self.insert(reading, e),
            }
        }
        self.evict();
        if self.save().is_ok() {
            self.legacy_mtime = mtime;
            if Self::file_mtime(&legacy) == mtime && std::fs::remove_file(&legacy).is_ok() {
                self.legacy_mtime = None;
            }
        }
    }

    /// Whether the file exists but could not be read. The history is then not
    /// saved, so the file is kept.
    pub fn is_unreadable(&self) -> bool {
        self.unreadable
    }

    fn insert(&mut self, reading: &str, e: Learned) {
        if reading.is_empty()
            || e.surface.is_empty()
            || reading.contains(['\t', '\n', '\r', '\0'])
            || e.surface.contains(['\t', '\n', '\r', '\0'])
        {
            return;
        }
        self.max_reading_len = self.max_reading_len.max(reading.len());
        self.record_first(reading);
        let is_new_reading = !self.entries.contains_key(reading);
        let v = self
            .entries
            .entry(reading.into())
            .or_insert_with(|| Vec::with_capacity(1));
        let before = v.len();
        v.retain(|x| x.surface != e.surface);
        // Newest first; on equal timestamps the just-inserted entry wins
        // because the sort is stable.
        v.insert(0, e);
        v.sort_by_key(|a| std::cmp::Reverse(a.last));
        v.truncate(MAX_PER_READING);
        self.total_entries = self.total_entries.saturating_sub(before) + v.len();
        if is_new_reading {
            if self.bloom.is_empty()
                || (self.entries.len().saturating_mul(16) > self.bloom_mask + 1
                    && self.bloom_mask + 1 < BLOOM_MAX_BITS)
            {
                self.rebuild_bloom();
            } else {
                self.bloom_insert(reading.as_bytes());
            }
        }
    }

    /// Records that the user chose `surface` for `reading`.
    pub fn learn(&mut self, reading: &str, surface: &str, lid: u16, rid: u16) {
        if reading.is_empty()
            || surface.is_empty()
            || reading.contains(['\t', '\n', '\r', '\0'])
            || surface.contains(['\t', '\n', '\r', '\0'])
        {
            return;
        }
        self.reload_if_changed();
        let count = self
            .entries
            .get(reading)
            .and_then(|v| v.iter().find(|x| x.surface == surface))
            .map_or(0, |x| x.count);
        self.insert(
            reading,
            Learned {
                surface: surface.to_string(),
                lid,
                rid,
                count: count.saturating_add(1),
                last: now(),
            },
        );
        self.evict();
        if let Err(_e) = self.save() {
            // Learning is best-effort; conversion keeps working without it.
        }
    }

    /// Forgets a learned surface (e.g. the user deleted a wrong suggestion).
    pub fn forget(&mut self, reading: &str, surface: &str) {
        self.reload_if_changed();
        if let Some(v) = self.entries.get_mut(reading) {
            let before = v.len();
            v.retain(|x| x.surface != surface);
            self.total_entries -= before - v.len();
            if v.is_empty() {
                self.entries.remove(reading);
            } else {
                v.shrink_to_fit();
            }
            let _ = self.save();
        }
    }

    fn evict(&mut self) {
        let n = self.len();
        if n <= MAX_ENTRIES {
            return;
        }
        let mut all: Vec<u64> = self.entries.values().flatten().map(|e| e.last).collect();
        let cutoff = *all.select_nth_unstable(n - MAX_ENTRIES).1;
        drop(all);
        for v in self.entries.values_mut() {
            v.retain(|e| e.last >= cutoff);
        }
        self.entries.retain(|_, v| !v.is_empty());
        // Entries with the same timestamp all survive the cutoff above; trim
        // whole readings until the count fits.
        let mut n: usize = self.entries.values().map(Vec::len).sum();
        if n > MAX_ENTRIES {
            // Preserve the original timestamp and reading tie-break without
            // copying every key. Only the final boundary must outlive the scan.
            let mut keys: Vec<_> = self
                .entries
                .iter()
                .map(|(reading, v)| (v[0].last, reading.as_ref(), v.len()))
                .collect();
            keys.sort_unstable();
            let mut boundary = None;
            for (last, reading, len) in keys {
                n -= len;
                if n <= MAX_ENTRIES {
                    boundary = Some((last, reading.to_owned()));
                    break;
                }
            }
            if let Some((last, key)) = boundary {
                self.entries
                    .retain(|reading, v| (v[0].last, reading.as_ref()) > (last, key.as_str()));
            }
        }
        self.rebuild_stats();
    }

    fn save(&mut self) -> io::Result<()> {
        let Some(path) = self.path.clone() else {
            return Ok(());
        };
        if self.unreadable {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the learning history could not be read",
            ));
        }
        let mut text = String::with_capacity(self.total_entries * 48);
        for (reading, v) in &self.entries {
            for e in v {
                writeln!(
                    text,
                    "{reading}\t{}\t{}\t{}\t{}\t{}",
                    e.surface, e.lid, e.rid, e.count, e.last
                )
                .expect("writing to a String cannot fail");
            }
        }
        crate::user_file::write_protected(&path, &text)?;
        self.mtime = Self::file_mtime(&path);
        Ok(())
    }

    /// Every learned entry as (reading, entry), most recent first.
    pub fn all(&mut self) -> Vec<(String, Learned)> {
        self.reload_if_changed();
        let mut v: Vec<(String, Learned)> = self
            .entries
            .iter()
            .flat_map(|(r, es)| es.iter().map(move |e| (r.to_string(), e.clone())))
            .collect();
        v.sort_by_key(|a| std::cmp::Reverse(a.1.last));
        v
    }

    /// Forgets what was learned (or chosen again) in the last `within`.
    /// Returns how many entries went.
    pub fn forget_recent(&mut self, within: std::time::Duration) -> io::Result<usize> {
        self.reload_if_changed();
        if self.unreadable {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "the learning history could not be read",
            ));
        }
        let cutoff = now().saturating_sub(within.as_millis() as u64);
        let before = self.len();
        for v in self.entries.values_mut() {
            v.retain(|e| e.last < cutoff);
        }
        self.entries.retain(|_, v| !v.is_empty());
        self.rebuild_stats();
        let removed = before - self.len();
        if removed > 0 {
            self.save()?;
        }
        Ok(removed)
    }

    /// Forgets everything.
    pub fn clear(&mut self) -> io::Result<()> {
        // Remove the old history first: if this fails, the main file still
        // holds the entries, so a later reload cannot migrate them back into
        // an empty file.
        if let Some(legacy) = &self.legacy {
            match std::fs::remove_file(legacy) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        self.legacy_mtime = None;
        // Explicit clearing can replace an unreadable file.
        if let Some(path) = &self.path {
            crate::user_file::write_protected(path, "")?;
            self.mtime = Self::file_mtime(path);
        }
        self.entries.clear();
        self.total_entries = 0;
        self.max_reading_len = 0;
        self.by_first.clear();
        self.bloom.clear();
        self.bloom_mask = 0;
        self.unreadable = false;
        Ok(())
    }

    /// Learned surfaces for exactly `reading`, most recent first.
    pub fn lookup(&self, reading: &str) -> &[Learned] {
        self.entries.get(reading).map_or(&[], Vec::as_slice)
    }

    /// Learned entries whose reading strictly extends `prefix`, most recent first.
    pub fn predictive(&self, prefix: &str) -> Vec<(&str, &Learned)> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let mut v: Vec<(&str, &Learned)> = self
            .entries
            .range::<str, _>((
                std::ops::Bound::Excluded(prefix),
                std::ops::Bound::Unbounded,
            ))
            .take_while(|(r, _)| r.starts_with(prefix))
            .flat_map(|(r, es)| es.iter().map(move |e| (r.as_ref(), e)))
            .collect();
        v.sort_by_key(|a| std::cmp::Reverse(a.1.last));
        v
    }

    /// Calls `f(len_bytes, entry)` for learned readings that are a prefix of `text`.
    pub fn common_prefix<'a>(&'a self, text: &str, mut f: impl FnMut(usize, &'a Learned)) {
        if self.entries.is_empty() {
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
            let prefix = &text[..end];
            if !self.bloom_may_contain(prefix.as_bytes()) {
                continue;
            }
            if let Some(v) = self.entries.get(prefix) {
                for e in v {
                    f(end, e);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learn_persist_reload() {
        let dir = std::env::temp_dir().join(format!("sweet-ime-test-{}", std::process::id()));
        let path = dir.join("history.tsv");
        let _ = std::fs::remove_file(&path);
        let mut h = UserHistory::with_file(&path);
        h.learn("きしゃ", "汽車", 1, 1);
        h.learn("きしゃ", "汽車", 1, 1);
        h.learn("きしゃ", "帰社", 2, 2);
        assert_eq!(h.lookup("きしゃ")[0].surface, "帰社");
        let h2 = UserHistory::with_file(&path);
        let v = h2.lookup("きしゃ");
        assert_eq!(v.len(), 2);
        assert_eq!(v.iter().find(|e| e.surface == "汽車").unwrap().count, 2);
        let mut seen = Vec::new();
        h2.common_prefix("きしゃのきしゃ", |l, e| {
            seen.push((l, e.surface.clone()))
        });
        assert_eq!(seen.len(), 2);
        assert!(seen.iter().all(|(l, _)| *l == "きしゃ".len()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn eviction_breaks_timestamp_ties_by_reading() {
        let mut h = UserHistory::new();
        for i in 0..MAX_ENTRIES + 2 {
            h.insert(
                &format!("key{i:05}"),
                Learned {
                    surface: "word".into(),
                    lid: 1,
                    rid: 1,
                    count: 1,
                    last: 42,
                },
            );
        }
        h.evict();
        assert_eq!(h.len(), MAX_ENTRIES);
        assert_eq!(h.entries.first_key_value().unwrap().0.as_ref(), "key00002");
    }

    #[test]
    fn caps_the_history_for_one_reading() {
        let mut h = UserHistory::new();
        for i in 0..(MAX_PER_READING + 20) {
            h.learn("よみ", &format!("語{i}"), 0, 0);
        }
        assert_eq!(h.all().len(), MAX_PER_READING);
    }

    #[test]
    fn loading_caps_one_reading_without_scanning_per_line() {
        let dir = std::env::temp_dir().join(format!("sweet-ime-cap-load-{}", std::process::id()));
        let path = dir.join("history.tsv");
        std::fs::create_dir_all(&dir).unwrap();
        let mut text = String::new();
        for i in 0..100 {
            text.push_str(&format!("よみ\t語{i}\t0\t0\t1\t{i}\n"));
        }
        std::fs::write(&path, text).unwrap();
        let mut h = UserHistory::with_file(&path);
        assert_eq!(h.all().len(), MAX_PER_READING);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn forget_recent_keeps_older_entries() {
        let mut h = UserHistory::new();
        let day_ago = now() - 24 * 3600 * 1000;
        h.insert(
            "きしゃ",
            Learned {
                surface: "汽車".into(),
                lid: 1,
                rid: 1,
                count: 3,
                last: day_ago,
            },
        );
        h.learn("きしゃ", "帰社", 2, 2);
        h.learn("かんじ", "幹事", 2, 2);
        assert_eq!(
            h.forget_recent(std::time::Duration::from_secs(3600))
                .unwrap(),
            2
        );
        assert_eq!(h.lookup("きしゃ").len(), 1);
        assert_eq!(h.lookup("きしゃ")[0].surface, "汽車");
        assert!(h.lookup("かんじ").is_empty());
    }

    #[test]
    fn merges_and_removes_the_beta_8_history() {
        let dir =
            std::env::temp_dir().join(format!("sweet-ime-legacy-history-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, legacy) = (dir.join("history.tsv"), dir.join("history.dat"));
        let mut h = UserHistory::with_file(&path);
        h.learn("きしゃ", "汽車", 1, 1);
        let newer = now() + 1000;
        std::fs::write(
            &legacy,
            format!("きしゃ\t汽車\t1\t1\t5\t1\nかんじ\t漢字\t2\t2\t1\t{newer}\n"),
        )
        .unwrap();
        let original_mtime = std::fs::metadata(&legacy).unwrap().modified().unwrap();
        let mut h = UserHistory::with_file(&path).with_legacy_file(&legacy);
        assert!(!legacy.exists());
        let kisha = &h.lookup("きしゃ")[0];
        assert_eq!((kisha.count, kisha.last > 1), (5, true));
        assert_eq!(h.lookup("かんじ")[0].last, newer);
        // An app still running beta.8 writes its file again.
        std::fs::write(&legacy, "ほん\t本\t3\t3\t1\t1\n").unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(&legacy)
            .unwrap()
            .set_modified(original_mtime)
            .unwrap();
        h.reload_if_changed();
        assert!(!legacy.exists());
        assert_eq!(UserHistory::with_file(&path).len(), 3);
        // One that cannot be decrypted yet stays for a later try.
        let sealed = b"SWEETIME\0ENC\x01\xffsealed".to_vec();
        std::fs::write(&legacy, &sealed).unwrap();
        h.learn("ほん", "本", 3, 3);
        assert_eq!(std::fs::read(&legacy).unwrap(), sealed);
        assert_eq!(UserHistory::with_file(&path).lookup("ほん")[0].count, 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn retries_legacy_migration_after_a_failed_save() {
        let dir =
            std::env::temp_dir().join(format!("sweet-ime-legacy-retry-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("history.tsv");
        let legacy = dir.join("history.dat");
        let mut history = UserHistory::with_file(&path);
        history.legacy = Some(legacy.clone());
        std::fs::write(&legacy, "ほん\t本\t3\t3\t1\t1\n").unwrap();

        // Block the final rename without affecting the source file.
        std::fs::create_dir(&path).unwrap();
        history.merge_legacy();
        assert!(legacy.exists());
        std::fs::remove_dir(&path).unwrap();

        history.reload_if_changed();
        assert!(!legacy.exists());
        assert_eq!(UserHistory::with_file(&path).lookup("ほん").len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn reload_drops_entries_when_the_history_file_is_deleted() {
        let dir =
            std::env::temp_dir().join(format!("sweet-ime-history-deleted-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("history.tsv");
        let mut history = UserHistory::with_file(&path);
        history.learn("ほん", "本", 3, 3);
        std::fs::remove_file(&path).unwrap();

        history.learn("はな", "花", 3, 3);
        assert!(UserHistory::with_file(&path).lookup("ほん").is_empty());
        assert_eq!(history.len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn clear_removes_unreadable_legacy_history() {
        let dir = std::env::temp_dir().join(format!(
            "sweet-ime-clear-legacy-history-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("history.tsv");
        let legacy = dir.join("history.dat");
        std::fs::write(&legacy, b"SWEETIME\0ENC\x01\xffsealed").unwrap();
        let mut history = UserHistory::with_file(&path).with_legacy_file(&legacy);
        history.learn("ほん", "本", 3, 3);
        assert!(legacy.exists());

        history.clear().unwrap();
        assert!(!legacy.exists());
        assert!(
            UserHistory::with_file(&path)
                .with_legacy_file(&legacy)
                .is_empty()
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn failed_legacy_removal_keeps_the_main_history() {
        let dir = std::env::temp_dir().join(format!(
            "sweet-ime-clear-legacy-failure-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("history.tsv");
        let legacy = dir.join("history.dat");
        // A directory makes remove_file fail on every platform.
        std::fs::create_dir(&legacy).unwrap();
        let mut history = UserHistory::with_file(&path).with_legacy_file(&legacy);
        history.learn("ほん", "本", 3, 3);

        assert!(history.clear().is_err());
        assert_eq!(history.lookup("ほん").len(), 1);
        assert_eq!(UserHistory::with_file(&path).lookup("ほん").len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn keeps_a_file_it_cannot_read() {
        let dir = std::env::temp_dir().join(format!(
            "sweet-ime-unreadable-history-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("history.tsv");
        // Encrypted with a scheme that no platform here can open.
        let bytes = b"SWEETIME\0ENC\x01\xffsealed".to_vec();
        std::fs::write(&path, &bytes).unwrap();
        let mut h = UserHistory::with_file(&path);
        assert!(h.is_unreadable());
        h.learn("きしゃ", "汽車", 1, 1);
        h.forget("きしゃ", "汽車");
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        h.clear().unwrap();
        assert!(!h.is_unreadable());
        assert_ne!(std::fs::read(&path).unwrap(), bytes);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reload_deduplicates_non_adjacent_surfaces_and_ignores_control_chars() {
        let dir =
            std::env::temp_dir().join(format!("sweet-ime-dedup-control-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("history.tsv");
        std::fs::write(
            &path,
            "きしゃ\t汽車\t1\t1\t1\t30\nきしゃ\t記者\t1\t1\t1\t20\nきしゃ\t汽車\t1\t1\t9\t10\n",
        )
        .unwrap();
        let mut h = UserHistory::with_file(&path);
        let entries = h.lookup("きしゃ");
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].surface, "汽車");
        assert_eq!(entries[1].surface, "記者");
        h.learn("あ\r", "亜", 1, 1);
        h.learn("あ", "亜\0", 1, 1);
        assert!(h.lookup("あ").is_empty());
        assert!(h.lookup("あ\r").is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn common_prefix_filter_handles_inserts_long_keys_forget_clear_and_reload() {
        let dir =
            std::env::temp_dir().join(format!("sweet-ime-prefix-filter-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("history.tsv");
        let long_reading = "あ".repeat(70);
        let long_input = format!("{long_reading}い");
        let mut h = UserHistory::with_file(&path);
        h.learn("あ", "亜", 1, 1);
        h.learn(&long_reading, "長語", 1, 1);
        for i in 0..32 {
            h.learn(&format!("き{i}"), &format!("語{i}"), 1, 1);
        }
        let collect = |hist: &UserHistory, text: &str| {
            let mut out = Vec::new();
            hist.common_prefix(text, |l, e| out.push((l, e.surface.clone())));
            out
        };
        assert_eq!(
            collect(&h, &long_input),
            vec![
                ("あ".len(), "亜".into()),
                (long_reading.len(), "長語".into())
            ]
        );
        assert!(collect(&h, "んんん").is_empty());

        let h_reloaded = UserHistory::with_file(&path);
        assert_eq!(
            collect(&h_reloaded, &long_input),
            vec![
                ("あ".len(), "亜".into()),
                (long_reading.len(), "長語".into())
            ]
        );

        h.forget(&long_reading, "長語");
        assert_eq!(collect(&h, &long_input), vec![("あ".len(), "亜".into())]);
        h.clear().unwrap();
        assert!(collect(&h, &long_input).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
