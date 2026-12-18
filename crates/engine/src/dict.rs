//! System dictionary: reading -> word entries, plus the connection cost matrix.
//!
//! File layout (all integers little-endian, sections 8-byte aligned):
//!
//! ```text
//! header (80 bytes)
//!   magic      [u8; 8]  = b"SWDICT01"
//!   dim        u32      number of POS ids (connection matrix is dim x dim)
//!   unk_id     u16      POS id used for unknown words
//!   _pad       u16
//!   fst_off    u64, fst_len u64
//!   ent_off    u64, ent_count u64
//!   str_off    u64, str_len u64
//!   conn_off   u64      connection matrix: dim*dim i16, then dim bytes of PosClass
//!   feat_off   u64      POS feature strings (0 in older files): dim times
//!                       u16 length + UTF-8 bytes
//! ```
//!
//! New system dictionaries store an optional kana prefix index between the
//! header and fst_off. Its header is an 8-byte magic and a u64 byte length.
//! Older readers still find the complete FST at fst_off.
//!
//! The FST maps each reading to `(first_entry << 24) | count`.
//! Each entry is 12 bytes: lid u16, rid u16, cost i16, surface_len u16, surface_off u32.
//!
//! A lexicon (an external dictionary, see [`crate::external_dict`]) has the
//! magic `b"SWLEX001"`, no connection matrix (`conn_off` is 0) and always a
//! feature section. Its POS ids index its own feature table, which is mapped
//! to the system dictionary's ids by feature when the lexicon is opened.

use fst::Streamer;
use fst::raw::Output;
use memmap2::Mmap;
use std::fs::File;
use std::io::{self, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DICT_ID: AtomicU64 = AtomicU64::new(1);

const MAGIC: &[u8; 8] = b"SWDICT01";
const LEXICON_MAGIC: &[u8; 8] = b"SWLEX001";
const HEADER_LEN: usize = 80;
const ENTRY_LEN: usize = 12;
const PREFIX_MAGIC: &[u8; 8] = b"SWKANA02";
// The short index stores one to three kana. The high 32 bits hold
// (first_entry << 10) | count. The low 32 bits filter fourth kana.
// Collisions only trigger extra searches in the complete index.
const PROBE: usize = 4;
const KANA_BYTES: usize = 3;
const COUNT_BITS: usize = 10;
const COUNT_LIMIT: usize = 1 << COUNT_BITS;

fn unpack_short(value: u64) -> Option<u64> {
    let range = value >> 32;
    (range != 0).then_some((range >> COUNT_BITS) << 24 | (range & (COUNT_LIMIT as u64 - 1)))
}

fn kana_key(text: &str, key: &mut [u8; PROBE]) -> Option<usize> {
    let mut len = 0;
    for c in text.chars().take(PROBE) {
        key[len] = match c {
            'ぁ'..='ゖ' => (c as u32 - 'ぁ' as u32) as u8,
            'ー' => 87,
            _ => return None,
        };
        len += 1;
    }
    Some(len)
}

/// Bundled spellings shared by the dictionary compiler and neural reranker.
pub const VRCHAT_TERMS: &str = include_str!("vrchat.tsv");
/// Canonical technical spellings and their Japanese readings.
pub const TECH_TERMS: &str = include_str!("tech_terms.tsv");
/// Internet slang and meme phrases. Dictionary entries only: unlike the
/// spellings above, the reranker does not prefer them.
pub const NET_SLANG: &str = include_str!("net_slang.tsv");

/// Coarse part-of-speech class used for bunsetsu segmentation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum PosClass {
    /// Starts a new bunsetsu (nouns, verbs, adjectives, adverbs, ...).
    Content = 0,
    /// Attaches to the preceding bunsetsu (particles, auxiliaries, suffixes).
    Functional = 1,
    /// Prefix: starts a bunsetsu and the following content word joins it.
    Prefix = 2,
    /// BOS/EOS.
    Boundary = 3,
    /// Content noun: consecutive nouns form one compound bunsetsu.
    Noun = 4,
}

impl PosClass {
    #[inline]
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Functional,
            2 => Self::Prefix,
            3 => Self::Boundary,
            4 => Self::Noun,
            _ => Self::Content,
        }
    }

    /// Classify from an id.def feature string such as `名詞,接尾,一般,*,*,*,*`.
    pub fn classify(feature: &str) -> Self {
        let mut it = feature.split(',');
        let p0 = it.next().unwrap_or("");
        let p1 = it.next().unwrap_or("");
        let p2 = it.next().unwrap_or("");
        match p0 {
            "BOS/EOS" => Self::Boundary,
            "助詞" | "助動詞" => Self::Functional,
            "その他" if p1 == "間投" => Self::Functional,
            "記号" if matches!(p1, "読点" | "句点" | "括弧閉") => Self::Functional,
            "接頭詞" => Self::Prefix,
            "記号" if p1 == "括弧開" => Self::Prefix,
            "名詞" | "動詞" | "形容詞" if matches!(p1, "接尾" | "接尾可能") => {
                Self::Functional
            }
            "動詞" | "形容詞" if p1 == "非自立" => Self::Functional,
            "名詞" if matches!(p1, "特殊" | "非自立") && p2 == "助動詞語幹" => {
                Self::Functional
            }
            "名詞" if p1 == "動詞非自立的" => Self::Functional,
            "名詞"
                if !matches!(
                    p1,
                    "非自立" | "代名詞" | "副詞可能" | "接続詞的" | "ナイ形容詞語幹" | "引用文字列"
                ) =>
            {
                Self::Noun
            }
            _ => Self::Content,
        }
    }
}

pub(crate) const META_CLASS_MASK: u16 = 0x0007;
pub(crate) const META_BOS_AUX: u16 = 0x0008;
pub(crate) const META_NON_NOUN: u16 = 0x0010;
pub(crate) const META_NOUN_HIJIRITSU: u16 = 0x0020;
pub(crate) const META_KEIYODOSHI_GOKAN: u16 = 0x0040;
pub(crate) const META_FUKUSHI_KANOU: u16 = 0x0080;
pub(crate) const META_DOUSHI_JIRITSU: u16 = 0x0100;
pub(crate) const META_SAHEN_SETSUZOKU: u16 = 0x0200;
pub(crate) const META_DOUSHI_RENYOU: u16 = 0x0400;
pub(crate) const META_KAKUJOSHI: u16 = 0x0800;
pub(crate) const META_JOSHI: u16 = 0x1000;
pub(crate) const META_KEIYOUSHI: u16 = 0x2000;
pub(crate) const META_NOUN_SUFFIX: u16 = 0x4000;
pub(crate) const META_DOUSHI: u16 = 0x8000;

fn classify_meta(feature: &str) -> u16 {
    let mut meta = PosClass::classify(feature) as u16;
    if feature.starts_with("動詞,非自立,") || feature.starts_with("形容詞,非自立,") {
        meta |= META_BOS_AUX;
    }
    if !feature.starts_with("名詞") {
        meta |= META_NON_NOUN;
    }
    if feature.starts_with("名詞,非自立") {
        meta |= META_NOUN_HIJIRITSU;
    }
    if feature.starts_with("名詞,形容動詞語幹") {
        meta |= META_KEIYODOSHI_GOKAN;
    }
    if feature.starts_with("名詞,副詞可能") {
        meta |= META_FUKUSHI_KANOU;
    }
    if feature.starts_with("動詞") {
        meta |= META_DOUSHI;
        if feature.starts_with("動詞,自立") {
            meta |= META_DOUSHI_JIRITSU;
            if feature.starts_with("動詞,自立,") && feature.contains(",連用") {
                meta |= META_DOUSHI_RENYOU;
            }
        }
    }
    if feature.starts_with("名詞,サ変接続") {
        meta |= META_SAHEN_SETSUZOKU;
    }
    if feature.starts_with("助詞") {
        meta |= META_JOSHI;
        if feature.starts_with("助詞,格助詞,") {
            meta |= META_KAKUJOSHI;
        }
    }
    if feature.starts_with("形容詞") {
        meta |= META_KEIYOUSHI;
    }
    if feature.starts_with("名詞,接尾") {
        meta |= META_NOUN_SUFFIX;
    }
    meta
}

#[cfg(test)]
mod metadata_tests {
    use super::{
        META_BOS_AUX, META_CLASS_MASK, META_DOUSHI_JIRITSU, META_DOUSHI_RENYOU, META_FUKUSHI_KANOU,
        META_JOSHI, META_KAKUJOSHI, META_KEIYODOSHI_GOKAN, META_KEIYOUSHI, META_NON_NOUN,
        META_NOUN_HIJIRITSU, META_NOUN_SUFFIX, META_SAHEN_SETSUZOKU, PosClass, classify_meta,
    };

    #[test]
    fn cached_feature_flags_match_the_original_prefix_checks() {
        for feature in [
            "動詞,非自立,*,*,一段,基本形,来る",
            "形容詞,非自立,*,*,形容詞,基本形,ない",
            "動詞,自立,*,*,一段,基本形,来る",
            "動詞,自立,*,*,一段,連用形,見る",
            "名詞,非自立,一般,*,*,*,こと",
            "名詞,形容動詞語幹,*,*,*,*,あと",
            "名詞,副詞可能,*,*,*,*,時間",
            "名詞,サ変接続,*,*,*,*,連絡",
            "名詞,接尾,サ変接続,*,*,*,化",
            "助詞,格助詞,一般,*,*,*,に",
            "名詞,一般,*,*,*,*,*",
            "",
        ] {
            let meta = classify_meta(feature);
            assert_eq!(meta & META_CLASS_MASK, PosClass::classify(feature) as u16);
            assert_eq!(
                meta & META_BOS_AUX != 0,
                feature.starts_with("動詞,非自立,") || feature.starts_with("形容詞,非自立,")
            );
            assert_eq!(meta & META_NON_NOUN != 0, !feature.starts_with("名詞"));
            assert_eq!(
                meta & META_NOUN_HIJIRITSU != 0,
                feature.starts_with("名詞,非自立")
            );
            assert_eq!(
                meta & META_KEIYODOSHI_GOKAN != 0,
                feature.starts_with("名詞,形容動詞語幹")
            );
            assert_eq!(
                meta & META_FUKUSHI_KANOU != 0,
                feature.starts_with("名詞,副詞可能")
            );
            assert_eq!(
                meta & META_DOUSHI_JIRITSU != 0,
                feature.starts_with("動詞,自立")
            );
            assert_eq!(
                meta & META_DOUSHI_RENYOU != 0,
                feature.starts_with("動詞,自立,") && feature.contains(",連用")
            );
            assert_eq!(
                meta & META_SAHEN_SETSUZOKU != 0,
                feature.starts_with("名詞,サ変接続")
            );
            assert_eq!(meta & META_JOSHI != 0, feature.starts_with("助詞"));
            assert_eq!(
                meta & META_KAKUJOSHI != 0,
                feature.starts_with("助詞,格助詞,")
            );
            assert_eq!(meta & META_KEIYOUSHI != 0, feature.starts_with("形容詞"));
            assert_eq!(
                meta & META_NOUN_SUFFIX != 0,
                feature.starts_with("名詞,接尾")
            );
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Entry<'a> {
    pub lid: u16,
    pub rid: u16,
    pub cost: i16,
    pub surface: &'a str,
}

/// Source entry for building a dictionary.
#[derive(Clone, Debug)]
pub struct SourceEntry {
    pub reading: String,
    pub lid: u16,
    pub rid: u16,
    pub cost: i16,
    pub surface: String,
}

#[derive(Clone)]
struct Bytes(Arc<Mmap>, usize, usize);

impl AsRef<[u8]> for Bytes {
    fn as_ref(&self) -> &[u8] {
        &self.0[self.1..self.1 + self.2]
    }
}

pub struct Dictionary {
    id: u64,
    map: Arc<Mmap>,
    fst: fst::Map<Bytes>,
    kana: Option<fst::Map<Bytes>>,
    dim: usize,
    unk_id: u16,
    ent_off: usize,
    ent_count: usize,
    str_off: usize,
    str_end: usize,
    conn_off: usize,
    /// A lexicon without a connection matrix.
    lexicon: bool,
    /// Precomputed coarse POS class and feature flags per POS id (`dim` entries).
    pos_meta: Box<[u16]>,
    /// Start of the POS feature section in `map`, or 0 when absent.
    feat_base: usize,
    /// Relative byte offsets from `feat_base` for each feature record (`dim + 1` entries).
    feat_offs: Box<[u32]>,
}

fn rd_u64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes(b[o..o + 2].try_into().unwrap())
}

// FST v3 stores the masked CRC32C of everything except its last four bytes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
fn extend_crc32c(initial: u32, bytes: &[u8]) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u8, _mm_crc32_u64};
    // Independent chains hide the latency of CRC32. To concatenate two
    // lanes, advance the first remainder by LANE zero bytes, then XOR the
    // second remainder (computed with zero initial state).
    const LANE: usize = 1024;
    static SHIFT: [[u32; 256]; 4] = {
        let mut table = [[0; 256]; 4];
        let mut bit = 0;
        while bit < 32 {
            let mut x = 1u32 << bit;
            let mut i = 0;
            while i < LANE * 8 {
                x = (x >> 1) ^ if x & 1 != 0 { 0x82f63b78 } else { 0 };
                i += 1;
            }
            let base = 1 << (bit % 8);
            let mut j = 0;
            while j < base {
                table[bit / 8][base + j] = table[bit / 8][j] ^ x;
                j += 1;
            }
            bit += 1;
        }
        table
    };
    let shift = |crc: u64| {
        let [a, b, c, d] = (crc as u32).to_le_bytes();
        u64::from(
            SHIFT[0][a as usize]
                ^ SHIFT[1][b as usize]
                ^ SHIFT[2][c as usize]
                ^ SHIFT[3][d as usize],
        )
    };
    let mut crc = initial as u64;
    let (blocks, rest) = bytes.as_chunks::<{ LANE * 3 }>();
    for block in blocks {
        let (words, _) = block.as_chunks::<8>();
        let (mut b, mut c) = (0, 0);
        for i in 0..LANE / 8 {
            crc = _mm_crc32_u64(crc, u64::from_le_bytes(words[i]));
            b = _mm_crc32_u64(b, u64::from_le_bytes(words[i + LANE / 8]));
            c = _mm_crc32_u64(c, u64::from_le_bytes(words[i + LANE / 4]));
        }
        crc = shift(shift(crc) ^ b) ^ c;
    }
    let (words, tail) = rest.as_chunks::<8>();
    for &word in words {
        crc = _mm_crc32_u64(crc, u64::from_le_bytes(word));
    }
    let mut crc = crc as u32;
    for &byte in tail {
        crc = _mm_crc32_u8(crc, byte);
    }
    crc
}

#[cfg(target_arch = "x86_64")]
fn mask_crc32c(crc: u32) -> u32 {
    (!crc).rotate_right(15).wrapping_add(0xa282ead8)
}

fn validate_index_header(fst_bytes: &[u8]) -> io::Result<()> {
    let fst_len = fst_bytes.len();
    if fst_bytes.len() < 36 {
        return Err(invalid("truncated dictionary index"));
    }
    let version = rd_u64(fst_bytes, 0);
    // The compiler writes FST version 3 or newer. An older version has no
    // checksum and can hide a corrupted node behind a fake version.
    if version < 3 {
        return Err(invalid("old dictionary index version"));
    }
    let footer = 20;
    let root = rd_u64(fst_bytes, fst_len - footer + 8);
    let valid_root = if root == 0 {
        fst_len == 16 + footer
    } else {
        root == (fst_len - footer - 1) as u64
    };
    if !valid_root || usize::try_from(rd_u64(fst_bytes, fst_len - footer)).is_err() {
        return Err(invalid("invalid dictionary index footer"));
    }
    Ok(())
}

fn verify_index(index: &fst::Map<&[u8]>, _source: Option<(&File, usize)>) -> io::Result<()> {
    let raw = index.as_fst();
    #[cfg(target_arch = "x86_64")]
    if rd_u64(raw.as_bytes(), 0) == 3 && is_x86_feature_detected!("sse4.2") {
        let bytes = raw.as_bytes();
        let end = bytes.len() - 4;
        // Verify the complete checksum in short-lived mappings. Keeping a
        // single view resident would fault in the entire index at startup.
        const WINDOW: usize = 3 * 1024 * 1024;
        let mut crc = u32::MAX;
        for (i, chunk) in bytes[..end].chunks(WINDOW).enumerate() {
            let view = _source.and_then(|(file, offset)| {
                // SAFETY: same immutable file and bounds-checked FST section.
                unsafe {
                    memmap2::MmapOptions::new()
                        .offset((offset + i * WINDOW) as u64)
                        .len(chunk.len())
                        .map(file)
                }
                .ok()
            });
            // SAFETY: CPU support checked above.
            crc = unsafe { extend_crc32c(crc, view.as_deref().unwrap_or(chunk)) };
        }
        if mask_crc32c(crc) == rd_u32(bytes, end) {
            return Ok(());
        }
        return Err(invalid("dictionary index checksum mismatch"));
    }
    raw.verify().map_err(|e| invalid(&e.to_string()))
}

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

impl Dictionary {
    /// Opens a dictionary or lexicon file. A panic from a malformed index is
    /// returned as an error instead of unwinding into the host process.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let file = File::open(path.as_ref())?;
        Self::from_file(file)
    }

    pub fn from_file(file: File) -> io::Result<Self> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Self::open_file_checked(file)
        }))
        .map_err(|_| invalid("dictionary panicked"))?
    }

    fn open_file_checked(file: File) -> io::Result<Self> {
        // SAFETY: the dictionary file is treated as read-only and must not be
        // modified while mapped; all offsets are bounds-checked below.
        let map = Arc::new(unsafe { Mmap::map(&file)? });
        if map.len() as u64 != file.metadata()?.len() {
            return Err(invalid("dictionary changed while opening"));
        }
        let b: &[u8] = &map;
        if b.len() < HEADER_LEN || (&b[..8] != MAGIC && &b[..8] != LEXICON_MAGIC) {
            return Err(invalid("not a sweet-ime dictionary"));
        }
        let lexicon = &b[..8] == LEXICON_MAGIC;
        let dim = rd_u32(b, 8) as usize;
        let unk_id = rd_u16(b, 12);
        if dim > usize::from(u16::MAX) + 1 || usize::from(unk_id) >= dim {
            return Err(invalid("invalid dictionary POS count or unknown POS id"));
        }
        let read_size = |at| {
            usize::try_from(rd_u64(b, at)).map_err(|_| invalid("dictionary section too large"))
        };
        let section_end = |start: usize, count: usize, width: usize| {
            count
                .checked_mul(width)
                .and_then(|len| start.checked_add(len))
                .filter(|&end| end <= b.len())
                .ok_or_else(|| invalid("truncated dictionary"))
        };
        let fst_off = read_size(16)?;
        let fst_len = read_size(24)?;
        let fst_end = section_end(fst_off, fst_len, 1)?;
        let ent_off = read_size(32)?;
        let ent_count = read_size(40)?;
        let ent_end = section_end(ent_off, ent_count, ENTRY_LEN)?;
        let str_off = read_size(48)?;
        let str_end = section_end(str_off, read_size(56)?, 1)?;
        let conn_off = read_size(64)?;
        let (class_off, class_end) = if lexicon {
            if conn_off != 0 {
                return Err(invalid("lexicon with a connection matrix"));
            }
            (str_end, str_end)
        } else {
            let class_off = section_end(conn_off, dim, dim * 2)?;
            (class_off, section_end(class_off, dim, 1)?)
        };
        let feat_off = read_size(72)?;
        if fst_off < HEADER_LEN
            || ent_off < fst_end
            || str_off < ent_end
            || (!lexicon && conn_off < str_end)
            || (feat_off != 0 && feat_off < class_end)
            || (lexicon && feat_off == 0)
        {
            return Err(invalid("overlapping dictionary sections"));
        }
        let fst_bytes = &b[fst_off..fst_end];
        validate_index_header(fst_bytes)?;
        // Verification touches the entire index. Use a temporary view so only
        // pages needed for lookups stay resident in each host process.
        // SAFETY: same read-only file and checked section as above.
        let validation = unsafe {
            memmap2::MmapOptions::new()
                .offset(fst_off as u64)
                .len(fst_len)
                .map(&file)
        }
        .ok();
        let checked = fst::Map::new(validation.as_deref().unwrap_or(fst_bytes))
            .map_err(|e| invalid(&e.to_string()))?;
        verify_index(&checked, (!lexicon).then_some((&file, fst_off)))?;
        if lexicon {
            // The CRC does not cover node addresses. Walk every key so a
            // crafted lexicon panics here (caught) instead of during a lookup
            // in the host process.
            let walked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut stream = checked.stream();
                let mut count = 0usize;
                while let Some((key, _)) = stream.next() {
                    count += 1;
                    if count > ent_count || key.len() > 4096 {
                        return false;
                    }
                }
                true
            }))
            .map_err(|_| invalid("invalid dictionary index"))?;
            if !walked {
                return Err(invalid("invalid dictionary index"));
            }
        }
        drop(validation);
        let fst = fst::Map::new(Bytes(map.clone(), fst_off, fst_len))
            .map_err(|e| invalid(&e.to_string()))?;
        let kana = if !lexicon
            && fst_off >= HEADER_LEN + 16
            && &b[HEADER_LEN..HEADER_LEN + 8] == PREFIX_MAGIC
        {
            let len = read_size(HEADER_LEN + 8)?;
            let start = HEADER_LEN + 16;
            if len < 36 || section_end(start, len, 1)? > fst_off {
                return Err(invalid("invalid kana index size"));
            }
            let bytes = &b[start..start + len];
            validate_index_header(bytes)?;
            let checked = fst::Map::new(bytes).map_err(|e| invalid(&e.to_string()))?;
            verify_index(&checked, Some((&file, start)))?;
            Some(
                fst::Map::new(Bytes(map.clone(), start, len))
                    .map_err(|e| invalid(&e.to_string()))?,
            )
        } else {
            None
        };
        let mut pos_meta = Vec::with_capacity(dim);
        let feat_offs: Box<[u32]> = if feat_off != 0 {
            let mut offs = Vec::with_capacity(dim + 1);
            let mut o = feat_off;
            for _ in 0..dim {
                let rel = u32::try_from(o - feat_off)
                    .map_err(|_| invalid("POS feature section too large"))?;
                offs.push(rel);
                let start = section_end(o, 2, 1)?;
                let n = rd_u16(b, o) as usize;
                let end = section_end(start, n, 1)?;
                let feat =
                    std::str::from_utf8(&b[start..end]).map_err(|_| invalid("bad POS feature"))?;
                pos_meta.push(classify_meta(feat));
                o = end;
            }
            let end_rel = u32::try_from(o - feat_off)
                .map_err(|_| invalid("POS feature section too large"))?;
            offs.push(end_rel);
            offs.into_boxed_slice()
        } else {
            for i in 0..dim {
                pos_meta.push(PosClass::from_u8(b[class_off + i]) as u16);
            }
            Box::new([])
        };
        Ok(Self {
            id: NEXT_DICT_ID.fetch_add(1, Ordering::Relaxed),
            map,
            fst,
            kana,
            dim,
            unk_id,
            ent_off,
            ent_count,
            str_off,
            str_end,
            conn_off,
            lexicon,
            pos_meta: pos_meta.into_boxed_slice(),
            feat_base: feat_off,
            feat_offs,
        })
    }

    /// The POS id whose id.def feature is exactly `feature`, if the
    /// dictionary records features.
    pub fn pos_id(&self, feature: &str) -> Option<u16> {
        if self.feat_offs.is_empty() {
            return None;
        }
        (0..self.dim)
            .find(|&i| self.feature(i as u16) == Some(feature))
            .map(|i| i as u16)
    }

    /// The id.def feature of a POS id, if the dictionary records features.
    #[inline]
    pub fn feature(&self, id: u16) -> Option<&str> {
        let i = usize::from(id);
        if i + 1 >= self.feat_offs.len() {
            return None;
        }
        let start = self.feat_base + self.feat_offs[i] as usize + 2;
        let end = self.feat_base + self.feat_offs[i + 1] as usize;
        std::str::from_utf8(&self.map[start..end]).ok()
    }

    pub fn pos_count(&self) -> usize {
        self.dim
    }

    /// Whether this is a lexicon (an external dictionary) rather than a
    /// system dictionary with a connection matrix.
    pub fn is_lexicon(&self) -> bool {
        self.lexicon
    }

    pub fn unknown_id(&self) -> u16 {
        self.unk_id
    }

    pub(crate) fn surface_at(&self, offset: u32, len: u16) -> &[u8] {
        let start = offset as usize;
        &self.map[self.str_off..self.str_end][start..start + len as usize]
    }

    pub fn entry_count(&self) -> usize {
        self.ent_count
    }

    /// Process-unique identity token for cache invalidation across dropped and
    /// reloaded dictionaries.
    #[inline]
    pub(crate) fn identity(&self) -> u64 {
        self.id
    }

    /// Connection cost between the right id of the previous word and the
    /// left id of the next word.
    #[inline]
    pub fn connection(&self, rid: u16, lid: u16) -> i32 {
        let (row, col) = (usize::from(rid), usize::from(lid));
        if self.lexicon || row >= self.dim || col >= self.dim {
            return 0;
        }
        // `open_file_checked` verified `conn_off + dim * dim * 2 <= map.len()`.
        let o = self.conn_off + (row * self.dim + col) * 2;
        self.map
            .get(o..o + 2)
            .map_or(0, |b| i16::from_le_bytes([b[0], b[1]]) as i32)
    }

    /// Contiguous connection-cost row for `rid` on little-endian platforms when
    /// properly aligned, enabling cache-friendly inner loops over `lid`.
    #[inline]
    pub(crate) fn connection_row_le(&self, rid: u16) -> Option<&[i16]> {
        #[cfg(target_endian = "little")]
        if !self.lexicon && usize::from(rid) < self.dim {
            // `open_file_checked` verified `conn_off + dim * dim * 2 <= map.len()`.
            let start = self.conn_off + usize::from(rid) * self.dim * 2;
            let len = self.dim * 2;
            let bytes = self.map.get(start..start + len)?;
            if (bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<i16>()) {
                // SAFETY: length is `self.dim * 2` bytes, pointer is aligned to `i16`,
                // and target endianness matches the little-endian dictionary layout.
                return Some(unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const i16, self.dim)
                });
            }
        }
        None
    }

    #[inline]
    pub(crate) fn pos_meta_bits(&self, id: u16) -> u16 {
        self.pos_meta.get(id as usize).copied().unwrap_or(0)
    }

    #[inline]
    pub fn pos_class(&self, id: u16) -> PosClass {
        self.pos_meta
            .get(id as usize)
            .map_or(PosClass::Content, |&m| {
                PosClass::from_u8((m & META_CLASS_MASK) as u8)
            })
    }

    #[inline]
    pub(crate) fn is_bos_auxiliary(&self, id: u16) -> bool {
        self.pos_meta
            .get(id as usize)
            .is_some_and(|&m| m & META_BOS_AUX != 0)
    }

    #[inline]
    pub(crate) fn is_known_non_noun(&self, id: u16) -> bool {
        self.pos_meta
            .get(id as usize)
            .is_some_and(|&m| m & META_NON_NOUN != 0)
    }

    fn entry_range(&self, packed: u64) -> Option<std::ops::Range<usize>> {
        let first = usize::try_from(packed >> 24).ok()?;
        let count = (packed & 0xff_ffff) as usize;
        let end = first.checked_add(count)?;
        (end <= self.ent_count).then_some(first..end)
    }

    fn entries(&self, packed: u64) -> impl Iterator<Item = Entry<'_>> {
        let b: &[u8] = &self.map;
        let str_bytes = &b[self.str_off..self.str_end];
        self.entry_range(packed)
            .into_iter()
            .flatten()
            .filter_map(move |i| {
                let o = self.ent_off + i * ENTRY_LEN;
                let lid = rd_u16(b, o);
                let rid = rd_u16(b, o + 2);
                if usize::from(lid) >= self.dim || usize::from(rid) >= self.dim {
                    return None;
                }
                let slen = rd_u16(b, o + 6) as usize;
                let soff = rd_u32(b, o + 8) as usize;
                let end = soff.checked_add(slen)?;
                // Validate each surface instead of trusting the whole table once:
                // a file changed while mapped must not yield an invalid `&str`,
                // and this stays O(surface) rather than O(table).
                let surface = std::str::from_utf8(str_bytes.get(soff..end)?).ok()?;
                Some(Entry {
                    lid,
                    rid,
                    cost: rd_u16(b, o + 4) as i16,
                    surface,
                })
            })
    }

    fn find_reading(&self, reading: &str) -> Option<u64> {
        let mut key = [0; PROBE];
        if !reading.is_empty()
            && reading.len() <= (PROBE - 1) * KANA_BYTES
            && let Some(map) = &self.kana
            && let Some(n) = kana_key(reading, &mut key)
        {
            return map.get(&key[..n]).and_then(unpack_short);
        }
        self.fst.get(reading)
    }

    /// All words whose reading is exactly `reading`.
    pub fn lookup(&self, reading: &str) -> Vec<Entry<'_>> {
        match self.find_reading(reading) {
            Some(v) => self.entries(v).collect(),
            None => Vec::new(),
        }
    }

    pub(crate) fn lookup_entries<'a>(
        &'a self,
        reading: &str,
    ) -> impl Iterator<Item = Entry<'a>> + use<'a> {
        self.find_reading(reading)
            .into_iter()
            .flat_map(|v| self.entries(v))
    }

    /// Calls `f(reading_len_bytes, lid, rid, cost)` for every word whose
    /// reading is a prefix of `text` and longer than `skip` bytes, without
    /// decoding surface strings. Returns how many bytes of `text` the search
    /// read: no reading starts with `text[..n + 1]`, if `n < text.len()`.
    pub(crate) fn common_prefix_costs_after(
        &self,
        text: &str,
        skip: usize,
        mut f: impl FnMut(usize, u16, u16, i16),
    ) -> usize {
        let b: &[u8] = &self.map;
        self.prefix_ranges(text, skip, |packed, len| {
            for idx in self.entry_range(packed).into_iter().flatten() {
                let o = self.ent_off + idx * ENTRY_LEN;
                let lid = rd_u16(b, o);
                let rid = rd_u16(b, o + 2);
                if usize::from(lid) < self.dim && usize::from(rid) < self.dim {
                    f(len, lid, rid, rd_u16(b, o + 4) as i16);
                }
            }
        })
    }

    /// Calls `f(reading_len_bytes, entry)` for every word whose reading is a
    /// prefix of `text`.
    pub fn common_prefix<'s>(&'s self, text: &str, mut f: impl FnMut(usize, Entry<'s>)) {
        self.prefix_ranges(text, 0, |packed, len| {
            for e in self.entries(packed) {
                f(len, e);
            }
        });
    }

    /// Words whose reading starts with `prefix` (for prediction), up to `limit`
    /// readings.
    pub fn predictive(&self, prefix: &str, limit: usize) -> Vec<(String, Entry<'_>)> {
        let mut entries = Vec::new();
        self.for_each_prediction(prefix, limit, |reading, entry| {
            entries.push((reading.to_owned(), entry));
        });
        entries
    }

    pub(crate) fn for_each_prediction<'s>(
        &'s self,
        prefix: &str,
        limit: usize,
        mut visit: impl FnMut(&str, Entry<'s>),
    ) {
        self.scan_predictions(prefix, false, limit, |reading, entry| {
            visit(reading, entry);
            true
        });
    }

    fn scan_predictions<'s>(
        &'s self,
        prefix: &str,
        strictly_longer: bool,
        limit: usize,
        mut visit: impl FnMut(&str, Entry<'s>) -> bool,
    ) {
        use fst::{IntoStreamer, Streamer};
        if limit == 0 {
            return;
        }
        let mut upper = Vec::with_capacity(prefix.len() + 1);
        upper.extend_from_slice(prefix.as_bytes());
        upper.push(0xff);
        let range = self.fst.range();
        let mut stream = if strictly_longer {
            range.gt(prefix).lt(upper).into_stream()
        } else {
            range.ge(prefix).lt(upper).into_stream()
        };
        let mut n = 0;
        while let Some((k, v)) = stream.next() {
            match std::str::from_utf8(k) {
                Ok(reading) => {
                    for e in self.entries(v) {
                        if !visit(reading, e) {
                            break;
                        }
                    }
                }
                Err(_) => {
                    let reading = String::from_utf8_lossy(k);
                    for e in self.entries(v) {
                        if !visit(&reading, e) {
                            break;
                        }
                    }
                }
            }
            n += 1;
            if n >= limit {
                break;
            }
        }
    }
}

// Bounded to single hiragana, keyed only by the immutable system dictionary.
// No composition or user dictionary data is retained.
type PackedEntry = [u8; ENTRY_LEN];
type KanaGroup = std::sync::OnceLock<Box<[PackedEntry]>>;

pub(crate) struct KanaIndex(Box<[KanaGroup]>);

impl Default for KanaIndex {
    fn default() -> Self {
        Self(
            (0..=('ゖ' as usize - 'ぁ' as usize))
                .map(|_| KanaGroup::new())
                .collect(),
        )
    }
}

impl KanaIndex {
    fn group(&self, c: char) -> Option<&KanaGroup> {
        self.0.get((c as usize).wrapping_sub('ぁ' as usize))
    }
}

// Same reading and left/right POS imply identical connection costs. Preserve
// dictionary order among winners, including the last spelling on a tie.
// Keep longer surfaces intact because they can produce counter variants.
fn compact_group(entries: &[PackedEntry], strings: &[u8]) -> Box<[PackedEntry]> {
    // Nonpositive costs can tie through saturation at i32::MIN.
    let preserve = |e: &PackedEntry| rd_u16(e, 6) >= 6 || rd_u16(e, 4) as i16 <= 0;
    let mut winners = std::collections::HashMap::with_capacity(entries.len());
    for (i, e) in entries.iter().enumerate() {
        let len = rd_u16(e, 6) as usize;
        if preserve(e) {
            continue;
        }
        if (rd_u32(e, 8) as usize)
            .checked_add(len)
            .is_none_or(|end| end > strings.len())
        {
            return entries.into();
        }
        let key = rd_u32(e, 0);
        let best = winners.entry(key).or_insert(i);
        if rd_u16(e, 4) as i16 <= rd_u16(&entries[*best], 4) as i16 {
            *best = i;
        }
    }
    entries
        .iter()
        .enumerate()
        .filter_map(|(i, e)| (preserve(e) || winners.get(&rd_u32(e, 0)) == Some(&i)).then_some(*e))
        .collect()
}

/// A dictionary entry whose surface is UTF-8 validated on demand.
#[derive(Clone, Copy)]
pub(crate) struct LazyEntry<'a> {
    pub lid: u16,
    pub rid: u16,
    pub cost: i16,
    pub surface_offset: u32,
    surface_bytes: &'a [u8],
}

impl<'a> LazyEntry<'a> {
    #[inline]
    pub fn surface(self) -> Option<&'a str> {
        std::str::from_utf8(self.surface_bytes).ok()
    }

    #[inline]
    pub fn surface_bytes(self) -> &'a [u8] {
        self.surface_bytes
    }

    #[inline]
    pub fn surface_len(self) -> usize {
        self.surface_bytes.len()
    }
}

/// Visits dictionary words whose reading is a prefix of `text` without
/// touching or UTF-8 validating surface strings unless the caller inspects
/// `entry.surface()`.
impl Dictionary {
    pub(crate) fn common_prefix_lazy<'s>(
        &'s self,
        text: &str,
        f: impl FnMut(usize, LazyEntry<'s>),
    ) {
        self.common_prefix_indexed(text, None, f)
    }

    pub(crate) fn common_prefix_indexed<'s>(
        &'s self,
        text: &str,
        index: Option<&KanaIndex>,
        f: impl FnMut(usize, LazyEntry<'s>),
    ) {
        let _ = self.common_prefix_indexed_after(text, 0, index, f);
    }

    /// Like [`Dictionary::common_prefix_indexed`], emitting only words whose
    /// reading is strictly longer than `skip` bytes. Returns how many bytes of
    /// `text` the FST search read: no dictionary reading starts with
    /// `text[..n + 1]` if `n < text.len()`.
    pub(crate) fn common_prefix_indexed_after<'s>(
        &'s self,
        text: &str,
        skip: usize,
        index: Option<&KanaIndex>,
        mut f: impl FnMut(usize, LazyEntry<'s>),
    ) -> usize {
        let b: &'s [u8] = &self.map;
        let str_bytes = &b[self.str_off..self.str_end];
        let emit = |packed: u64, len: usize| {
            if let Some(range) = self.entry_range(packed) {
                // The entry section and range were checked at load and
                // lookup. Slice once for all homophones of this reading.
                let start = self.ent_off + range.start * ENTRY_LEN;
                let entries_end = self.ent_off + range.end * ENTRY_LEN;
                let (entries, _) = b[start..entries_end].as_chunks::<ENTRY_LEN>();
                let entries = if len == 3
                    && (4..=512).contains(&entries.len())
                    && let Some(group) =
                        index.and_then(|idx| idx.group(text.chars().next().unwrap()))
                {
                    group
                        .get_or_init(|| compact_group(entries, str_bytes))
                        .as_ref()
                } else {
                    entries
                };
                for entry in entries {
                    let lid = rd_u16(entry, 0);
                    let rid = rd_u16(entry, 2);
                    if usize::from(lid) >= self.dim || usize::from(rid) >= self.dim {
                        continue;
                    }
                    let slen = rd_u16(entry, 6) as usize;
                    let soff = rd_u32(entry, 8) as usize;
                    let Some(end) = soff.checked_add(slen) else {
                        continue;
                    };
                    let Some(surface_bytes) = str_bytes.get(soff..end) else {
                        continue;
                    };
                    f(
                        len,
                        LazyEntry {
                            lid,
                            rid,
                            cost: rd_u16(entry, 4) as i16,
                            surface_offset: soff as u32,
                            surface_bytes,
                        },
                    );
                }
            }
        };
        self.prefix_ranges(text, skip, emit)
    }

    // Return the first byte at which an incremental search can stop.
    #[inline]
    fn prefix_ranges(&self, text: &str, skip: usize, mut emit: impl FnMut(u64, usize)) -> usize {
        let mut skip = skip;
        let mut key = [0; PROBE];
        if skip < PROBE * KANA_BYTES
            && let Some(map) = &self.kana
            && let Some(n) = kana_key(text, &mut key)
        {
            let fst = map.as_fst();
            let mut node = fst.root();
            let mut out = Output::zero();
            let mut mask = 0;
            for (i, &byte) in key[..n.min(PROBE - 1)].iter().enumerate() {
                let Some(ti) = node.find_input(byte) else {
                    // The short index omits mixed readings like あA. A
                    // later keystroke could still complete such a key.
                    return text.len().min(PROBE * KANA_BYTES - 1);
                };
                let len = (i + 1) * KANA_BYTES;
                let t = node.transition(ti);
                out = out.cat(t.out);
                node = fst.node(t.addr);
                if node.is_final() {
                    let value = out.cat(node.final_output()).value();
                    mask = value as u32;
                    if len > skip
                        && let Some(packed) = unpack_short(value)
                    {
                        emit(packed, len);
                    }
                }
            }
            if n < PROBE {
                return text.len();
            }
            if mask & (1 << (key[3] % 32)) == 0 {
                return PROBE * KANA_BYTES - 1;
            }
            skip = skip.max((PROBE - 1) * KANA_BYTES);
        }
        let fst = self.fst.as_fst();
        let mut node = fst.root();
        let mut out = Output::zero();
        let text_bytes = text.as_bytes();
        for (i, &byte) in text_bytes.iter().enumerate() {
            let Some(ti) = node.find_input(byte) else {
                return i;
            };
            let t = node.transition(ti);
            out = out.cat(t.out);
            node = fst.node(t.addr);
            if node.is_final()
                && i + 1 > skip
                && text_bytes
                    .get(i + 1)
                    .is_none_or(|&next| (next & 0xc0) != 0x80)
            {
                let packed = out.cat(node.final_output()).value();
                let len = i + 1;
                emit(packed, len);
            }
        }
        text_bytes.len()
    }
}

/// Visits dictionary words strictly longer than `prefix` (up to `limit`
/// distinct readings), deferring surface UTF-8 validation until needed.
/// `visit` receives `(extra_chars, entry)`; returning `false` skips remaining
/// (higher-cost) homophones of the current reading.
impl Dictionary {
    pub(crate) fn for_each_completion_lazy<'s>(
        &'s self,
        prefix: &str,
        limit: usize,
        mut visit: impl FnMut(usize, LazyEntry<'s>) -> bool,
    ) {
        use fst::{IntoStreamer, Streamer};
        if limit == 0 {
            return;
        }
        let mut upper = Vec::with_capacity(prefix.len() + 1);
        upper.extend_from_slice(prefix.as_bytes());
        upper.push(0xff);
        let mut stream = self.fst.range().gt(prefix).lt(upper).into_stream();
        let b: &'s [u8] = &self.map;
        let str_bytes = &b[self.str_off..self.str_end];
        let mut n = 0;
        while let Some((k, v)) = stream.next() {
            // Dictionary keys are valid UTF-8; counting non-continuation bytes
            // matches `chars().count()` without re-validating every key.
            let extra_chars = k.get(prefix.len()..).map_or(0, |tail| {
                tail.iter().filter(|&&byte| (byte & 0xc0) != 0x80).count()
            });
            if let Some(range) = self.entry_range(v) {
                for i in range {
                    let o = self.ent_off + i * ENTRY_LEN;
                    let lid = rd_u16(b, o);
                    let rid = rd_u16(b, o + 2);
                    if usize::from(lid) >= self.dim || usize::from(rid) >= self.dim {
                        continue;
                    }
                    let slen = rd_u16(b, o + 6) as usize;
                    let soff = rd_u32(b, o + 8) as usize;
                    let Some(end) = soff.checked_add(slen) else {
                        continue;
                    };
                    let Some(surface_bytes) = str_bytes.get(soff..end) else {
                        continue;
                    };
                    let entry = LazyEntry {
                        lid,
                        rid,
                        cost: rd_u16(b, o + 4) as i16,
                        surface_offset: soff as u32,
                        surface_bytes,
                    };
                    if !visit(extra_chars, entry) {
                        break;
                    }
                }
            }
            n += 1;
            if n >= limit {
                break;
            }
        }
    }
}

/// Builds a lexicon (an external dictionary): entries whose `lid` and `rid`
/// index `pos_features`, without a connection matrix.
pub fn build_lexicon(
    out: &mut impl Write,
    entries: Vec<SourceEntry>,
    pos_features: &[String],
) -> io::Result<()> {
    if pos_features.is_empty() || pos_features.len() > usize::from(u16::MAX) {
        return Err(invalid("invalid lexicon POS count"));
    }
    write_dictionary(out, LEXICON_MAGIC, entries, pos_features, None)
}

/// Builds a dictionary file.
///
/// `pos_features[id]` is the id.def feature string; `matrix` is row-major
/// `[rid * dim + lid]`.
pub fn build(
    out: &mut impl Write,
    entries: Vec<SourceEntry>,
    pos_features: &[String],
    matrix: &[i16],
) -> io::Result<()> {
    let dim = pos_features.len();
    let Some(matrix_expected) = dim.checked_mul(dim) else {
        return Err(invalid("matrix size does not match POS count"));
    };
    if matrix.len() != matrix_expected {
        return Err(invalid("matrix size does not match POS count"));
    }
    write_dictionary(out, MAGIC, entries, pos_features, Some(matrix))
}

fn write_dictionary(
    out: &mut impl Write,
    magic: &[u8; 8],
    mut entries: Vec<SourceEntry>,
    pos_features: &[String],
    matrix: Option<&[i16]>,
) -> io::Result<()> {
    let dim = pos_features.len();
    let dim_u32 = u32::try_from(dim).map_err(|_| invalid("too many POS features"))?;
    let unk_pos = pos_features
        .iter()
        .position(|f| f.starts_with("名詞,一般,"))
        .unwrap_or(0);
    let unk_id = u16::try_from(unk_pos).map_err(|_| invalid("unknown POS id out of range"))?;

    entries.sort_by(|a, b| {
        a.reading
            .as_bytes()
            .cmp(b.reading.as_bytes())
            .then(a.cost.cmp(&b.cost))
    });
    entries.dedup_by(|a, b| {
        a.reading == b.reading && a.surface == b.surface && a.lid == b.lid && a.rid == b.rid
    });

    let mut strings: Vec<u8> = Vec::new();
    let mut string_ids: std::collections::HashMap<&str, u32> = Default::default();
    let mut ent_bytes: Vec<u8> = Vec::with_capacity(entries.len() * ENTRY_LEN);
    let mut builder = fst::MapBuilder::memory();

    // Lay short readings out together. A common-prefix search probes
    // these groups at nearly every character. Keep the FST keys sorted
    // and preserve the original tie order within every reading.
    let bucket = |e: &SourceEntry| match e.reading.len() {
        0..=3 => 0,
        4..=6 => 1,
        7..=9 => 2,
        _ => 3,
    };
    let mut next = [0; 4];
    for (class, offset) in next.iter_mut().enumerate() {
        *offset = ent_bytes.len() / ENTRY_LEN;
        for e in entries.iter().filter(|e| bucket(e) == class) {
            let off = if let Some(&existing) = string_ids.get(e.surface.as_str()) {
                existing
            } else {
                let o = u32::try_from(strings.len())
                    .map_err(|_| invalid("dictionary strings too large"))?;
                strings.extend_from_slice(e.surface.as_bytes());
                string_ids.insert(e.surface.as_str(), o);
                o
            };
            let surf_len = u16::try_from(e.surface.len())
                .map_err(|_| invalid("dictionary surface too long"))?;
            ent_bytes.extend_from_slice(&e.lid.to_le_bytes());
            ent_bytes.extend_from_slice(&e.rid.to_le_bytes());
            ent_bytes.extend_from_slice(&e.cost.to_le_bytes());
            ent_bytes.extend_from_slice(&surf_len.to_le_bytes());
            ent_bytes.extend_from_slice(&off.to_le_bytes());
        }
    }
    let mut kana_builder = matrix.is_some().then(fst::MapBuilder::memory);
    let mut last_probe: Option<([u8; 3], usize, u64)> = None;
    for group in entries.chunk_by(|a, b| a.reading == b.reading) {
        let count = group.len();
        if count > 0xff_ffff {
            return Err(invalid("too many homophones"));
        }
        let first = &mut next[bucket(&group[0])];
        builder
            .insert(
                group[0].reading.as_bytes(),
                ((*first as u64) << 24) | count as u64,
            )
            .map_err(|e| invalid(&e.to_string()))?;
        let mut key = [0; PROBE];
        if let Some(kana) = &mut kana_builder
            && let Some(n) = kana_key(&group[0].reading, &mut key)
            && n > 0
        {
            let len = n.min(3);
            let prefix = [key[0], key[1], key[2]];
            let item = if n == PROBE {
                1u64 << (key[3] % 32)
            } else if count >= COUNT_LIMIT || *first >= 1 << (32 - COUNT_BITS) {
                0
            } else {
                (((*first as u64) << COUNT_BITS) | count as u64) << 32
            };
            if n != PROBE && item == 0 {
                // Omit the optional index when a range cannot fit in 32 bits.
                kana_builder = None;
            } else if let Some((old, old_len, value)) = last_probe.as_mut() {
                if *old == prefix && *old_len == len {
                    *value |= item;
                } else {
                    kana.insert(&old[..*old_len], *value)
                        .map_err(|e| invalid(&e.to_string()))?;
                    last_probe = Some((prefix, len, item));
                }
            } else {
                last_probe = Some((prefix, len, item));
            }
        }
        *first += count;
    }
    if let (Some(builder), Some((key, len, value))) = (&mut kana_builder, last_probe) {
        builder
            .insert(&key[..len], value)
            .map_err(|e| invalid(&e.to_string()))?;
    }
    let entry_count = entries.len();
    drop(string_ids);
    drop(entries);
    let fst_bytes = builder.into_inner().map_err(|e| invalid(&e.to_string()))?;

    let align = |x: usize| (x + 7) & !7;
    let kana = kana_builder
        .map(|b| b.into_inner())
        .transpose()
        .map_err(|e| invalid(&e.to_string()))?;
    let fst_off = HEADER_LEN + kana.as_ref().map_or(0, |v| 16 + align(v.len()));
    let ent_off = align(fst_off + fst_bytes.len());
    let str_off = align(ent_off + ent_bytes.len());
    let conn_off = align(str_off + strings.len());

    let feat_off = conn_off + matrix.map_or(0, |m| m.len() * 2 + dim);
    let mut header = Vec::with_capacity(HEADER_LEN);
    header.extend_from_slice(magic);
    header.extend_from_slice(&dim_u32.to_le_bytes());
    header.extend_from_slice(&unk_id.to_le_bytes());
    header.extend_from_slice(&0u16.to_le_bytes());
    for v in [
        fst_off,
        fst_bytes.len(),
        ent_off,
        entry_count,
        str_off,
        strings.len(),
        if matrix.is_some() { conn_off } else { 0 },
        feat_off,
    ] {
        header.extend_from_slice(&(v as u64).to_le_bytes());
    }
    debug_assert_eq!(header.len(), HEADER_LEN);
    // Validate all feature lengths before writing any part of the file.
    let mut features = Vec::new();
    for f in pos_features {
        let flen = u16::try_from(f.len()).map_err(|_| invalid("POS feature string too long"))?;
        features.extend_from_slice(&flen.to_le_bytes());
        features.extend_from_slice(f.as_bytes());
    }

    // Stream aligned sections without allocating another dictionary-sized buffer.
    let mut writer = io::BufWriter::new(out);
    writer.write_all(&header)?;
    if let Some(kana) = kana {
        writer.write_all(PREFIX_MAGIC)?;
        writer.write_all(&(kana.len() as u64).to_le_bytes())?;
        writer.write_all(&kana)?;
        writer.write_all(&[0; 7][..align(kana.len()) - kana.len()])?;
    }
    for section in [fst_bytes, ent_bytes, strings] {
        writer.write_all(&section)?;
        writer.write_all(&[0; 7][..align(section.len()) - section.len()])?;
    }
    if let Some(matrix) = matrix {
        for cost in matrix {
            writer.write_all(&cost.to_le_bytes())?;
        }
        for f in pos_features {
            writer.write_all(&[PosClass::classify(f) as u8])?;
        }
    }
    writer.write_all(&features)?;
    writer.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kana_index_matches_full_prefixes_and_mixed_readings() {
        let keys = [
            "あ",
            "あい",
            "あいう",
            "あいうぁ",
            "あいうちょう",
            "あいうえお",
            "あいうー",
            "あいうA",
            "かきくけ",
            "かきくこ",
            "こA",
            "てーぶる",
            "x",
            "あ🙂",
        ];
        let entries = keys
            .iter()
            .enumerate()
            .map(|(i, &reading)| SourceEntry {
                reading: reading.into(),
                lid: 0,
                rid: 0,
                cost: i as i16,
                surface: reading.into(),
            })
            .collect();
        let mut bytes = Vec::new();
        build(&mut bytes, entries, &["名詞,一般,*,*,*,*,*".into()], &[0]).unwrap();
        let path = std::env::temp_dir().join(format!("sweet-ime-kana-{}.dict", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let mut dict = Dictionary::open(&path).unwrap();
        let kana = dict.kana.take().unwrap();
        let results = |d: &Dictionary, text: &str, skip| {
            let mut rows = Vec::new();
            let stop =
                d.common_prefix_indexed_after(text, skip, None, |n, e| rows.push((n, e.cost)));
            if stop < text.len() {
                assert!(
                    !keys
                        .iter()
                        .any(|k| k.as_bytes().starts_with(&text.as_bytes()[..=stop]))
                );
            }
            let mut costs = Vec::new();
            d.common_prefix_costs_after(text, skip, |n, _, _, cost| costs.push((n, cost)));
            assert_eq!(rows, costs);
            (
                rows,
                d.lookup(text)
                    .into_iter()
                    .map(|e| e.cost)
                    .collect::<Vec<_>>(),
            )
        };
        let mut probes = keys.to_vec();
        // ぁ and ち share a mask bit. A false positive must go through
        // the complete FST, and a continuation alone is not an entry.
        probes.extend(["あいうち", "あいうそ", "かきく", "こ", "あいA", ""]);
        let all = |d: &Dictionary| {
            probes
                .iter()
                .flat_map(|text| (0..=text.len()).map(move |skip| results(d, text, skip)))
                .collect::<Vec<_>>()
        };
        let reference = all(&dict);
        dict.kana = Some(kana);
        assert_eq!(all(&dict), reference);
        drop(dict);
        bytes[HEADER_LEN + 16 + 16] ^= 1;
        std::fs::write(&path, &bytes).unwrap();
        assert!(Dictionary::open(&path).is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn length_grouped_entries_keep_lookup_and_prediction_order() {
        let rows = [
            ("あ", "亜"),
            ("あ", "阿"),
            ("あいうえ", "長"),
            ("いう", "言う"),
            ("いうえ", "中"),
            ("いうえお", "長"),
            ("お", "尾"),
        ];
        let entries = rows
            .iter()
            .map(|&(reading, surface)| SourceEntry {
                reading: reading.into(),
                lid: 0,
                rid: 0,
                cost: 10,
                surface: surface.into(),
            })
            .collect();
        let mut bytes = Vec::new();
        build(&mut bytes, entries, &["名詞,一般,*,*,*,*,*".into()], &[0]).unwrap();
        let path =
            std::env::temp_dir().join(format!("sweet-ime-groups-{}.dict", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let dict = Dictionary::open(&path).unwrap();
        let mut seen = Vec::new();
        for text in ["あいうえ", "いうえお", "お"] {
            dict.common_prefix_lazy(text, |n, e| {
                assert_eq!(
                    dict.surface_at(e.surface_offset, e.surface_len() as u16),
                    e.surface_bytes()
                );
                seen.push((&text[..n], e.surface().unwrap()));
            });
        }
        assert_eq!(seen, rows);
        let predicted = dict.predictive("い", 3);
        assert_eq!(
            predicted
                .iter()
                .map(|(r, e)| (r.as_str(), e.surface))
                .collect::<Vec<_>>(),
            rows[3..6]
        );
        drop(dict);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn compact_group_keeps_tie_order_and_special_surfaces() {
        let entry = |lid: u16, rid: u16, cost: i16, len: u16, off: u32| {
            let mut e = [0; ENTRY_LEN];
            e[..2].copy_from_slice(&lid.to_le_bytes());
            e[2..4].copy_from_slice(&rid.to_le_bytes());
            e[4..6].copy_from_slice(&cost.to_le_bytes());
            e[6..8].copy_from_slice(&len.to_le_bytes());
            e[8..].copy_from_slice(&off.to_le_bytes());
            e
        };
        let all = [
            entry(1, 2, 30, 3, 0),
            entry(1, 2, 10, 3, 1),
            entry(1, 3, 10, 3, 2),
            entry(1, 2, 10, 3, 3),
            entry(1, 2, 50, 6, 4),
            entry(3, 2, 10, 3, 5),
        ];
        assert_eq!(&*compact_group(&all, &[0; 10]), &all[2..]);
        assert_eq!(&*compact_group(&all, &[0; 3]), &all);
    }

    #[test]
    fn index_verification_matches_fst_for_large_and_damaged_maps() {
        let mut builder = fst::MapBuilder::memory();
        for i in 0..4096u64 {
            builder.insert(i.to_be_bytes(), i * i).unwrap();
        }
        let mut bytes = builder.into_inner().unwrap();
        assert!(bytes.len() > 6144);
        for offset in [17, 1024, 2048, 3072, bytes.len() - 1] {
            for _ in 0..2 {
                let map = fst::Map::new(bytes.as_slice()).unwrap();
                assert_eq!(
                    verify_index(&map, None).is_ok(),
                    map.as_fst().verify().is_ok()
                );
                bytes[offset] ^= 1;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn crc_state_continues_across_unaligned_windows() {
        if !is_x86_feature_detected!("sse4.2") {
            return;
        }
        let data: Vec<u8> = (0..19237).map(|i| (i * 13) as u8).collect();
        // SAFETY: CPU support checked above.
        unsafe {
            let whole = extend_crc32c(u32::MAX, &data);
            for split in [0, 5, 3072, 6147, data.len()] {
                let crc = extend_crc32c(u32::MAX, &data[..split]);
                assert_eq!(extend_crc32c(crc, &data[split..]), whole);
            }
        }
    }

    #[test]
    fn rejects_an_old_dictionary_index_version() {
        let mut bytes = Vec::new();
        build_lexicon(
            &mut bytes,
            vec![SourceEntry {
                reading: "あ".into(),
                lid: 0,
                rid: 0,
                cost: 0,
                surface: "亜".into(),
            }],
            &["名詞,一般,*,*,*,*,*".into()],
        )
        .unwrap();
        // The FST starts at HEADER_LEN and its first u64 is the version.
        bytes[HEADER_LEN] = 2;

        let path =
            std::env::temp_dir().join(format!("sweet-ime-old-fst-{}.dict", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let error = match Dictionary::open(&path) {
            Ok(_) => panic!("an old dictionary index version was accepted"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("old dictionary index version"));
        let _ = std::fs::remove_file(&path);
    }
}
