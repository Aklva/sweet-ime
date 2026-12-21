//! GPT-2 byte-level BPE tokenizer (vocab.json + merges.txt).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::io;
use std::path::Path;

const MISSING_ID: u32 = u32::MAX;

/// Fast non-cryptographic hasher for internal `(u32, u32)` BPE merge keys.
#[derive(Default)]
pub(crate) struct PairHasher(u64);

impl Hasher for PairHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517cc1b727220a95);
        }
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

pub(crate) type PairMap<K, V> = HashMap<K, V, BuildHasherDefault<PairHasher>>;

#[inline]
fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = PairHasher::default();
    h.write(bytes);
    h.finish()
}

pub struct Tokenizer {
    decoder_bytes: Box<[u8]>,
    decoder_offs: Box<[u32]>,
    /// Merge table keyed by `(left_id, right_id) -> (rank, merged_id)`.
    merges: PairMap<(u32, u32), (u32, u32)>,
    /// Flat open-addressed table of verified single-token pieces, storing token IDs
    /// that index directly into `decoder_bytes` via `decoder_offs` (zero heap
    /// allocations per piece).
    piece_table: Box<[u32]>,
    piece_mask: usize,
    byte_to_id: [u32; 256],
    pub bos: u32,
    pub eos: u32,
}

fn bytes_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = (b'!' as u32..=b'~' as u32)
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut table = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs) {
        table[*b as usize] = char::from_u32(c).unwrap();
    }
    table
}

#[derive(PartialEq, Clone, Copy)]
enum Class {
    Letter,
    Number,
    Space,
    Other,
}

fn class(c: char) -> Class {
    if c.is_whitespace() {
        Class::Space
    } else if c.is_alphabetic() {
        Class::Letter
    } else if c.is_numeric() {
        Class::Number
    } else {
        Class::Other
    }
}

/// GPT-2 pre-tokenization, equivalent to
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
pub fn pre_tokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    for_each_piece(text, |piece| out.push(piece));
    out
}

fn for_each_piece<'a>(mut text: &'a str, mut emit: impl FnMut(&'a str)) {
    while !text.is_empty() {
        let mut chars = text.char_indices().peekable();
        let (_, first) = chars.next().expect("non-empty token input");
        if first == '\''
            && let Some(contraction) = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
                .into_iter()
                .find(|&prefix| text.starts_with(prefix))
        {
            emit(&text[..contraction.len()]);
            text = &text[contraction.len()..];
            continue;
        }
        let mut group = class(first);
        if first == ' '
            && let Some(&(_, following)) = chars.peek()
        {
            group = class(following);
        }
        let mut end = text.len();
        let mut last = 0;
        for (offset, ch) in chars {
            if class(ch) != group {
                // Reserve the final whitespace before a non-space group.
                end = if group == Class::Space && last > 0 {
                    last
                } else {
                    offset
                };
                break;
            }
            last = offset;
        }
        emit(&text[..end]);
        text = &text[end..];
    }
}

const MAX_VOCAB_SIZE: usize = 200_000;

impl Tokenizer {
    pub fn load(dir: impl AsRef<Path>) -> io::Result<Self> {
        let dir = dir.as_ref();
        Self::from_strings(
            &std::fs::read_to_string(dir.join("vocab.json"))?,
            &std::fs::read_to_string(dir.join("merges.txt"))?,
        )
    }

    pub fn from_strings(vocab_json: &str, merges_text: &str) -> io::Result<Self> {
        Self::from_strings_with_limit(vocab_json, merges_text, MAX_VOCAB_SIZE)
    }

    pub(crate) fn from_strings_with_limit(
        vocab_json: &str,
        merges_text: &str,
        limit: usize,
    ) -> io::Result<Self> {
        let limit = limit.min(MAX_VOCAB_SIZE);
        let vocab: HashMap<String, u32> = serde_json::from_str(vocab_json)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let decoder_len = vocab.values().try_fold(0usize, |max_len, &id| {
            if id == MISSING_ID {
                return None;
            }
            Some(max_len.max((id as usize).checked_add(1)?))
        });
        let bos = *vocab.get("<s>").unwrap_or(&1);
        let eos = *vocab.get("</s>").unwrap_or(&2);
        let decoder_len = decoder_len
            .filter(|&len| len <= limit && (bos as usize) < limit && (eos as usize) < limit)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "token ID out of range"))?;
        let merge_cap = merges_text.bytes().filter(|&b| b == b'\n').count() + 1;
        let mut merges = PairMap::with_capacity_and_hasher(merge_cap, Default::default());
        let mut merged_buf = String::new();
        for (r, line) in merges_text
            .lines()
            .filter(|l| !l.starts_with("#version"))
            .enumerate()
        {
            if let Some((a, b)) = line.split_once(' ')
                && let (Some(&la), Some(&rb)) = (vocab.get(a), vocab.get(b))
            {
                merged_buf.clear();
                merged_buf.push_str(a);
                merged_buf.push_str(b);
                if let Some(&merged_id) = vocab.get(&merged_buf) {
                    merges.insert((la, rb), (r as u32, merged_id));
                }
            }
        }
        let byte_to_char = bytes_to_unicode();
        let mut byte_to_id = [MISSING_ID; 256];
        let mut ch_buf = [0u8; 4];
        for (b, &ch) in byte_to_char.iter().enumerate() {
            let s = ch.encode_utf8(&mut ch_buf);
            if let Some(&id) = vocab.get(s) {
                byte_to_id[b] = id;
            }
        }
        let mut char_to_byte = [0u8; 512];
        let mut char_has_byte = [false; 512];
        for (b, &c) in byte_to_char.iter().enumerate() {
            let code = c as usize;
            if code < char_to_byte.len() {
                char_to_byte[code] = b as u8;
                char_has_byte[code] = true;
            }
        }
        let mut raw_tokens: Vec<Option<&str>> = Vec::new();
        raw_tokens
            .try_reserve_exact(decoder_len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "vocab too large"))?;
        raw_tokens.resize(decoder_len, None);
        for (k, &v) in &vocab {
            raw_tokens[v as usize] = Some(k.as_str());
        }
        let mut decoder_bytes = Vec::with_capacity(decoder_len * 4);
        let mut decoder_offs = Vec::with_capacity(decoder_len + 1);
        for entry in &raw_tokens {
            let off = u32::try_from(decoder_bytes.len())
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "vocab bytes overflow"))?;
            decoder_offs.push(off);
            if let Some(tok) = entry {
                for c in tok.chars() {
                    let code = c as usize;
                    if code < char_has_byte.len() && char_has_byte[code] {
                        decoder_bytes.push(char_to_byte[code]);
                    }
                }
            }
        }
        let end_off = u32::try_from(decoder_bytes.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "vocab bytes overflow"))?;
        decoder_offs.push(end_off);
        let table_len = (decoder_len * 2).max(16).next_power_of_two();
        let mut tok = Self {
            decoder_bytes: decoder_bytes.into_boxed_slice(),
            decoder_offs: decoder_offs.into_boxed_slice(),
            merges,
            piece_table: vec![MISSING_ID; table_len].into_boxed_slice(),
            piece_mask: table_len - 1,
            byte_to_id,
            bos,
            eos,
        };
        let mut parts = Vec::with_capacity(32);
        let mut check = Vec::with_capacity(8);
        for id in 0..decoder_len {
            let s = tok.decoder_offs[id] as usize;
            let e = tok.decoder_offs[id + 1] as usize;
            let bytes = &tok.decoder_bytes[s..e];
            if bytes.len() >= 2 && bytes.len() <= 24 {
                check.clear();
                tok.bpe_bytes_slow(bytes, &mut parts, &mut check);
                if check.as_slice() == [id as u32] {
                    let mut slot = (hash_bytes(bytes) as usize) & tok.piece_mask;
                    while tok.piece_table[slot] != MISSING_ID {
                        slot = (slot + 1) & tok.piece_mask;
                    }
                    tok.piece_table[slot] = id as u32;
                }
            }
        }
        Ok(tok)
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder_offs.len().saturating_sub(1)
    }

    fn bpe_bytes_slow(&self, bytes: &[u8], parts: &mut Vec<u32>, out: &mut Vec<u32>) {
        parts.clear();
        parts.extend(bytes.iter().map(|&b| self.byte_to_id[b as usize]));
        let n = parts.len();
        if n <= 1 {
            out.extend(
                parts
                    .iter()
                    .map(|&id| if id == MISSING_ID { 0 } else { id }),
            );
            return;
        }
        // Intrusive doubly-linked list + cached adjacent pair ranks: each merge
        // updates at most two neighbor pairs instead of rescanning the whole
        // piece in O(L) HashMap lookups and shifting the Vec. Use stack
        // storage for typical pieces (<= 64 bytes) to avoid heap allocations.
        const STACK_CAP: usize = 64;
        const NONE: u32 = u32::MAX;
        let mut stack_prev = [NONE; STACK_CAP];
        let mut stack_next = [NONE; STACK_CAP];
        let mut stack_pairs = [(u32::MAX, 0u32); STACK_CAP];
        let mut heap_prev = Vec::new();
        let mut heap_next = Vec::new();
        let mut heap_pairs = Vec::new();
        let (prev, next, pairs): (&mut [u32], &mut [u32], &mut [(u32, u32)]) = if n <= STACK_CAP {
            (
                &mut stack_prev[..n],
                &mut stack_next[..n],
                &mut stack_pairs[..n],
            )
        } else {
            heap_prev.resize(n, NONE);
            heap_next.resize(n, NONE);
            heap_pairs.resize(n, (u32::MAX, 0));
            (&mut heap_prev, &mut heap_next, &mut heap_pairs)
        };
        let lookup = |l: u32, r: u32| -> (u32, u32) {
            if l == MISSING_ID || r == MISSING_ID {
                return (u32::MAX, 0);
            }
            self.merges.get(&(l, r)).copied().unwrap_or((u32::MAX, 0))
        };
        for i in 0..n {
            prev[i] = if i == 0 { NONE } else { (i - 1) as u32 };
            next[i] = if i + 1 < n { (i + 1) as u32 } else { NONE };
        }
        for i in 0..n - 1 {
            pairs[i] = lookup(parts[i], parts[i + 1]);
        }
        pairs[n - 1] = (u32::MAX, 0);
        loop {
            let mut best_rank = u32::MAX;
            let mut best_idx = NONE;
            let mut best_merged = 0u32;
            let mut cur = 0u32;
            while cur != NONE {
                let ci = cur as usize;
                let (rank, merged) = pairs[ci];
                if rank < best_rank {
                    best_rank = rank;
                    best_idx = cur;
                    best_merged = merged;
                }
                cur = next[ci];
            }
            if best_rank == u32::MAX {
                break;
            }
            let bi = best_idx as usize;
            let r_idx = next[bi] as usize;
            let rr_idx = next[r_idx];
            parts[bi] = best_merged;
            next[bi] = rr_idx;
            if rr_idx != NONE {
                prev[rr_idx as usize] = best_idx;
                pairs[bi] = lookup(best_merged, parts[rr_idx as usize]);
            } else {
                pairs[bi] = (u32::MAX, 0);
            }
            let l_idx = prev[bi];
            if l_idx != NONE {
                pairs[l_idx as usize] = lookup(parts[l_idx as usize], best_merged);
            }
        }
        let mut cur = 0u32;
        while cur != NONE {
            let ci = cur as usize;
            let id = parts[ci];
            out.push(if id == MISSING_ID { 0 } else { id });
            cur = next[ci];
        }
    }

    #[inline]
    fn lookup_piece(&self, bytes: &[u8]) -> Option<u32> {
        let mut slot = (hash_bytes(bytes) as usize) & self.piece_mask;
        loop {
            let id = self.piece_table[slot];
            if id == MISSING_ID {
                return None;
            }
            let s = self.decoder_offs[id as usize] as usize;
            let e = self.decoder_offs[id as usize + 1] as usize;
            if &self.decoder_bytes[s..e] == bytes {
                return Some(id);
            }
            slot = (slot + 1) & self.piece_mask;
        }
    }

    #[inline]
    fn bpe_bytes(&self, bytes: &[u8], parts: &mut Vec<u32>, out: &mut Vec<u32>) {
        if bytes.len() == 1 {
            let id = self.byte_to_id[bytes[0] as usize];
            out.push(if id == MISSING_ID { 0 } else { id });
            return;
        }
        if bytes.len() <= 24
            && let Some(id) = self.lookup_piece(bytes)
        {
            out.push(id);
            return;
        }
        self.bpe_bytes_slow(bytes, parts, out);
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        let mut parts = Vec::new();
        self.encode_into(text, &mut out, &mut parts);
        out
    }

    pub(crate) fn encode_into(&self, text: &str, out: &mut Vec<u32>, parts: &mut Vec<u32>) {
        for_each_piece(text, |piece| {
            self.bpe_bytes(piece.as_bytes(), parts, out);
        });
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        let max_id = self.vocab_size();
        for &id in ids {
            let idx = id as usize;
            if idx < max_id {
                let s = self.decoder_offs[idx] as usize;
                let e = self.decoder_offs[idx + 1] as usize;
                bytes.extend_from_slice(&self.decoder_bytes[s..e]);
            }
        }
        String::from_utf8(bytes)
            .unwrap_or_else(|err| String::from_utf8_lossy(err.as_bytes()).into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_token_ids_outside_the_model_vocabulary() {
        let vocab = r#"{"a": 3}"#;
        assert!(matches!(
            Tokenizer::from_strings_with_limit(vocab, "", 3),
            Err(error) if error.kind() == io::ErrorKind::InvalidData
        ));
        assert!(Tokenizer::from_strings_with_limit(vocab, "", 4).is_ok());
        assert!(matches!(
            Tokenizer::from_strings(r#"{"a": 4294967294}"#, ""),
            Err(error) if error.kind() == io::ErrorKind::InvalidData
        ));
        assert!(matches!(
            Tokenizer::from_strings(r#"{"a": 4294967295}"#, ""),
            Err(error) if error.kind() == io::ErrorKind::InvalidData
        ));
    }

    #[test]
    fn pretokenize() {
        assert_eq!(pre_tokenize("hello world"), vec!["hello", " world"]);
        assert_eq!(
            pre_tokenize("今日は\u{3000}晴れ"),
            vec!["今日は", "\u{3000}", "晴れ"]
        );
        assert_eq!(pre_tokenize("a  b"), vec!["a", " ", " b"]);
        assert_eq!(
            pre_tokenize("日\t\u{3000} b  "),
            vec!["日", "\t\u{3000}", " b", "  "]
        );
        assert_eq!(
            pre_tokenize("can't 12 'd"),
            vec!["can", "'t", " 12", " '", "d"]
        );
        assert_eq!(
            pre_tokenize("\u{EE00}カタ\u{EE01}"),
            vec!["\u{EE00}", "カタ", "\u{EE01}"]
        );
    }
}
