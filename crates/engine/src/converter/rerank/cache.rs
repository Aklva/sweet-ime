//! Memoized and coalesced reranker runs shared between threads.

use std::hash::{Hash, Hasher};
use std::sync::{Condvar, Mutex};

use crate::converter::Conversion;

use super::{FastDecision, Reranker};

// The cache keys are fast 128-bit fingerprints that include whether the
// request collects model scores (process-local cache only).
type CacheKey = [u8; 16];

#[derive(Clone)]
struct CheckedDecision {
    decision: Option<FastDecision>,
    // Dictionary entries outside the candidate pool can change independently.
    probes: Vec<(String, Option<i32>)>,
}

#[derive(Default)]
pub(in crate::converter) struct RerankState {
    #[cfg(test)]
    normal_memory: bool,
    decisions: Mutex<Decisions>,
    done: Condvar,
}

type Scored<V> = (Option<V>, Vec<(String, f32)>);

#[derive(Default)]
struct Decisions {
    picks: Picks,
    generation: u64,
    /// Recent decisions, oldest first.
    cache: Vec<(CacheKey, Scored<usize>)>,
    /// Runs in progress on some thread.
    running: Vec<CacheKey>,
    /// Recent generation outcomes (including `None`), oldest first.
    gen_cache: Vec<(CacheKey, Scored<String>)>,
    /// Generation runs in progress on some thread.
    gen_running: Vec<CacheKey>,
    /// Recent combined fast-path decisions (including `None` fallbacks).
    fast_cache: Vec<(CacheKey, Scored<CheckedDecision>)>,
    /// Fast-path runs in progress on some thread.
    fast_running: Vec<CacheKey>,
}

/// How long a conversion waits for another thread's identical reranker run
/// before running it itself.
const RERANK_WAIT: std::time::Duration = std::time::Duration::from_millis(1500);

const RERANK_CACHE: usize = 16;

// A single composition can exhaust the 16 recent snapshots. Keep only
// a fingerprint and an index for older picks. No text, generation results
// or candidate lists are kept here. Eight slots per bucket, newest first.
#[derive(Default)]
struct Picks(Vec<[(CacheKey, u16); 8]>);

#[derive(Clone, Copy)]
struct Fingerprint128 {
    a: u64,
    b: u64,
}

impl Default for Fingerprint128 {
    fn default() -> Self {
        Self {
            a: 0x243f_6a88_85a3_08d3,
            b: 0x1319_8a2e_0370_7344,
        }
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl Fingerprint128 {
    fn finalize(self) -> CacheKey {
        let lo = mix64(self.a ^ self.b.rotate_left(17));
        let hi = mix64(self.b ^ self.a.rotate_left(29) ^ 0x9e37_79b9_7f4a_7c15);
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&lo.to_le_bytes());
        out[8..].copy_from_slice(&hi.to_le_bytes());
        out
    }
}

impl Hasher for Fingerprint128 {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let len = bytes.len() as u64;
        let mut a = self.a.wrapping_add(len.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mut b = self.b.wrapping_add(len.wrapping_mul(0x517c_c1b7_2722_0a95));
        let (chunks, rem) = bytes.as_chunks::<8>();
        for chunk in chunks {
            let word = u64::from_le_bytes(*chunk);
            a = mix64(a ^ word);
            b = mix64(b.rotate_left(13) ^ word.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        }
        if !rem.is_empty() {
            let mut tail = [0u8; 8];
            tail[..rem.len()].copy_from_slice(rem);
            let word = u64::from_le_bytes(tail);
            a = mix64(a ^ word);
            b = mix64(b.rotate_left(13) ^ word.wrapping_mul(0x94d0_49bb_1331_11eb));
        }
        self.a = a;
        self.b = b;
    }

    #[inline]
    fn finish(&self) -> u64 {
        u64::from_le_bytes(self.finalize()[..8].try_into().unwrap())
    }
}

impl Picks {
    const BUCKETS: usize = 512;

    fn bucket(key: &CacheKey) -> usize {
        usize::from(u16::from_le_bytes([key[0], key[1]])) % Self::BUCKETS
    }

    fn lookup(&self, key: &CacheKey) -> Option<usize> {
        self.0
            .get(Self::bucket(key))?
            .iter()
            .find_map(|(k, index)| (*index != u16::MAX && k == key).then_some(usize::from(*index)))
    }

    fn insert(&mut self, key: CacheKey, index: usize) {
        if index >= usize::from(u16::MAX) {
            return;
        }
        if self.0.is_empty() {
            self.0.resize(Self::BUCKETS, [([0; 16], u16::MAX); 8]);
        }
        let bucket = &mut self.0[Self::bucket(&key)];
        bucket.rotate_right(1);
        bucket[0] = (key, index as u16);
    }
}

type SplitState<K, V> = fn(&mut Decisions) -> (&mut Vec<(K, Scored<V>)>, &mut Vec<K>);

impl RerankState {
    #[cfg(test)]
    pub(super) fn with_normal_memory() -> Self {
        Self {
            normal_memory: true,
            ..Self::default()
        }
    }

    fn high_memory(&self) -> bool {
        #[cfg(test)]
        if self.normal_memory {
            return false;
        }
        crate::system_load::state().high_memory
    }

    pub(super) fn clear(&self) {
        let mut st = self.decisions.lock().unwrap_or_else(|e| e.into_inner());
        st.generation = st.generation.wrapping_add(1);
        st.picks = Picks::default();
        st.cache.clear();
        st.gen_cache.clear();
        st.fast_cache = Vec::new();
    }

    fn remember_pick(
        &self,
        generation: Option<u64>,
        key: (&str, &str, &[Conversion], bool),
        compute: impl FnOnce() -> Option<usize>,
    ) -> Option<usize> {
        let Some(generation) = generation else {
            return compute();
        };
        if crate::rerank_scores::enabled() || self.high_memory() {
            return compute();
        }
        let mut h = Fingerprint128::default();
        key.hash(&mut h);
        let digest = h.finalize();
        {
            let st = self.decisions.lock().unwrap_or_else(|e| e.into_inner());
            if st.generation == generation
                && let Some(i) = st.picks.lookup(&digest)
            {
                return Some(i);
            }
        }
        let pick = compute();
        if let Some(index) = pick
            && index < key.2.len()
            && !crate::cancel::is_cancelled()
        {
            let mut st = self.decisions.lock().unwrap_or_else(|e| e.into_inner());
            if generation == st.generation {
                st.picks.insert(digest, index);
            }
        }
        pick
    }

    fn coalesced_cache<K, V>(
        &self,
        key: K,
        memoize: bool,
        limit: usize,
        split: SplitState<K, V>,
        valid: impl Fn(&Option<V>) -> bool,
        compute: impl FnOnce(Option<u64>) -> Option<V>,
    ) -> Option<V>
    where
        K: PartialEq + Clone,
        V: Clone,
    {
        if !memoize {
            return compute(None);
        }
        let mut st = self.decisions.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = std::time::Instant::now() + RERANK_WAIT;
        let generation = st.generation;
        loop {
            if generation != st.generation {
                drop(st);
                return compute(None);
            }
            {
                let (cache, _) = split(&mut st);
                if let Some(hit) = cache
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| v.clone())
                {
                    drop(st);
                    // Never call the dictionary or user callbacks under the lock.
                    if !valid(&hit.0) {
                        st = self.decisions.lock().unwrap_or_else(|e| e.into_inner());
                        if generation == st.generation {
                            split(&mut st).0.retain(|(k, _)| *k != key);
                        }
                        continue;
                    }
                    crate::rerank_scores::record(|| hit.1);
                    return hit.0;
                }
            }
            let now = std::time::Instant::now();
            if !split(&mut st).1.contains(&key) || now >= deadline {
                break;
            }
            st = self
                .done
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        split(&mut st).1.push(key.clone());
        drop(st);
        // Not holding the lock while the model runs. A panic still clears the
        // running entry, so waiters don't stall.
        struct Done<'a, K: PartialEq + Clone, V: Clone> {
            state: &'a RerankState,
            key: &'a K,
            outcome: Option<Scored<V>>,
            limit: usize,
            generation: u64,
            split: SplitState<K, V>,
        }
        impl<K: PartialEq + Clone, V: Clone> Drop for Done<'_, K, V> {
            fn drop(&mut self) {
                let mut st = self
                    .state
                    .decisions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let current = self.generation == st.generation;
                let (cache, running) = (self.split)(&mut st);
                if let Some(pos) = running.iter().position(|k| k == self.key) {
                    running.swap_remove(pos);
                }
                if current && let Some(val) = self.outcome.take() {
                    // Other snapshots with the same text and context stay cached.
                    cache.retain(|(k, _)| k != self.key);
                    if cache.len() >= self.limit {
                        cache.drain(..=cache.len() - self.limit);
                    }
                    cache.push((self.key.clone(), val));
                }
                drop(st);
                self.state.done.notify_all();
            }
        }
        let mut done = Done {
            state: self,
            key: &key,
            outcome: None,
            generation,
            limit,
            split,
        };
        let compute = || compute(Some(generation));
        let (result, scores) = if crate::rerank_scores::enabled() {
            crate::rerank_scores::capture(compute)
        } else {
            (compute(), Vec::new())
        };
        // A cancelled run may have stopped early, so it is not remembered.
        if !crate::cancel::is_cancelled() {
            done.outcome = Some((result.clone(), scores.clone()));
        }
        crate::rerank_scores::record(|| scores);
        result
    }

    /// `Reranker::choose`, memoized so that a result computed in the
    /// background (live conversion) makes the following Space instant.
    pub(super) fn cached_choice(
        &self,
        r: &dyn Reranker,
        text: &str,
        left_context: &str,
        res: &[Conversion],
        allow_generate: bool,
        memoize: bool,
    ) -> Option<usize> {
        // Learning and `allow_generate` can change outcomes without changing surfaces.
        let mut h = Fingerprint128::default();
        (
            text,
            left_context,
            res,
            allow_generate,
            crate::rerank_scores::enabled(),
        )
            .hash(&mut h);
        let key = h.finalize();
        self.coalesced_cache(
            key,
            memoize,
            crate::engine_v2::cache_slots(RERANK_CACHE),
            |d| (&mut d.cache, &mut d.running),
            |_| true,
            |generation| {
                self.remember_pick(
                    generation,
                    (text, left_context, res, allow_generate),
                    || {
                        if allow_generate {
                            r.choose(text, left_context, res)
                        } else {
                            r.choose_without_generate(text, left_context, res)
                        }
                    },
                )
            },
        )
    }

    /// `Reranker::generate`, memoized (including `None`) and coalesced across
    /// concurrent identical requests so background live conversion + Space
    /// does not run neural generation twice.
    pub(super) fn cached_generate(
        &self,
        r: &dyn Reranker,
        text: &str,
        left_context: &str,
        best: &Conversion,
        spelled_cost: &dyn Fn(&str) -> Option<i32>,
        memoize: bool,
    ) -> Option<String> {
        let mut h = Fingerprint128::default();
        (
            text,
            left_context,
            best.cost,
            crate::rerank_scores::enabled(),
            best.segments.len(),
        )
            .hash(&mut h);
        for s in &best.segments {
            s.words.len().hash(&mut h);
            for w in &s.words {
                (
                    w.reading.as_str(),
                    w.surface.as_str(),
                    w.cost,
                    w.learned,
                    w.user,
                )
                    .hash(&mut h);
            }
        }
        let key = h.finalize();
        self.coalesced_cache(
            key,
            memoize,
            crate::engine_v2::cache_slots(RERANK_CACHE),
            |d| (&mut d.gen_cache, &mut d.gen_running),
            |_| true,
            |_| r.generate_spelled(text, left_context, best, spelled_cost),
        )
    }

    /// `Reranker::fast_decide`, memoized and coalesced across concurrent
    /// identical requests.
    pub(super) fn cached_fast_decide(
        &self,
        r: &dyn Reranker,
        text: &str,
        left_context: &str,
        res: &[Conversion],
        spelled_cost: &dyn Fn(&str) -> Option<i32>,
        memoize: bool,
    ) -> Option<FastDecision> {
        if !memoize {
            return r.fast_decide(text, left_context, res, spelled_cost);
        }
        let scores = crate::rerank_scores::enabled();
        let mut h = Fingerprint128::default();
        (text, left_context, res, scores).hash(&mut h);
        // Fingerprints avoid retaining full candidate snapshots. Keep score
        // traces and requests under memory pressure on the small budget.
        let limit = if scores || self.high_memory() {
            RERANK_CACHE
        } else {
            512
        };
        self.coalesced_cache(
            h.finalize(),
            true,
            limit,
            |d| (&mut d.fast_cache, &mut d.fast_running),
            |hit| {
                hit.as_ref().is_some_and(|checked| {
                    checked
                        .probes
                        .iter()
                        .all(|(surface, cost)| spelled_cost(surface) == *cost)
                })
            },
            |_| {
                let probes = std::cell::RefCell::new(Vec::new());
                let decision = r.fast_decide(text, left_context, res, &|surface| {
                    let cost = spelled_cost(surface);
                    probes.borrow_mut().push((surface.to_owned(), cost));
                    cost
                });
                Some(CheckedDecision {
                    decision,
                    probes: probes.into_inner(),
                })
            },
        )?
        .decision
    }
}
