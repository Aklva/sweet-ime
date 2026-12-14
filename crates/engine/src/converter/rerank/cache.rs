//! Memoized and coalesced reranker runs shared between threads.

use std::sync::{Condvar, Mutex};

use crate::converter::Conversion;

use super::{FastDecision, Reranker};

// The cache keys include whether the request collects model scores.
/// Reranker key: (reading, left context, candidates, allow_generate, collect_scores).
type RerankKey = std::sync::Arc<(String, String, Vec<Conversion>, bool, bool)>;

/// Fast-path reranker key: (reading, left context, candidates, collect_scores).
type FastKey = std::sync::Arc<(String, String, Vec<Conversion>, bool)>;

/// Generation cache key: (reading, left context, best total cost, best words'
/// `(reading, surface, cost, learned, user)`, collect_scores).
type GenerateKey = std::sync::Arc<(
    String,
    String,
    i32,
    Vec<(String, String, i32, bool, bool)>,
    bool,
)>;

#[derive(Default)]
pub(in crate::converter) struct RerankState {
    decisions: Mutex<Decisions>,
    done: Condvar,
}

type Scored<V> = (Option<V>, Vec<(String, f32)>);

#[derive(Default)]
struct Decisions {
    /// Recent decisions, oldest first.
    cache: Vec<(RerankKey, Scored<usize>)>,
    /// Runs in progress on some thread.
    running: Vec<RerankKey>,
    /// Recent generation outcomes (including `None`), oldest first.
    gen_cache: Vec<(GenerateKey, Scored<String>)>,
    /// Generation runs in progress on some thread.
    gen_running: Vec<GenerateKey>,
    /// Recent combined fast-path decisions (including `None` fallbacks).
    fast_cache: Vec<(FastKey, Scored<FastDecision>)>,
    /// Fast-path runs in progress on some thread.
    fast_running: Vec<FastKey>,
}

/// How long a conversion waits for another thread's identical reranker run
/// before running it itself.
const RERANK_WAIT: std::time::Duration = std::time::Duration::from_millis(1500);

const RERANK_CACHE: usize = 16;

type SplitState<K, V> = fn(&mut Decisions) -> (&mut Vec<(K, Scored<V>)>, &mut Vec<K>);

impl RerankState {
    pub(super) fn clear(&self) {
        let mut st = self.decisions.lock().unwrap_or_else(|e| e.into_inner());
        st.cache.clear();
        st.gen_cache.clear();
        st.fast_cache.clear();
    }

    fn coalesced_cache<K, V>(
        &self,
        key: K,
        memoize: bool,
        split: SplitState<K, V>,
        compute: impl FnOnce() -> Option<V>,
    ) -> Option<V>
    where
        K: PartialEq + Clone,
        V: Clone,
    {
        if !memoize {
            return compute();
        }
        let mut st = self.decisions.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = std::time::Instant::now() + RERANK_WAIT;
        loop {
            {
                let (cache, _) = split(&mut st);
                if let Some(hit) = cache
                    .iter()
                    .find(|(k, _)| *k == key)
                    .map(|(_, v)| v.clone())
                {
                    drop(st);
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
            split: SplitState<K, V>,
        }
        impl<K: PartialEq + Clone, V: Clone> Drop for Done<'_, K, V> {
            fn drop(&mut self) {
                let mut st = self
                    .state
                    .decisions
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                let (cache, running) = (self.split)(&mut st);
                if let Some(pos) = running.iter().position(|k| k == self.key) {
                    running.swap_remove(pos);
                }
                if let Some(val) = self.outcome.take() {
                    // Other snapshots with the same text and context stay cached.
                    cache.retain(|(k, _)| k != self.key);
                    cache.push((self.key.clone(), val));
                    if cache.len() > RERANK_CACHE {
                        cache.remove(0);
                    }
                }
                drop(st);
                self.state.done.notify_all();
            }
        }
        let mut done = Done {
            state: self,
            key: &key,
            outcome: None,
            split,
        };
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
        let key: RerankKey = std::sync::Arc::new((
            text.to_string(),
            left_context.to_string(),
            res.to_vec(),
            allow_generate,
            crate::rerank_scores::enabled(),
        ));
        self.coalesced_cache(
            key,
            memoize,
            |d| (&mut d.cache, &mut d.running),
            || {
                if allow_generate {
                    r.choose(text, left_context, res)
                } else {
                    r.choose_without_generate(text, left_context, res)
                }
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
        let words = best
            .segments
            .iter()
            .flat_map(|s| &s.words)
            .map(|w| {
                (
                    w.reading.clone(),
                    w.surface.clone(),
                    w.cost,
                    w.learned,
                    w.user,
                )
            })
            .collect();
        let key: GenerateKey = std::sync::Arc::new((
            text.to_string(),
            left_context.to_string(),
            best.cost,
            words,
            crate::rerank_scores::enabled(),
        ));
        self.coalesced_cache(
            key,
            memoize,
            |d| (&mut d.gen_cache, &mut d.gen_running),
            || r.generate_spelled(text, left_context, best, spelled_cost),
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
        let key: FastKey = std::sync::Arc::new((
            text.to_string(),
            left_context.to_string(),
            res.to_vec(),
            crate::rerank_scores::enabled(),
        ));
        self.coalesced_cache(
            key,
            memoize,
            |d| (&mut d.fast_cache, &mut d.fast_running),
            || r.fast_decide(text, left_context, res, spelled_cost),
        )
    }
}
