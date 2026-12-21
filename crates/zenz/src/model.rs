//! GPT-2 forward pass with a KV cache, loading HF safetensors (F32/BF16/F16).

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::kernels::Product;
use crate::kernels::quantized::matmul_weight_team_blocks;
use crate::kernels::{
    Attention, GROUP, Q8_0Matrix, Q8Matrix, QuantizedRows, SendMutPtr, WeightMatrix,
    apply_rope_interleaved_f32, argmax_with_max_f32, log_normalizer_f32, log_sum_exp_with_max_f32,
    quantize_gelu_groups_team, quantize_layer_norm_team, quantize_one_row_team,
    quantize_rms_norm_team, quantize_swiglu_team, run_team, team_threads,
};

mod gguf;
mod q8cache;
mod weights;

pub(crate) use weights::f16_to_f32;

#[derive(Default)]
struct TeamCell<T>(UnsafeCell<T>);
unsafe impl<T: Send> Sync for TeamCell<T> {}

impl<T> TeamCell<T> {
    #[inline]
    fn get(&self) -> *mut T {
        self.0.get()
    }
}

#[derive(Default)]
struct ForwardScratch {
    x: Vec<f32>,
    projection: Vec<f32>,
    act: TeamCell<QuantizedRows>,
    ff_act: TeamCell<QuantizedRows>,
    anc_data: Vec<usize>,
    anc_ranges: Vec<(usize, usize)>,
    counters: Vec<AtomicUsize>,
}

impl ForwardScratch {
    fn trim(&mut self, e: usize, n_ff: usize, projection_width: usize) {
        // Retain space for short conversions. Longer batches can use
        // the full workspace until their final projection is consumed.
        const RETAINED_ROWS: usize = 64;
        let trim_buf = |buf: &mut Vec<f32>, width: usize| {
            let cap = RETAINED_ROWS * width;
            if buf.capacity() > cap {
                buf.truncate(cap);
                buf.shrink_to(cap);
            }
        };
        trim_buf(&mut self.x, e);
        trim_buf(&mut self.projection, projection_width);
        for (buffer, width) in [(&mut self.act, e), (&mut self.ff_act, n_ff)] {
            let groups = RETAINED_ROWS * width.div_ceil(GROUP);
            buffer.0.get_mut().trim(groups * GROUP, groups);
        }
        if self.anc_data.capacity() > 4096 {
            self.anc_data.clear();
            self.anc_data.shrink_to(4096);
        }
        let anc_cap = 256;
        if self.anc_ranges.capacity() > anc_cap {
            self.anc_ranges.clear();
            self.anc_ranges.shrink_to(anc_cap);
        }
        let counter_cap = 256;
        if self.counters.capacity() > counter_cap {
            self.counters.clear();
            self.counters.shrink_to(counter_cap);
        }
    }
}

/// Keep initialized scratch between calls with differently sized batches.
fn scratch_prefix(buffer: &mut Vec<f32>, len: usize) -> &mut [f32] {
    if buffer.len() < len {
        // Limit spare capacity on large logits batches. Grow in 64 KiB
        // steps so nearby batch sizes can still reuse the allocation.
        if len > buffer.capacity() && len >= 16 * 1024 {
            buffer.reserve_exact(len.next_multiple_of(16 * 1024) - buffer.len());
        }
        buffer.resize(len, 0.0);
    }
    &mut buffer[..len]
}

/// Shared single-slot scratch buffer: avoids retaining one multi-megabyte
/// scratch buffer per Rayon worker thread in long-running IME processes.
static FORWARD_SCRATCH: Mutex<Option<ForwardScratch>> = Mutex::new(None);

/// Frees the shared scratch buffers unless a forward pass holds them.
pub(crate) fn release_scratch() {
    if let Ok(mut slot) = FORWARD_SCRATCH.try_lock() {
        *slot = None;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Arch {
    #[default]
    Gpt2,
    Llama,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub arch: Arch,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub n_ff: usize,
    pub n_layer: usize,
    pub n_positions: usize,
    pub vocab_size: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub rope_dim: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
}

impl Config {
    pub fn kv_dim(&self) -> usize {
        self.n_kv_head * (self.n_embd / self.n_head)
    }

    pub fn qkv_dim(&self) -> usize {
        self.n_embd + 2 * self.kv_dim()
    }

    /// Computes `2 * n_ff` for `Arch::Llama` and `n_ff` for `Arch::Gpt2`,
    /// returning `None` if the dimensions overflow `usize`.
    pub fn checked_fc_out_dim(&self) -> Option<usize> {
        match self.arch {
            Arch::Gpt2 => Some(self.n_ff),
            Arch::Llama => self.n_ff.checked_mul(2),
        }
    }

    pub fn fc_out_dim(&self) -> usize {
        self.checked_fc_out_dim().expect("n_ff overflow")
    }
}

type R = std::ops::Range<usize>;

/// Weight ranges of one transformer block inside the flat parameter buffer.
#[derive(Clone)]
struct Layer {
    ln1_w: R,
    ln1_b: R,
    attn_w: R, // [E, 3E]
    attn_b: R,
    proj_w: R, // [E, E]
    proj_b: R,
    ln2_w: R,
    ln2_b: R,
    fc_w: R, // [E, 4E]
    fc_b: R,
    fc2_w: R, // [4E, E]
    fc2_b: R,
}

struct LayerView<'a> {
    ln1_w: &'a [f32],
    ln1_b: &'a [f32],
    attn_b: &'a [f32],
    proj_b: &'a [f32],
    ln2_w: &'a [f32],
    ln2_b: &'a [f32],
    fc_b: &'a [f32],
    fc2_b: &'a [f32],
}

/// Flat parameter storage: owned (from safetensors) or memory-mapped from a
/// packed `.swz` file, which lets every process share one copy.
enum Store {
    Owned(Vec<f32>),
    Mapped {
        map: Arc<memmap2::Mmap>,
        offset: usize,
        len: usize,
    },
}

impl Store {
    fn data(&self) -> &[f32] {
        match self {
            Store::Owned(v) => v,
            Store::Mapped { map, offset, len } => {
                if *len == 0 {
                    return &[];
                }
                let bytes = &map[*offset..*offset + *len * 4];
                // SAFETY: offset is 64-byte aligned within a page-aligned
                // mapping and the length was validated at load time.
                unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, *len) }
            }
        }
    }
}

enum EmbeddingTable {
    F32(R),
    Q8_0(Q8_0Matrix),
}

struct WeightLayer {
    attn_w: WeightMatrix,
    proj_w: WeightMatrix,
    fc_w: WeightMatrix,
    fc2_w: WeightMatrix,
}

/// What a loader read for a [`Model`] before its weight matrices are
/// built: the parameter store and the ranges of the other tensors in it.
struct ModelParts<E> {
    cfg: Config,
    store: Store,
    /// Token embeddings, `[V, E]`.
    wte: E,
    /// Transposed token embeddings, `[E, V]`, for an f32 LM head.
    wte_t: R,
    /// Position embeddings, `[P, E]`.
    wpe: R,
    layers: Vec<Layer>,
    lnf_w: R,
    lnf_b: R,
}

pub struct Model {
    pub cfg: Config,
    store: Store,
    wte: EmbeddingTable, // [V, E]
    wte_t: R,            // [E, V] for F32 LM head (empty when natively quantized)
    wte_t_w: WeightMatrix,
    wpe: R, // [P, E]
    layers: Vec<Layer>,
    weight_layers: Vec<WeightLayer>,
    lnf_w: R,
    lnf_b: R,
}

/// Per-sequence key/value cache.
#[derive(Clone)]
pub struct KvCache {
    k: Vec<Vec<f32>>, // per layer, [len, E]
    v: Vec<Vec<f32>>,
    len: usize,
}

impl KvCache {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn truncate(&mut self, len: usize) {
        let len = len.min(self.len);
        if self.len == 0 || self.k.is_empty() {
            self.len = 0;
            return;
        }
        let e = self.k[0].len() / self.len;
        let kept = len.checked_mul(e).expect("kv cache length overflow");
        for l in 0..self.k.len() {
            self.k[l].truncate(kept);
            self.v[l].truncate(kept);
        }
        self.len = len;
    }

    fn extend_for_forward(&mut self, rows: usize, width: usize) {
        let required = rows.checked_mul(width).expect("kv cache length overflow");
        // Reserve exact capacity on the initial prompt prefill so short
        // one-shot forwards do not over-allocate, then grow in chunks during
        // incremental decoding.
        let growth = rows.div_ceil(16).next_power_of_two().max(16);
        let target = rows.next_multiple_of(growth).saturating_mul(width);
        for buf in self.k.iter_mut().chain(self.v.iter_mut()) {
            if required > buf.capacity() {
                let cap_target = if buf.capacity() == 0 {
                    required
                } else {
                    target
                };
                buf.reserve_exact(cap_target.saturating_sub(buf.len()));
            }
            buf.resize(required, 0.0);
        }
    }

    pub(crate) fn trim_excess(&mut self, width: usize) {
        // Shrink only after a substantial drop in prefix length. A small
        // margin avoids reallocating on the next keystroke.
        let target = (self.len + 8).max(48) * width;
        for buf in self.k.iter_mut().chain(self.v.iter_mut()) {
            if buf.capacity() > target + 32.max(self.len / 8) * width {
                buf.shrink_to(target);
            }
        }
    }
}

#[cfg(test)]
fn gelu_new(v: &mut [f32]) {
    crate::kernels::gelu_f32(v);
}

impl Model {
    /// Shapes `(k, n)` of the quantized matrices, in the order `quantize`
    /// returns them: the LM head, then the attention, projection and two
    /// feed-forward matrices of each layer.
    fn q8_shapes(cfg: &Config) -> Vec<(usize, usize)> {
        let e = cfg.n_embd;
        let qkv_dim = cfg.qkv_dim();
        let fc_out = cfg.fc_out_dim();
        let mut shapes = vec![(e, cfg.vocab_size)];
        for _ in 0..cfg.n_layer {
            shapes.extend([(e, qkv_dim), (e, e), (e, fc_out), (cfg.n_ff, e)]);
        }
        shapes
    }

    fn matrix_ranges<'a>(wte_t: &'a R, layers: &'a [Layer]) -> impl Iterator<Item = &'a R> {
        std::iter::once(wte_t).chain(
            layers
                .iter()
                .flat_map(|l| [&l.attn_w, &l.proj_w, &l.fc_w, &l.fc2_w]),
        )
    }

    /// A model with INT8 weights: `q8`, or the f32 matrices quantized now.
    fn build_q8(parts: ModelParts<R>, q8: Option<Vec<Q8Matrix>>) -> Self {
        let ModelParts {
            cfg,
            store,
            wte,
            wte_t,
            wpe,
            layers,
            lnf_w,
            lnf_b,
        } = parts;
        let q8 = q8.unwrap_or_else(|| {
            let d = store.data();
            Self::matrix_ranges(&wte_t, &layers)
                .zip(Self::q8_shapes(&cfg))
                .map(|(r, (k, n))| Q8Matrix::from_f32(&d[r.clone()], k, n))
                .collect()
        });
        let weights: Vec<WeightMatrix> = q8.into_iter().map(WeightMatrix::Q8).collect();
        let parts = ModelParts {
            cfg,
            store,
            wte: EmbeddingTable::F32(wte),
            wte_t,
            wpe,
            layers,
            lnf_w,
            lnf_b,
        };
        Self::build_weights(parts, weights)
    }

    /// A model with `weights`, one matrix per shape in `q8_shapes` order.
    fn build_weights(parts: ModelParts<EmbeddingTable>, weights: Vec<WeightMatrix>) -> Self {
        let ModelParts {
            cfg,
            store,
            wte,
            wte_t,
            wpe,
            layers,
            lnf_w,
            lnf_b,
        } = parts;
        let mut weights = weights.into_iter();
        let mut next = || weights.next().expect("one weight matrix per shape");
        let wte_t_w = next();
        let weight_layers: Vec<WeightLayer> = layers
            .iter()
            .map(|_| WeightLayer {
                attn_w: next(),
                proj_w: next(),
                fc_w: next(),
                fc2_w: next(),
            })
            .collect();
        Self {
            cfg,
            store,
            wte,
            wte_t,
            wte_t_w,
            wpe,
            layers,
            weight_layers,
            lnf_w,
            lnf_b,
        }
    }

    fn view<'a>(&'a self, d: &'a [f32], l: &Layer) -> LayerView<'a> {
        LayerView {
            ln1_w: &d[l.ln1_w.clone()],
            ln1_b: &d[l.ln1_b.clone()],
            attn_b: &d[l.attn_b.clone()],
            proj_b: &d[l.proj_b.clone()],
            ln2_w: &d[l.ln2_w.clone()],
            ln2_b: &d[l.ln2_b.clone()],
            fc_b: &d[l.fc_b.clone()],
            fc2_b: &d[l.fc2_b.clone()],
        }
    }

    /// Releases the f32 weight matrices from an owned parameter store after
    /// INT8 quantization, keeping only the embeddings, LayerNorm parameters,
    /// and biases needed at inference time. Does nothing for memory-mapped
    /// stores.
    pub(crate) fn compact_owned(&mut self) {
        let Store::Owned(old) = &self.store else {
            return;
        };
        let wte_len = match &self.wte {
            EmbeddingTable::F32(r) => r.len(),
            EmbeddingTable::Q8_0(_) => 0,
        };
        let total = wte_len
            + self.wpe.len()
            + self.lnf_w.len()
            + self.lnf_b.len()
            + self
                .layers
                .iter()
                .map(|l| {
                    l.ln1_w.len()
                        + l.ln1_b.len()
                        + l.attn_b.len()
                        + l.proj_b.len()
                        + l.ln2_w.len()
                        + l.ln2_b.len()
                        + l.fc_b.len()
                        + l.fc2_b.len()
                })
                .sum::<usize>();
        if total >= old.len() {
            return;
        }
        let mut compact = Vec::with_capacity(total);
        let mut take = |r: &mut R| {
            let start = compact.len();
            compact.extend_from_slice(&old[r.clone()]);
            *r = start..compact.len();
        };
        if let EmbeddingTable::F32(r) = &mut self.wte {
            take(r);
        }
        self.wte_t = 0..0;
        take(&mut self.wpe);
        for l in &mut self.layers {
            take(&mut l.ln1_w);
            take(&mut l.ln1_b);
            l.attn_w = 0..0;
            take(&mut l.attn_b);
            l.proj_w = 0..0;
            take(&mut l.proj_b);
            take(&mut l.ln2_w);
            take(&mut l.ln2_b);
            l.fc_w = 0..0;
            take(&mut l.fc_b);
            l.fc2_w = 0..0;
            take(&mut l.fc2_b);
        }
        take(&mut self.lnf_w);
        take(&mut self.lnf_b);
        self.store = Store::Owned(compact);
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache {
            k: vec![Vec::new(); self.cfg.n_layer],
            v: vec![Vec::new(); self.cfg.n_layer],
            len: 0,
        }
    }

    /// Runs `tokens` after the cached prefix and appends them to the cache.
    /// Returns logits for every position (`want_all`) or only the last one.
    pub fn forward(&self, tokens: &[u32], cache: &mut KvCache, want_all: bool) -> Vec<f32> {
        self.forward_with(tokens, cache, want_all, |logits| logits.to_vec())
    }

    /// Consumes logits directly from the reusable forward scratch buffer.
    pub(crate) fn forward_with<T: Send>(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        want_all: bool,
        consume: impl FnOnce(&[f32]) -> T + Send,
    ) -> T {
        let from = if want_all {
            0
        } else {
            tokens.len().saturating_sub(1)
        };
        self.forward_with_from(tokens, cache, from, consume)
    }

    /// Like [`Self::forward_with`], computing logits only from `logits_from` on.
    pub(crate) fn forward_with_from<T: Send>(
        &self,
        tokens: &[u32],
        cache: &mut KvCache,
        logits_from: usize,
        consume: impl FnOnce(&[f32]) -> T + Send,
    ) -> T {
        if crate::kernels::pool().current_thread_index().is_some() {
            self.forward_impl(tokens, None, cache, tokens.len(), logits_from, consume)
        } else {
            let cancel = sweet_engine::cancel::current();
            crate::kernels::pool().install(|| {
                in_pool_with(cancel, || {
                    self.forward_impl(tokens, None, cache, tokens.len(), logits_from, consume)
                })
            })
        }
    }

    /// Tree attention: evaluates a whole token trie in one pass. `parents[i]`
    /// is the index (within `tokens`) of node i's parent, or `None` when it
    /// directly follows the cached prefix. Parents must precede children.
    /// The cache is left unchanged. Returns logits `[tokens.len() - logits_from, V]`
    /// for the nodes from index `logits_from` on.
    pub fn forward_tree(
        &self,
        tokens: &[u32],
        parents: &[Option<usize>],
        cache: &mut KvCache,
        logits_from: usize,
    ) -> Vec<f32> {
        self.forward_tree_with(tokens, parents, cache, logits_from, |logits| {
            logits.to_vec()
        })
    }

    /// Like [`Self::forward_tree`], but borrows the reusable scratch logits
    /// slice directly inside `f` without allocating a fresh `[rows, V]` buffer.
    pub(crate) fn forward_tree_with<T: Send>(
        &self,
        tokens: &[u32],
        parents: &[Option<usize>],
        cache: &mut KvCache,
        logits_from: usize,
        f: impl FnOnce(&[f32]) -> T + Send,
    ) -> T {
        self.forward_tree_caching_with(tokens, parents, cache, 0, logits_from, f)
    }

    /// Like [`Self::forward_tree_with`], and also appends the linear prefix
    /// `tokens[..save_kv_prefix]` to `cache` in the same pass so subsequent
    /// incremental prompts can reuse its K/V states without recomputing them.
    pub(crate) fn forward_tree_caching_with<T: Send>(
        &self,
        tokens: &[u32],
        parents: &[Option<usize>],
        cache: &mut KvCache,
        save_kv_prefix: usize,
        logits_from: usize,
        f: impl FnOnce(&[f32]) -> T + Send,
    ) -> T {
        if crate::kernels::pool().current_thread_index().is_some() {
            self.forward_impl(tokens, Some(parents), cache, save_kv_prefix, logits_from, f)
        } else {
            let cancel = sweet_engine::cancel::current();
            crate::kernels::pool().install(|| {
                in_pool_with(cancel, || {
                    self.forward_impl(tokens, Some(parents), cache, save_kv_prefix, logits_from, f)
                })
            })
        }
    }

    fn forward_impl<T>(
        &self,
        tokens: &[u32],
        parents: Option<&[Option<usize>]>,
        cache: &mut KvCache,
        save_kv_prefix: usize,
        logits_from: usize,
        consume: impl FnOnce(&[f32]) -> T,
    ) -> T {
        let Config {
            arch,
            n_embd: e,
            n_head: nh,
            n_kv_head: nkv,
            n_ff,
            eps,
            vocab_size: vsz,
            rope_theta,
            rope_dim,
            ..
        } = self.cfg;
        let is_llama = arch == Arch::Llama;
        let kv_dim = self.cfg.kv_dim();
        let qkv_dim = self.cfg.qkv_dim();
        let fc_out = self.cfg.fc_out_dim();
        let t = tokens.len();
        if t == 0 {
            return consume(&[]);
        }
        let cancelled;
        let past = cache.len;
        assert_eq!(cache.k.len(), self.cfg.n_layer, "kv cache layer mismatch");
        assert_eq!(cache.v.len(), self.cfg.n_layer, "kv cache layer mismatch");
        let cached_elems = past.checked_mul(kv_dim).expect("kv cache length overflow");
        for li in 0..self.cfg.n_layer {
            assert_eq!(
                cache.k[li].len(),
                cached_elems,
                "kv cache key length mismatch"
            );
            assert_eq!(
                cache.v[li].len(),
                cached_elems,
                "kv cache value length mismatch"
            );
        }
        let hd = e / nh;
        let scale = 1.0 / (hd as f32).sqrt();
        let d = self.store.data();
        let wpe = &d[self.wpe.clone()];
        let rows = t - logits_from.min(t - 1);
        // Take scratch out of the shared slot for the duration of this call.
        let mut scratch = FORWARD_SCRATCH
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .unwrap_or_default();
        let out_val = {
            let ForwardScratch {
                x,
                projection,
                act,
                ff_act,
                anc_data,
                anc_ranges,
                counters,
            } = &mut scratch;
            // Flat ancestor chains (root..=self) within the batch.
            anc_data.clear();
            anc_ranges.clear();
            anc_ranges.reserve(t);
            let mut max_depth = 0usize;
            for i in 0..t {
                let mut start = anc_data.len();
                if let Some(p) = parents.map_or_else(|| i.checked_sub(1), |parents| parents[i]) {
                    assert!(p < i, "parent must precede child");
                    let (ps, pe) = anc_ranges[p];
                    // Extend the previous path in place when its range reaches
                    // the end of the buffer. Earlier ranges remain valid.
                    if pe == start {
                        start = ps;
                    } else {
                        anc_data.extend_from_within(ps..pe);
                    }
                }
                anc_data.push(i);
                let end = anc_data.len();
                max_depth = max_depth.max(end - start);
                anc_ranges.push((start, end));
            }
            let max_ctx = past + max_depth;
            let x_slice = scratch_prefix(x, t * e);
            // QKV is consumed by attention, FFN output by activation quantization,
            // and logits by the caller. Team barriers separate these phases.
            let logits_len = rows * vsz;
            let work = scratch_prefix(projection, (t * qkv_dim).max(t * fc_out).max(logits_len));

            let save_n = save_kv_prefix.min(t);
            if save_n > 0 {
                cache.extend_for_forward(past + save_n, kv_dim);
            }
            type KvLayerView<'a> = (&'a [f32], &'a [f32], SendMutPtr<f32>, SendMutPtr<f32>);
            let kv_views: Vec<KvLayerView<'_>> = cache
                .k
                .iter_mut()
                .zip(cache.v.iter_mut())
                .map(|(kb, vb)| {
                    let (kp, ks) = kb.split_at_mut(past * kv_dim);
                    let (vp, vs) = vb.split_at_mut(past * kv_dim);
                    (
                        &*kp,
                        &*vp,
                        SendMutPtr(ks.as_mut_ptr()),
                        SendMutPtr(vs.as_mut_ptr()),
                    )
                })
                .collect();

            // Even when only the final logits are requested, earlier layers
            // project the full prompt. AVX2 can consume shifted rows in both
            // the batched layers and the single-row tail of the final layer.
            // Keep short prompts on the paired 1x32 output kernel until
            // four 3-row tiles amortize the single-row tail cost.
            #[cfg(target_arch = "x86_64")]
            let shift_tail = t >= 12 && crate::kernels::has_avx2_fma();
            #[cfg(not(target_arch = "x86_64"))]
            let shift_tail = false;
            let shift = (rows >= 2 || shift_tail)
                && crate::kernels::activation_qmax() == 63
                && matches!(self.wte_t_w, WeightMatrix::Q8(_))
                && self.weight_layers.iter().all(|l| {
                    [&l.attn_w, &l.proj_w, &l.fc_w, &l.fc2_w]
                        .iter()
                        .all(|w| matches!(w, WeightMatrix::Q8(_)))
                });
            let (raw_act_qp, raw_act_sp, e_kpad, e_groups) =
                act.0.get_mut().prepare_for_team(t, e, shift);
            let (raw_ff_qp, raw_ff_sp, ff_kpad, ff_groups) =
                ff_act.0.get_mut().prepare_for_team(t, n_ff, shift);
            let act_qp = SendMutPtr(raw_act_qp);
            let act_sp = SendMutPtr(raw_act_sp);
            let ff_qp = SendMutPtr(raw_ff_qp);
            let ff_sp = SendMutPtr(raw_ff_sp);

            let need_counters = self.layers.len() * 6 + 4;
            if counters.len() < need_counters {
                counters.resize_with(need_counters, || AtomicUsize::new(0));
            }
            for c in &mut counters[..need_counters] {
                *c.get_mut() = 0;
            }
            let counters_ref: &[AtomicUsize] = &counters[..need_counters];

            let xp = SendMutPtr(x_slice.as_mut_ptr());
            let projection_ptr = SendMutPtr(work.as_mut_ptr());
            let anc_data_ref: &[usize] = anc_data;
            let anc_ranges_ref: &[(usize, usize)] = anc_ranges;
            let team_cancelled = AtomicBool::new(sweet_engine::cancel::is_cancelled());
            let cancel_token = sweet_engine::cancel::current();
            let max_threads = team_threads(t, e);
            let n_layers = self.layers.len();
            let total_qkv_blocks = qkv_dim.div_ceil(16);
            let total_e_blocks = e.div_ceil(16);
            let total_fc_blocks = fc_out.div_ceil(16);
            let total_v_blocks = vsz.div_ceil(16);

            let act_ref: &TeamCell<QuantizedRows> = act;
            let ff_act_ref: &TeamCell<QuantizedRows> = ff_act;
            if !team_cancelled.load(Ordering::Relaxed) {
                run_team(max_threads, |tid, threads, barrier| {
                    let (xp, qkvp, ffp, logitsp) =
                        (xp, projection_ptr, projection_ptr, projection_ptr);
                    let (act_qp, act_sp, ff_qp, ff_sp) = (act_qp, act_sp, ff_qp, ff_sp);
                    let mut c_idx = 0usize;
                    let split_rows = |n_rows: usize| -> (usize, usize) {
                        let r0 = tid * n_rows / threads;
                        let r1 = (tid + 1) * n_rows / threads;
                        (r0, r1)
                    };

                    // Token + positional embeddings on `[er0, er1)`, kept hot in
                    // L1d for Layer 0's immediate LN1 + quantization below.
                    let (er0, er1) = split_rows(t);
                    for i in er0..er1 {
                        let tok = tokens[i];
                        let xr = unsafe { std::slice::from_raw_parts_mut(xp.0.add(i * e), e) };
                        match &self.wte {
                            EmbeddingTable::F32(r) => {
                                let wte = &d[r.clone()];
                                let te = &wte[tok as usize * e..][..e];
                                if is_llama {
                                    xr.copy_from_slice(te);
                                } else {
                                    let (as_, ae) = anc_ranges_ref[i];
                                    let pos = (past + (ae - as_) - 1).min(self.cfg.n_positions - 1);
                                    let pe = &wpe[pos * e..][..e];
                                    for j in 0..e {
                                        xr[j] = te[j] + pe[j];
                                    }
                                }
                            }
                            EmbeddingTable::Q8_0(mat) => {
                                if is_llama {
                                    mat.dequantize_row(tok as usize, xr);
                                } else {
                                    let (as_, ae) = anc_ranges_ref[i];
                                    let pos = (past + (ae - as_) - 1).min(self.cfg.n_positions - 1);
                                    let pe = &wpe[pos * e..][..e];
                                    mat.dequantize_row_add(tok as usize, pe, xr);
                                }
                            }
                        }
                    }
                    let mut att_stack = [0.0f32; 1024];
                    let mut att_heap = Vec::new();
                    if e > att_stack.len() {
                        att_heap.resize(e, 0.0);
                    }

                    for (li, (lr, ql)) in self.layers.iter().zip(&self.weight_layers).enumerate() {
                        if li > 0 && team_cancelled.load(Ordering::Relaxed) {
                            break;
                        }
                        let l = self.view(d, lr);
                        let start = if li + 1 == n_layers { t - rows } else { 0 };
                        let active = t - start;

                        // 1) LN1 / RMSNorm1 + int8 quantization of `x[0..t]` -> `act`.
                        // On Layer 0, each worker already owns `x[er0..er1]` in L1d.
                        unsafe {
                            if is_llama {
                                quantize_rms_norm_team(
                                    xp.0, l.ln1_w, eps, e, e_kpad, e_groups, act_qp.0, act_sp.0,
                                    er0, er1, shift,
                                );
                            } else {
                                quantize_layer_norm_team(
                                    xp.0, l.ln1_w, l.ln1_b, eps, e, e_kpad, e_groups, act_qp.0,
                                    act_sp.0, er0, er1, shift,
                                );
                            }
                        }
                        barrier.wait();

                        // 2) QKV projection.
                        let attn_bias = (!is_llama).then_some(l.attn_b);
                        if start > 0 && e.is_multiple_of(16) && qkv_dim.is_multiple_of(16) {
                            let q_blocks = e / 16;
                            let kv_counter = &counters_ref[c_idx];
                            c_idx += 1;
                            unsafe {
                                matmul_weight_team_blocks(
                                    Product {
                                        act: &*act_ref.get(),
                                        w: &ql.attn_w,
                                        bias: attn_bias,
                                        rows: t,
                                        accumulate: false,
                                    },
                                    qkvp.0,
                                    q_blocks..total_qkv_blocks,
                                    threads,
                                    kv_counter,
                                );
                            }
                            barrier.sync_with(tid, || unsafe {
                                (*act_ref.get()).drop_prefix_rows(start);
                            });
                            let q_counter = &counters_ref[c_idx];
                            c_idx += 1;
                            unsafe {
                                matmul_weight_team_blocks(
                                    Product {
                                        act: &*act_ref.get(),
                                        w: &ql.attn_w,
                                        bias: attn_bias,
                                        rows: active,
                                        accumulate: false,
                                    },
                                    qkvp.0.add(start * qkv_dim),
                                    0..q_blocks,
                                    threads,
                                    q_counter,
                                );
                            }
                        } else {
                            let qkv_counter = &counters_ref[c_idx];
                            c_idx += 1;
                            unsafe {
                                matmul_weight_team_blocks(
                                    Product {
                                        act: &*act_ref.get(),
                                        w: &ql.attn_w,
                                        bias: attn_bias,
                                        rows: t,
                                        accumulate: false,
                                    },
                                    qkvp.0,
                                    0..total_qkv_blocks,
                                    threads,
                                    qkv_counter,
                                );
                            }
                        }
                        barrier.wait();

                        // 3) Optional RoPE on `qkv`.
                        if is_llama {
                            for (offset, &(as_, ae)) in anc_ranges_ref[er0..er1].iter().enumerate()
                            {
                                let i = er0 + offset;
                                let pos = past + (ae - as_) - 1;
                                let row = unsafe {
                                    std::slice::from_raw_parts_mut(qkvp.0.add(i * qkv_dim), qkv_dim)
                                };
                                let (q_slice, kv_slice) = row.split_at_mut(e);
                                if i >= start {
                                    apply_rope_interleaved_f32(
                                        q_slice, nh, hd, rope_dim, pos, rope_theta,
                                    );
                                }
                                apply_rope_interleaved_f32(
                                    &mut kv_slice[..kv_dim],
                                    nkv,
                                    hd,
                                    rope_dim,
                                    pos,
                                    rope_theta,
                                );
                            }
                            barrier.wait();
                        }

                        // 4) Parallel KV cache save + L1d-fused causal/tree attention
                        // and immediate per-row int8 quantization into `act`. The QKV
                        // barrier above retired all readers of the previous rows.
                        let (kc, vc, k_save, v_save) = kv_views[li];
                        let qkv_ro = unsafe { std::slice::from_raw_parts(qkvp.0, t * qkv_dim) };
                        let attention = Attention {
                            qkv: qkv_ro,
                            kc,
                            vc,
                            past,
                            e,
                            nh,
                            n_kv_head: nkv,
                            hd,
                            scale,
                        };
                        if save_n > 0 {
                            let (sr0, sr1) = split_rows(save_n);
                            for i in sr0..sr1 {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        qkvp.0.add(i * qkv_dim + e),
                                        k_save.0.add(i * kv_dim),
                                        kv_dim,
                                    );
                                    std::ptr::copy_nonoverlapping(
                                        qkvp.0.add(i * qkv_dim + e + kv_dim),
                                        v_save.0.add(i * kv_dim),
                                        kv_dim,
                                    );
                                }
                            }
                        }
                        let att_counter = &counters_ref[c_idx];
                        c_idx += 1;
                        let att_row: &mut [f32] = if e <= att_stack.len() {
                            &mut att_stack[..e]
                        } else {
                            &mut att_heap[..e]
                        };
                        let mut stack_scores = [0.0f32; 256];
                        let mut heap_scores = Vec::new();
                        let row_scores: &mut [f32] = if max_ctx <= stack_scores.len() {
                            &mut stack_scores[..max_ctx]
                        } else {
                            heap_scores.resize(max_ctx, 0.0);
                            &mut heap_scores
                        };
                        if attention.can_quantize_head64_direct(e_kpad) {
                            let att_step = if active >= 48 { 2 } else { 1 };
                            loop {
                                let i0 = att_counter.fetch_add(att_step, Ordering::Relaxed);
                                if i0 >= active {
                                    break;
                                }
                                let i1 = (i0 + att_step).min(active);
                                for idx in i0..i1 {
                                    // Process longer-context rows first so heavy rows do not trail at the barrier.
                                    let rel = active - 1 - idx;
                                    let row_i = start + rel;
                                    let (as_, ae) = anc_ranges_ref[row_i];
                                    unsafe {
                                        attention.row_quantized(
                                            row_i,
                                            &anc_data_ref[as_..ae],
                                            row_scores,
                                            act_qp.0,
                                            act_sp.0,
                                            rel,
                                            e_kpad,
                                            e_groups,
                                            shift,
                                        );
                                    }
                                }
                            }
                        } else {
                            let att_step = if active >= 32 { 2 } else { 1 };
                            loop {
                                let i0 = att_counter.fetch_add(att_step, Ordering::Relaxed);
                                if i0 >= active {
                                    break;
                                }
                                let i1 = (i0 + att_step).min(active);
                                for idx in i0..i1 {
                                    let rel = active - 1 - idx;
                                    let row_i = start + rel;
                                    let (as_, ae) = anc_ranges_ref[row_i];
                                    attention.row(
                                        row_i,
                                        &anc_data_ref[as_..ae],
                                        att_row,
                                        row_scores,
                                    );
                                    unsafe {
                                        quantize_one_row_team(
                                            att_row, e, e_kpad, e_groups, act_qp.0, act_sp.0, rel,
                                            shift,
                                        );
                                    }
                                }
                            }
                        }
                        barrier.wait();

                        // 5) Project `proj_w` (`act -> x[start..t]`).
                        let proj_counter = &counters_ref[c_idx];
                        c_idx += 1;
                        let x_active_ptr = unsafe { xp.0.add(start * e) };
                        unsafe {
                            matmul_weight_team_blocks(
                                Product {
                                    act: &*act_ref.get(),
                                    w: &ql.proj_w,
                                    bias: (!is_llama).then_some(l.proj_b),
                                    rows: active,
                                    accumulate: true,
                                },
                                x_active_ptr,
                                0..total_e_blocks,
                                threads,
                                proj_counter,
                            );
                        }
                        barrier.wait();

                        // 6) LN2 / RMSNorm2 + int8 quantization of `x[start..t]` -> `act`.
                        let (ar0, ar1) = split_rows(active);
                        unsafe {
                            if is_llama {
                                quantize_rms_norm_team(
                                    x_active_ptr,
                                    l.ln2_w,
                                    eps,
                                    e,
                                    e_kpad,
                                    e_groups,
                                    act_qp.0,
                                    act_sp.0,
                                    ar0,
                                    ar1,
                                    shift,
                                );
                            } else {
                                quantize_layer_norm_team(
                                    x_active_ptr,
                                    l.ln2_w,
                                    l.ln2_b,
                                    eps,
                                    e,
                                    e_kpad,
                                    e_groups,
                                    act_qp.0,
                                    act_sp.0,
                                    ar0,
                                    ar1,
                                    shift,
                                );
                            }
                        }
                        barrier.wait();

                        // 7) FFN up-projection (`fc_w`) + activation + quantization -> `ff_act`.
                        let fc1_counter = &counters_ref[c_idx];
                        c_idx += 1;
                        let up = Product {
                            act: unsafe { &*act_ref.get() },
                            w: &ql.fc_w,
                            bias: (!is_llama).then_some(l.fc_b),
                            rows: active,
                            accumulate: false,
                        };
                        #[cfg(target_arch = "x86_64")]
                        let tiled = !is_llama
                            && n_ff == ff_kpad
                            && unsafe {
                                crate::kernels::project_gelu_tiles(
                                    up,
                                    ffp.0,
                                    ff_qp.0,
                                    ff_sp.0,
                                    shift,
                                    fc1_counter,
                                )
                            };
                        #[cfg(not(target_arch = "x86_64"))]
                        let tiled = false;
                        if !tiled {
                            unsafe {
                                matmul_weight_team_blocks(
                                    up,
                                    ffp.0,
                                    0..total_fc_blocks,
                                    threads,
                                    fc1_counter,
                                );
                            }
                            barrier.wait();
                            unsafe {
                                if is_llama {
                                    quantize_swiglu_team(
                                        ffp.0, n_ff, ff_kpad, ff_groups, ff_qp.0, ff_sp.0, ar0,
                                        ar1, shift,
                                    );
                                } else {
                                    quantize_gelu_groups_team(
                                        ffp.0, n_ff, ff_kpad, ff_groups, ff_qp.0, ff_sp.0, active,
                                        shift, tid, threads,
                                    );
                                }
                            }
                        }
                        barrier.wait();

                        // 8) FFN down-projection `fc2_w` -> `x[start..t]`.
                        let fc2_counter = &counters_ref[c_idx];
                        c_idx += 1;
                        unsafe {
                            matmul_weight_team_blocks(
                                Product {
                                    act: &*ff_act_ref.get(),
                                    w: &ql.fc2_w,
                                    bias: (!is_llama).then_some(l.fc2_b),
                                    rows: active,
                                    accumulate: true,
                                },
                                x_active_ptr,
                                0..total_e_blocks,
                                threads,
                                fc2_counter,
                            );
                        }
                        if tid == 0 && li + 1 < n_layers {
                            let is_canc = in_pool_with(
                                cancel_token.clone(),
                                sweet_engine::cancel::is_cancelled,
                            );
                            if is_canc {
                                team_cancelled.store(true, Ordering::Relaxed);
                            }
                        }
                        barrier.wait();
                    }

                    // Final norm + LM head projection on the requested `rows`.
                    if !team_cancelled.load(Ordering::Relaxed) {
                        let (lr0, lr1) = split_rows(rows);
                        let src_ptr = unsafe { xp.0.add((t - rows) * e) };
                        unsafe {
                            if is_llama {
                                quantize_rms_norm_team(
                                    src_ptr,
                                    &d[self.lnf_w.clone()],
                                    eps,
                                    e,
                                    e_kpad,
                                    e_groups,
                                    act_qp.0,
                                    act_sp.0,
                                    lr0,
                                    lr1,
                                    shift,
                                );
                            } else {
                                quantize_layer_norm_team(
                                    src_ptr,
                                    &d[self.lnf_w.clone()],
                                    &d[self.lnf_b.clone()],
                                    eps,
                                    e,
                                    e_kpad,
                                    e_groups,
                                    act_qp.0,
                                    act_sp.0,
                                    lr0,
                                    lr1,
                                    shift,
                                );
                            }
                        }
                        barrier.wait();

                        let lm_counter = &counters_ref[c_idx];
                        unsafe {
                            matmul_weight_team_blocks(
                                Product {
                                    act: &*act_ref.get(),
                                    w: &self.wte_t_w,
                                    bias: None,
                                    rows,
                                    accumulate: false,
                                },
                                logitsp.0,
                                0..total_v_blocks,
                                threads,
                                lm_counter,
                            );
                        }
                    }
                });
            }

            cancelled = team_cancelled.load(Ordering::Relaxed);
            if cancelled {
                // The shared workspace may still hold intermediate activations.
                work[..logits_len].fill(0.0);
                // Earlier layers already appended their K/V rows. Restore the
                // cache to the state before this call so a retry does not
                // read those abandoned rows as committed history.
                for layer in 0..cache.k.len() {
                    cache.k[layer].truncate(past * kv_dim);
                    cache.v[layer].truncate(past * kv_dim);
                }
            }
            consume(&work[..logits_len])
        };
        // Keep steady-state memory bounded after unusually large batches,
        // and release scratch buffers immediately under memory pressure.
        if !sweet_engine::system_load::state().high_memory {
            scratch.trim(e, n_ff, qkv_dim.max(fc_out).max(vsz));
            let mut slot = FORWARD_SCRATCH.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(scratch);
            }
        }
        let save_n = save_kv_prefix.min(t);
        if save_n > 0 && !cancelled {
            cache.len = past + save_n;
        }
        out_val
    }
}

/// Runs `f` on a pool worker with the caller's cancellation flag, or with
/// none. The worker may be waiting inside other, cancelled work, whose flag
/// must not apply to `f`.
pub(crate) fn in_pool_with<T>(
    cancel: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    f: impl FnOnce() -> T,
) -> T {
    sweet_engine::cancel::with_current(cancel, f)
}

/// log-softmax value of `idx` within `logits`.
pub fn log_prob(logits: &[f32], idx: usize) -> f32 {
    let (mx, log_sum) = log_normalizer(logits);
    logits[idx] - mx - log_sum
}

pub(crate) fn log_normalizer(logits: &[f32]) -> (f32, f32) {
    log_normalizer_f32(logits)
}

pub fn argmax(logits: &[f32]) -> usize {
    argmax_with_max_f32(logits).0
}

pub(crate) fn argmax_with_max(logits: &[f32]) -> (usize, f32) {
    argmax_with_max_f32(logits)
}

pub(crate) fn log_prob_at_max(logits: &[f32], max_val: f32) -> f32 {
    -log_sum_exp_with_max_f32(logits, max_val)
}

#[cfg(test)]
mod tests {
    use super::{KvCache, gelu_new};

    #[test]
    fn kv_cache_releases_spare_capacity_and_preserves_the_prefix() {
        let mut cache = KvCache {
            k: vec![vec![1.0; 128 * 4]],
            v: vec![vec![2.0; 128 * 4]],
            len: 128,
        };
        cache.extend_for_forward(129, 4);
        cache.len = 129;
        for buf in [&cache.k[0], &cache.v[0]] {
            assert!(buf.capacity() < 256 * 4);
            assert_eq!(&buf[128 * 4..], &[0.0; 4]);
        }
        cache.truncate(8);
        cache.trim_excess(4);
        assert_eq!(cache.k[0], [1.0; 32]);
        assert_eq!(cache.v[0], [2.0; 32]);
        assert!(cache.k[0].capacity() < 128 * 4);
        assert!(cache.v[0].capacity() < 128 * 4);
    }

    #[test]
    fn kv_cache_truncate_handles_empty_and_larger_lengths() {
        let mut empty = KvCache {
            k: Vec::new(),
            v: Vec::new(),
            len: 0,
        };
        empty.truncate(10);
        assert_eq!(empty.len(), 0);
        assert!(empty.is_empty());

        let mut cache = KvCache {
            k: vec![vec![1.0, 2.0, 3.0, 4.0]],
            v: vec![vec![5.0, 6.0, 7.0, 8.0]],
            len: 2,
        };
        cache.truncate(99);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.k[0].len(), 4);
        cache.truncate(1);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.k[0], [1.0, 2.0]);
        assert_eq!(cache.v[0], [5.0, 6.0]);
    }

    #[test]
    fn sigmoid_gelu_matches_tanh_form() {
        let inputs = [
            -12.0f32, -6.0, -3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0, 6.0, 12.0,
        ];
        let mut actual = inputs;
        gelu_new(&mut actual);
        for (x, result) in inputs.into_iter().zip(actual) {
            let expected = 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh());
            assert!(
                (result - expected).abs() < 1e-6,
                "{x}: {result} vs {expected}"
            );
        }
    }
}
