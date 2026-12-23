//! Cube Pruning over the lattice for higher-order `ContextStats` scoring.
//!
//! `weigh_context` scores single-branch alternatives against a fixed Viterbi
//! spine. When two or more ambiguous kanji spans interact across word
//! boundaries (joint 4-gram and kanji co-occurrence dependencies), Cube Pruning
//! explores the joint hypothesis space with a backward-Viterbi heuristic and
//! exact bidirectional rescoring of the top beam candidates.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::dict::PosClass;

use super::super::Converter;
use super::super::context_stats::{ContextStats, append};
use super::{BOS, EOS, Lattice, NONE, with_viterbi_scratch};

const CUBE_WINDOW: i32 = 4_000;
const CUBE_BEAM: usize = 8;
const CUBE_MAX_OUT: usize = 12;
const CUBE_MAX_POPS: usize = 24;
const CUBE_MAX_KANJI: usize = 12;
const ALPHA_4GRAM: f32 = 240.0;
const ALPHA_PAIR: f32 = 240.0;
const MIN_JOINT_GAIN: f32 = 180.0;

const _: () = assert!(CUBE_BEAM * CUBE_MAX_OUT <= 128);

#[derive(Clone, Copy)]
struct CubeHyp {
    score: f32,
    rid: u16,
    last3: [u16; 3],
    last3_len: u8,
    kanji: [u16; CUBE_MAX_KANJI],
    kanji_len: u8,
    node_id: u32,
    prev_hyp: u32,
}

#[derive(Clone, Copy, PartialEq)]
struct CubeItem {
    f_est: f32,
    i: usize,
    j: usize,
}

impl Eq for CubeItem {}

impl Ord for CubeItem {
    fn cmp(&self, other: &Self) -> Ordering {
        other.f_est.total_cmp(&self.f_est)
    }
}

impl PartialOrd for CubeItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Default)]
pub(super) struct CubeScratch {
    bwd: Vec<i32>,
    bwd_lid_tag: Vec<u32>,
    bwd_lid_val: Vec<i32>,
    bwd_rid_tag: Vec<u32>,
    bwd_rid_val: Vec<i32>,
    bwd_succ_lid: Vec<(u16, i32)>,
    bwd_next_tag: u32,
    sorted_out_nodes: Vec<u32>,
    sorted_out_ranges: Vec<(u32, u32)>,
    active_nodes: Vec<u32>,
    scratch_list: Vec<(i32, u32)>,
    node_u16_range: Vec<(u32, u16)>,
    node_kanji_range: Vec<(u32, u16)>,
    u16_arena: Vec<u16>,
    kanji_arena: Vec<u16>,
    tmp_u16: Vec<u16>,
    arena: Vec<CubeHyp>,
    hyps_head: Vec<u32>,
    hyp_next: Vec<u32>,
    in_hyps: Vec<u32>,
    kept: Vec<u32>,
    pq: BinaryHeap<CubeItem>,
    final_hyps: Vec<u32>,
    cand_path: Vec<u32>,
    best_path: Vec<u32>,
    obj_line: Vec<u16>,
    obj_kanji: Vec<u16>,
    obj_spans: Vec<(usize, usize)>,
    adjustments: Vec<(u32, i32)>,
    saved: Vec<(u32, i32)>,
}

impl CubeScratch {
    pub(super) fn trim(&mut self) {
        if self.bwd.capacity() > 4096 {
            self.bwd.clear();
            self.bwd.shrink_to(1024);
            self.node_u16_range.clear();
            self.node_u16_range.shrink_to(1024);
            self.node_kanji_range.clear();
            self.node_kanji_range.shrink_to(1024);
        }
        if self.arena.capacity() > 4096 {
            self.arena.clear();
            self.arena.shrink_to(1024);
            self.hyp_next.clear();
            self.hyp_next.shrink_to(1024);
        }
        if self.u16_arena.capacity() > 4096 {
            self.u16_arena.clear();
            self.u16_arena.shrink_to(1024);
            self.kanji_arena.clear();
            self.kanji_arena.shrink_to(1024);
        }
        if self.sorted_out_nodes.capacity() > 2048 {
            self.sorted_out_nodes.clear();
            self.sorted_out_nodes.shrink_to(512);
        }
    }

    fn prepare_bwd_tags(&mut self, pos_count: usize, span: usize) -> u32 {
        if self.bwd_lid_tag.len() < pos_count {
            self.bwd_lid_tag.resize(pos_count, 0);
            self.bwd_lid_val.resize(pos_count, i32::MAX);
            self.bwd_rid_tag.resize(pos_count, 0);
            self.bwd_rid_val.resize(pos_count, i32::MAX);
        }
        let span_u32 = u32::try_from(span).unwrap_or(u32::MAX);
        if self
            .bwd_next_tag
            .checked_add(span_u32)
            .is_none_or(|end| end == u32::MAX)
        {
            self.bwd_lid_tag.fill(0);
            self.bwd_rid_tag.fill(0);
            self.bwd_next_tag = 1;
        }
        if self.bwd_next_tag == 0 {
            self.bwd_next_tag = 1;
        }
        let first = self.bwd_next_tag;
        self.bwd_next_tag += span_u32;
        first
    }
}

impl Converter {
    /// Runs Cube Pruning over the original dictionary costs to find jointly
    /// superior multi-word kanji paths that single-branch `weigh_context`
    /// misses, and adjusts the lattice node costs when a joint candidate wins.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn cube_refine_context(
        &self,
        lat: &mut Lattice<'_>,
        orig_wcosts: &[i32],
        orig_best: &[i32],
        orig_eos_best: i32,
        stats: &ContextStats,
        ctx_u16: &[u16],
        weigh_path: &[u32],
    ) {
        let len = lat.end_head.len() - 1;
        if len == 0 || orig_eos_best == i32::MAX || weigh_path.is_empty() {
            return;
        }
        let mut cs = with_viterbi_scratch(|scratch| std::mem::take(&mut scratch.cube));
        self.cube_refine_context_inner(
            &mut cs,
            lat,
            orig_wcosts,
            orig_best,
            orig_eos_best,
            stats,
            ctx_u16,
            weigh_path,
            len,
        );
        with_viterbi_scratch(|scratch| scratch.cube = cs);
    }

    #[allow(clippy::too_many_arguments)]
    fn cube_refine_context_inner(
        &self,
        cs: &mut CubeScratch,
        lat: &mut Lattice<'_>,
        orig_wcosts: &[i32],
        orig_best: &[i32],
        orig_eos_best: i32,
        stats: &ContextStats,
        ctx_u16: &[u16],
        weigh_path: &[u32],
        len: usize,
    ) {
        let n_nodes = lat.nodes.len();

        // 1. POS-deduplicated backward Viterbi pass over unmodified dictionary costs.
        cs.bwd.clear();
        cs.bwd.resize(n_nodes, i32::MAX);
        cs.bwd[EOS as usize] = 0;
        let first_tag = cs.prepare_bwd_tags(self.dict.pos_count(), len + 1);
        for end in (1..=len).rev() {
            if lat.end_head[end] == NONE || lat.begin_head[end].is_empty() {
                continue;
            }
            let tag = first_tag + end as u32;
            cs.bwd_succ_lid.clear();
            for nxt in lat.begin_head[end].ids(&lat.extra_links) {
                let bn = cs.bwd[nxt as usize];
                if bn == i32::MAX {
                    continue;
                }
                let lid = lat.nodes[nxt as usize].lid;
                let tail = bn.saturating_add(orig_wcosts[nxt as usize]);
                if cs.bwd_lid_tag[lid as usize] != tag {
                    cs.bwd_lid_tag[lid as usize] = tag;
                    cs.bwd_lid_val[lid as usize] = cs.bwd_succ_lid.len() as i32;
                    cs.bwd_succ_lid.push((lid, tail));
                } else {
                    let idx = cs.bwd_lid_val[lid as usize] as usize;
                    if tail < cs.bwd_succ_lid[idx].1 {
                        cs.bwd_succ_lid[idx].1 = tail;
                    }
                }
            }
            if cs.bwd_succ_lid.is_empty() {
                continue;
            }
            for id in lat.ends_at(end) {
                if id == BOS || id == EOS {
                    continue;
                }
                let rid = lat.nodes[id as usize].rid;
                let best_after = if cs.bwd_rid_tag[rid as usize] == tag {
                    cs.bwd_rid_val[rid as usize]
                } else {
                    let mut best = i32::MAX;
                    if let Some(row) = self.dict.connection_row_le(rid) {
                        for &(lid, tail) in &cs.bwd_succ_lid {
                            let c = tail.saturating_add(i32::from(row[lid as usize]));
                            if c < best {
                                best = c;
                            }
                        }
                    } else {
                        for &(lid, tail) in &cs.bwd_succ_lid {
                            let c = tail.saturating_add(self.dict.connection(rid, lid));
                            if c < best {
                                best = c;
                            }
                        }
                    }
                    cs.bwd_rid_tag[rid as usize] = tag;
                    cs.bwd_rid_val[rid as usize] = best;
                    best
                };
                cs.bwd[id as usize] = best_after;
            }
        }

        // 2. Collect active outgoing nodes per position (margin <= CUBE_WINDOW),
        //    sorted by `orig_wcost + bwd` ascending (Cube Pruning axis 2).
        cs.sorted_out_nodes.clear();
        cs.sorted_out_ranges.clear();
        cs.sorted_out_ranges.resize(len, (0, 0));
        cs.active_nodes.clear();
        let mut ambiguous_kanji_positions = 0usize;
        for pos in 0..len {
            cs.scratch_list.clear();
            let mut kanji_count = 0usize;
            for id in lat.begin_head[pos].ids(&lat.extra_links) {
                let nd = &lat.nodes[id as usize];
                if nd.origin.is_some() {
                    continue;
                }
                let f = orig_best[id as usize];
                let b = cs.bwd[id as usize];
                if f == i32::MAX || b == i32::MAX {
                    continue;
                }
                let margin = f.saturating_add(b).saturating_sub(orig_eos_best);
                if margin <= CUBE_WINDOW {
                    cs.scratch_list
                        .push((orig_wcosts[id as usize].saturating_add(b), id));
                }
            }
            if cs.scratch_list.is_empty() {
                continue;
            }
            cs.scratch_list.sort_unstable();
            if cs.scratch_list.len() > CUBE_MAX_OUT {
                cs.scratch_list.truncate(CUBE_MAX_OUT);
            }
            let start = cs.sorted_out_nodes.len() as u32;
            for &(_, id) in &cs.scratch_list {
                let s = lat.nodes[id as usize].surface();
                if s.chars().any(|c| matches!(c, '\u{4e00}'..='\u{9fff}')) {
                    kanji_count += 1;
                }
                cs.sorted_out_nodes.push(id);
                cs.active_nodes.push(id);
            }
            let end = cs.sorted_out_nodes.len() as u32;
            cs.sorted_out_ranges[pos] = (start, end);
            if kanji_count >= 2 {
                ambiguous_kanji_positions += 1;
            }
        }
        // Single-branch `weigh_context` already covers <= 1 ambiguous kanji span.
        if ambiguous_kanji_positions < 2 {
            return;
        }

        // 3. Precompute normalized UTF-16 chars and kanji IDs for active nodes
        //    only (flat arenas, zero per-node Vec allocations).
        cs.node_u16_range.clear();
        cs.node_u16_range.resize(n_nodes, (0, 0));
        cs.node_kanji_range.clear();
        cs.node_kanji_range.resize(n_nodes, (0, 0));
        cs.u16_arena.clear();
        cs.kanji_arena.clear();
        for &id in &cs.active_nodes {
            cs.tmp_u16.clear();
            append(&mut cs.tmp_u16, lat.nodes[id as usize].surface());
            let u_off = cs.u16_arena.len() as u32;
            let u_len = cs.tmp_u16.len().min(u16::MAX as usize) as u16;
            cs.u16_arena
                .extend_from_slice(&cs.tmp_u16[..u_len as usize]);
            cs.node_u16_range[id as usize] = (u_off, u_len);

            let k_off = cs.kanji_arena.len() as u32;
            for &c in &cs.tmp_u16 {
                let kid = stats.kanji_id(c);
                if kid != 0 {
                    cs.kanji_arena.push(kid);
                }
            }
            let k_len = (cs.kanji_arena.len() as u32 - k_off).min(u16::MAX as u32) as u16;
            cs.node_kanji_range[id as usize] = (k_off, k_len);
        }

        let mut init_last3 = [0u16; 3];
        let init_last3_len = ctx_u16.len().min(3);
        if init_last3_len > 0 {
            init_last3[..init_last3_len]
                .copy_from_slice(&ctx_u16[ctx_u16.len() - init_last3_len..]);
        }
        let mut init_kanji = [0u16; CUBE_MAX_KANJI];
        let mut init_kanji_len = 0usize;
        for &c in ctx_u16 {
            let kid = stats.kanji_id(c);
            if kid != 0 {
                if init_kanji_len == CUBE_MAX_KANJI {
                    init_kanji.copy_within(1..CUBE_MAX_KANJI, 0);
                    init_kanji[CUBE_MAX_KANJI - 1] = kid;
                } else {
                    init_kanji[init_kanji_len] = kid;
                    init_kanji_len += 1;
                }
            }
        }

        let bos_rid = lat.nodes[BOS as usize].rid;
        cs.arena.clear();
        cs.hyp_next.clear();
        cs.hyps_head.clear();
        cs.hyps_head.resize(len + 1, NONE);
        cs.arena.push(CubeHyp {
            score: 0.0,
            rid: bos_rid,
            last3: init_last3,
            last3_len: init_last3_len as u8,
            kanji: init_kanji,
            kanji_len: init_kanji_len as u8,
            node_id: BOS,
            prev_hyp: NONE,
        });
        cs.hyp_next.push(cs.hyps_head[0]);
        cs.hyps_head[0] = 0;

        // 4. Forward Cube Pruning across byte positions 0..len.
        for pos in 0..len {
            let (out_s, out_e) = cs.sorted_out_ranges[pos];
            if cs.hyps_head[pos] == NONE || out_s == out_e {
                continue;
            }
            cs.in_hyps.clear();
            let mut cur = cs.hyps_head[pos];
            while cur != NONE {
                cs.in_hyps.push(cur);
                cur = cs.hyp_next[cur as usize];
            }
            cs.hyps_head[pos] = NONE;
            cs.in_hyps.sort_unstable_by(|&a, &b| {
                cs.arena[a as usize]
                    .score
                    .total_cmp(&cs.arena[b as usize].score)
                    .then_with(|| a.cmp(&b))
            });
            cs.kept.clear();
            for &hid in &cs.in_hyps {
                let h = &cs.arena[hid as usize];
                let dup = cs.kept.iter().any(|&khid| {
                    let k = &cs.arena[khid as usize];
                    k.rid == h.rid
                        && k.last3_len == h.last3_len
                        && k.kanji_len == h.kanji_len
                        && k.last3 == h.last3
                        && k.kanji == h.kanji
                });
                if !dup {
                    cs.kept.push(hid);
                    if cs.kept.len() >= CUBE_BEAM {
                        break;
                    }
                }
            }
            let out_nodes = &cs.sorted_out_nodes[out_s as usize..out_e as usize];
            cs.pq.clear();
            let mut visited = 0u128;
            let eval_est = |arena: &[CubeHyp], kept: &[u32], bwd: &[i32], i: usize, j: usize| {
                let h = &arena[kept[i] as usize];
                let nid = out_nodes[j];
                let nd = &lat.nodes[nid as usize];
                h.score
                    + self.dict.connection(h.rid, nd.lid) as f32
                    + orig_wcosts[nid as usize] as f32
                    + bwd[nid as usize] as f32
            };
            cs.pq.push(CubeItem {
                f_est: eval_est(&cs.arena, &cs.kept, &cs.bwd, 0, 0),
                i: 0,
                j: 0,
            });
            visited |= 1u128;

            let max_pops = CUBE_MAX_POPS.min(cs.kept.len() * out_nodes.len());
            let mut pops = 0usize;
            while let Some(item) = cs.pq.pop() {
                let hid = cs.kept[item.i];
                let nid = out_nodes[item.j];
                let nd = &lat.nodes[nid as usize];
                let h = cs.arena[hid as usize];
                let (u_off, u_len) = cs.node_u16_range[nid as usize];
                let w_u16 = &cs.u16_arena[u_off as usize..u_off as usize + u_len as usize];
                let (k_off, k_len) = cs.node_kanji_range[nid as usize];
                let w_kanji = &cs.kanji_arena[k_off as usize..k_off as usize + k_len as usize];

                let ngram_gain = if !w_u16.is_empty() {
                    stats.score_step(&h.last3[..h.last3_len as usize], w_u16)
                } else {
                    0.0
                };
                let pair_gain = if !w_kanji.is_empty() && h.kanji_len > 0 {
                    stats.connection_ids(w_kanji, &h.kanji[..h.kanji_len as usize])
                } else {
                    0.0
                };
                let new_score = h.score
                    + self.dict.connection(h.rid, nd.lid) as f32
                    + orig_wcosts[nid as usize] as f32
                    - ALPHA_4GRAM * ngram_gain
                    - ALPHA_PAIR * pair_gain;

                let mut new_last3 = [0u16; 3];
                let mut new_last3_len = 0usize;
                let total_c = h.last3_len as usize + w_u16.len();
                let skip = total_c.saturating_sub(3);
                for (idx, &c) in h.last3[..h.last3_len as usize]
                    .iter()
                    .chain(w_u16.iter())
                    .enumerate()
                {
                    if idx >= skip {
                        new_last3[new_last3_len] = c;
                        new_last3_len += 1;
                    }
                }

                let mut new_kanji = h.kanji;
                let mut new_kanji_len = h.kanji_len as usize;
                for &kid in w_kanji {
                    if new_kanji_len == CUBE_MAX_KANJI {
                        new_kanji.copy_within(1..CUBE_MAX_KANJI, 0);
                        new_kanji[CUBE_MAX_KANJI - 1] = kid;
                    } else {
                        new_kanji[new_kanji_len] = kid;
                        new_kanji_len += 1;
                    }
                }

                let new_hid = cs.arena.len() as u32;
                cs.arena.push(CubeHyp {
                    score: new_score,
                    rid: nd.rid,
                    last3: new_last3,
                    last3_len: new_last3_len as u8,
                    kanji: new_kanji,
                    kanji_len: new_kanji_len as u8,
                    node_id: nid,
                    prev_hyp: hid,
                });
                cs.hyp_next.push(cs.hyps_head[nd.end]);
                cs.hyps_head[nd.end] = new_hid;

                pops += 1;
                if pops >= max_pops {
                    break;
                }
                if item.i + 1 < cs.kept.len() {
                    let bit = 1u128 << ((item.i + 1) * CUBE_MAX_OUT + item.j);
                    if visited & bit == 0 {
                        visited |= bit;
                        cs.pq.push(CubeItem {
                            f_est: eval_est(&cs.arena, &cs.kept, &cs.bwd, item.i + 1, item.j),
                            i: item.i + 1,
                            j: item.j,
                        });
                    }
                }
                if item.j + 1 < out_nodes.len() {
                    let bit = 1u128 << (item.i * CUBE_MAX_OUT + item.j + 1);
                    if visited & bit == 0 {
                        visited |= bit;
                        cs.pq.push(CubeItem {
                            f_est: eval_est(&cs.arena, &cs.kept, &cs.bwd, item.i, item.j + 1),
                            i: item.i,
                            j: item.j + 1,
                        });
                    }
                }
            }
        }

        if cs.hyps_head[len] == NONE {
            return;
        }

        // 5. Rescore the top complete joint paths and `weigh_path` with the
        //    exact full-sentence bidirectional `ContextStats` objective.
        cs.final_hyps.clear();
        let mut cur = cs.hyps_head[len];
        while cur != NONE {
            cs.final_hyps.push(cur);
            cur = cs.hyp_next[cur as usize];
        }
        cs.final_hyps.sort_unstable_by(|&a, &b| {
            let sa = cs.arena[a as usize].score
                + self.dict.connection(cs.arena[a as usize].rid, 0) as f32;
            let sb = cs.arena[b as usize].score
                + self.dict.connection(cs.arena[b as usize].rid, 0) as f32;
            sa.total_cmp(&sb)
        });
        cs.final_hyps.truncate(CUBE_BEAM);

        let full_obj = |path: &[u32],
                        obj_line: &mut Vec<u16>,
                        obj_kanji: &mut Vec<u16>,
                        obj_spans: &mut Vec<(usize, usize)>|
         -> (f32, f32, bool) {
            let mut dict_cost = 0i32;
            let mut rid = bos_rid;
            obj_line.clear();
            obj_line.extend_from_slice(ctx_u16);
            let ctx_end = obj_line.len();
            obj_spans.clear();
            let mut has_kanji_diff_ok = true;
            for &id in path {
                let nd = &lat.nodes[id as usize];
                if nd.origin.is_some() {
                    has_kanji_diff_ok = false;
                }
                dict_cost = dict_cost
                    .saturating_add(self.dict.connection(rid, nd.lid))
                    .saturating_add(orig_wcosts[id as usize]);
                rid = nd.rid;
                let s = obj_line.len();
                append(obj_line, nd.surface());
                obj_spans.push((s, obj_line.len()));
            }
            dict_cost = dict_cost.saturating_add(self.dict.connection(rid, 0));

            obj_kanji.clear();
            obj_kanji.extend(obj_line.iter().map(|&c| stats.kanji_id(c)));
            let ngram = stats.score(obj_line, ctx_end);
            let mut pair_total = 0.0f32;
            for &(a, b) in obj_spans.iter() {
                pair_total +=
                    stats.span_connection_ids(obj_kanji, ctx_end, a, b, &obj_kanji[a..b], true);
            }
            let total = dict_cost as f32 - ALPHA_4GRAM * ngram - ALPHA_PAIR * pair_total;
            (total, ngram, has_kanji_diff_ok)
        };

        let (weigh_obj, weigh_ngram, _) = full_obj(
            weigh_path,
            &mut cs.obj_line,
            &mut cs.obj_kanji,
            &mut cs.obj_spans,
        );
        let mut best_obj = weigh_obj;
        let mut found_winner = false;
        let mut old_u16 = Vec::new();
        let mut new_u16 = Vec::new();

        for &hid in &cs.final_hyps {
            cs.cand_path.clear();
            let mut cur = hid;
            while cur != NONE && cs.arena[cur as usize].node_id != BOS {
                cs.cand_path.push(cs.arena[cur as usize].node_id);
                cur = cs.arena[cur as usize].prev_hyp;
            }
            cs.cand_path.reverse();
            if cs.cand_path.as_slice() == weigh_path {
                continue;
            }
            // Protect explicit rule-hinted nodes from statistical overrides.
            if weigh_path
                .iter()
                .any(|&id| lat.nodes[id as usize].hinted && !cs.cand_path.contains(&id))
            {
                continue;
            }
            // Allow content-word kana-to-kanji upgrades while blocking
            // kanji-to-kana downgrades (様->さま) and pure-kana-to-functional
            // kanji drift (ほど->程, いたし->致し).
            let mut wi = 0usize;
            let mut ci = 0usize;
            let mut has_diff = false;
            let mut has_new_kanji = false;
            let mut valid_diffs = true;
            let is_kanji = |c: &u16| (0x4e00..=0x9fff).contains(c);
            while wi < weigh_path.len() || ci < cs.cand_path.len() {
                if wi < weigh_path.len()
                    && ci < cs.cand_path.len()
                    && weigh_path[wi] == cs.cand_path[ci]
                {
                    wi += 1;
                    ci += 1;
                    continue;
                }
                has_diff = true;
                let mut w_end = wi;
                let mut c_end = ci;
                let mut w_pos = if w_end < weigh_path.len() {
                    lat.nodes[weigh_path[w_end] as usize].end
                } else {
                    len
                };
                let mut c_pos = if c_end < cs.cand_path.len() {
                    lat.nodes[cs.cand_path[c_end] as usize].end
                } else {
                    len
                };
                while w_pos != c_pos {
                    if w_pos < c_pos {
                        w_end += 1;
                        if w_end >= weigh_path.len() {
                            break;
                        }
                        w_pos = lat.nodes[weigh_path[w_end] as usize].end;
                    } else {
                        c_end += 1;
                        if c_end >= cs.cand_path.len() {
                            break;
                        }
                        c_pos = lat.nodes[cs.cand_path[c_end] as usize].end;
                    }
                }
                let w_lim = (w_end + 1).min(weigh_path.len());
                let c_lim = (c_end + 1).min(cs.cand_path.len());
                old_u16.clear();
                new_u16.clear();
                for &id in &weigh_path[wi..w_lim] {
                    append(&mut old_u16, lat.nodes[id as usize].surface());
                }
                for &id in &cs.cand_path[ci..c_lim] {
                    append(&mut new_u16, lat.nodes[id as usize].surface());
                }
                let (old_diff, new_diff) = super::trimmed_diff(&old_u16, &new_u16);
                let old_has_kanji = old_diff.iter().any(is_kanji);
                let new_has_kanji = new_diff.iter().any(is_kanji);
                if new_has_kanji {
                    has_new_kanji = true;
                }
                if old_has_kanji && !new_has_kanji {
                    valid_diffs = false;
                    break;
                }
                if !old_has_kanji && new_has_kanji {
                    let introduces_functional_kanji = cs.cand_path[ci..c_lim].iter().any(|&id| {
                        let nd = &lat.nodes[id as usize];
                        self.dict.pos_class(nd.lid) == PosClass::Functional
                            && nd
                                .surface()
                                .chars()
                                .any(|c| matches!(c, '\u{4e00}'..='\u{9fff}'))
                    });
                    if introduces_functional_kanji {
                        valid_diffs = false;
                        break;
                    }
                }
                wi = w_lim;
                ci = c_lim;
            }
            if !has_diff || !has_new_kanji || !valid_diffs {
                continue;
            }
            let (obj, cand_ngram, ok) = full_obj(
                &cs.cand_path,
                &mut cs.obj_line,
                &mut cs.obj_kanji,
                &mut cs.obj_spans,
            );
            if ok && cand_ngram >= weigh_ngram - 1.5 && obj + MIN_JOINT_GAIN < best_obj {
                best_obj = obj;
                cs.best_path.clear();
                cs.best_path.extend_from_slice(&cs.cand_path);
                found_winner = true;
            }
        }

        // 6. Apply winning joint Cube Pruning path onto lattice node costs so
        //    Viterbi, N-best, join_drafts, and Zenz all see it cleanly.
        if !found_winner {
            return;
        }
        let winner = &cs.best_path;
        let current_path_cost = |path: &[u32]| -> i32 {
            let mut cost = 0i32;
            let mut rid = bos_rid;
            for &id in path {
                let nd = &lat.nodes[id as usize];
                cost = cost
                    .saturating_add(self.dict.connection(rid, nd.lid))
                    .saturating_add(nd.wcost);
                rid = nd.rid;
            }
            cost.saturating_add(self.dict.connection(rid, 0))
        };
        let cur_weigh = current_path_cost(weigh_path);
        let cur_win = current_path_cost(winner);
        if cur_win < cur_weigh {
            return;
        }
        // Align `weigh_path` and `winner` into minimal common-boundary differing
        // spans so each span receives only the reduction needed for its own
        // local cost gap, avoiding over-subsidizing cheap words into unscored
        // hybrids.
        let mut wi = 0usize;
        let mut ui = 0usize;
        let mut prev_w_rid = bos_rid;
        let mut prev_u_rid = bos_rid;
        cs.adjustments.clear();
        while wi < weigh_path.len() || ui < winner.len() {
            if wi < weigh_path.len() && ui < winner.len() && weigh_path[wi] == winner[ui] {
                let rid = lat.nodes[weigh_path[wi] as usize].rid;
                prev_w_rid = rid;
                prev_u_rid = rid;
                wi += 1;
                ui += 1;
                continue;
            }
            let w_start = wi;
            let u_start = ui;
            let mut w_end = if wi < weigh_path.len() {
                let e = lat.nodes[weigh_path[wi] as usize].end;
                wi += 1;
                e
            } else {
                len
            };
            let mut u_end = if ui < winner.len() {
                let e = lat.nodes[winner[ui] as usize].end;
                ui += 1;
                e
            } else {
                len
            };
            while w_end != u_end {
                if w_end < u_end {
                    if wi >= weigh_path.len() {
                        return;
                    }
                    w_end = lat.nodes[weigh_path[wi] as usize].end;
                    wi += 1;
                } else {
                    if ui >= winner.len() {
                        return;
                    }
                    u_end = lat.nodes[winner[ui] as usize].end;
                    ui += 1;
                }
            }
            let next_w_lid = weigh_path
                .get(wi)
                .map_or(0, |&id| lat.nodes[id as usize].lid);
            let next_u_lid = winner.get(ui).map_or(0, |&id| lat.nodes[id as usize].lid);
            let include_out = (wi == weigh_path.len() && ui == winner.len())
                || (wi < weigh_path.len() && ui < winner.len() && weigh_path[wi] == winner[ui]);

            let mut c_weigh = 0i32;
            let mut rid = prev_w_rid;
            for &id in &weigh_path[w_start..wi] {
                let nd = &lat.nodes[id as usize];
                c_weigh = c_weigh
                    .saturating_add(self.dict.connection(rid, nd.lid))
                    .saturating_add(nd.wcost);
                rid = nd.rid;
            }
            prev_w_rid = rid;
            if include_out {
                c_weigh = c_weigh.saturating_add(self.dict.connection(rid, next_w_lid));
            }

            let mut c_win = 0i32;
            let mut rid = prev_u_rid;
            for &id in &winner[u_start..ui] {
                let nd = &lat.nodes[id as usize];
                c_win = c_win
                    .saturating_add(self.dict.connection(rid, nd.lid))
                    .saturating_add(nd.wcost);
                rid = nd.rid;
            }
            prev_u_rid = rid;
            if include_out {
                c_win = c_win.saturating_add(self.dict.connection(rid, next_u_lid));
            }

            let gap = c_win.saturating_sub(c_weigh);
            if gap >= 0 {
                let span_need = gap.saturating_add(1);
                let win_seg = &winner[u_start..ui];
                if win_seg.is_empty() {
                    return;
                }
                let k = win_seg.len() as i32;
                let base = span_need / k;
                let rem = span_need % k;
                for (idx, &id) in win_seg.iter().enumerate() {
                    let delta = base + i32::from((idx as i32) < rem);
                    if delta > 0 {
                        cs.adjustments.push((id, delta));
                    }
                }
            }
        }
        let total_delta: i32 = cs
            .adjustments
            .iter()
            .fold(0i32, |acc, &(_, d)| acc.saturating_add(d));
        if cs.adjustments.is_empty()
            || total_delta > CUBE_WINDOW.saturating_mul(cs.adjustments.len() as i32)
        {
            return;
        }
        cs.saved.clear();
        let mut min_start = usize::MAX;
        for &(id, delta) in &cs.adjustments {
            let nd = &mut lat.nodes[id as usize];
            cs.saved.push((id, nd.wcost));
            nd.wcost = nd.wcost.saturating_sub(delta);
            min_start = min_start.min(nd.start);
        }
        lat.dirty_from = lat.dirty_from.min(min_start);
        self.viterbi(lat);
        // Keep the refinement only if Viterbi actually selects `winner`;
        // otherwise revert so an unscored hybrid can never win.
        if self.best_path(lat).as_deref() != Some(winner.as_slice()) {
            for &(id, old_wcost) in &cs.saved {
                lat.nodes[id as usize].wcost = old_wcost;
            }
            lat.dirty_from = lat.dirty_from.min(min_start);
            self.viterbi(lat);
        }
    }
}
