//! Cube Pruning over the lattice for higher-order `ContextStats` scoring.
//!
//! `weigh_context` scores single-branch alternatives against a fixed Viterbi
//! spine. When two or more ambiguous kanji spans interact across word
//! boundaries (joint 4-gram and kanji co-occurrence dependencies), Cube Pruning
//! explores the joint hypothesis space with a backward-Viterbi heuristic and
//! exact bidirectional rescoring of the top beam candidates.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};

use super::super::Converter;
use super::super::context_stats::{ContextStats, append};
use super::{BOS, EOS, Lattice, NONE, active_context_line};

const CUBE_WINDOW: i32 = 4_000;
const CUBE_BEAM: usize = 8;
const CUBE_MAX_OUT: usize = 12;
const CUBE_MAX_POPS: usize = 24;
const CUBE_MAX_KANJI: usize = 12;
const ALPHA_4GRAM: f32 = 240.0;
const ALPHA_PAIR: f32 = 240.0;
const MIN_JOINT_GAIN: f32 = 120.0;

type CubeStateKey = (u16, [u16; 3], u8, [u16; CUBE_MAX_KANJI], u8);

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
        left: &str,
        weigh_path: &[u32],
    ) {
        let len = lat.end_head.len() - 1;
        if len == 0 || orig_eos_best == i32::MAX || weigh_path.is_empty() {
            return;
        }
        let n_nodes = lat.nodes.len();

        // 1. Fast backward Viterbi pass over unmodified dictionary costs.
        let mut bwd = vec![i32::MAX; n_nodes];
        bwd[EOS as usize] = 0;
        for pos in (0..len).rev() {
            for id in lat.begin_head[pos].ids(&lat.extra_links) {
                let nd = &lat.nodes[id as usize];
                let mut best_after = i32::MAX;
                for nxt in lat.begin_head[nd.end].ids(&lat.extra_links) {
                    let bn = bwd[nxt as usize];
                    if bn == i32::MAX {
                        continue;
                    }
                    let c = bn
                        .saturating_add(self.dict.connection(nd.rid, lat.nodes[nxt as usize].lid))
                        .saturating_add(orig_wcosts[nxt as usize]);
                    if c < best_after {
                        best_after = c;
                    }
                }
                bwd[id as usize] = best_after;
            }
        }

        // 2. Collect active outgoing nodes per position (margin <= CUBE_WINDOW),
        //    sorted by `orig_wcost + bwd` ascending (Cube Pruning axis 2).
        let mut sorted_out: Vec<Vec<u32>> = vec![Vec::new(); len];
        let mut active_nodes: Vec<u32> = Vec::with_capacity(64);
        let mut ambiguous_kanji_positions = 0usize;
        let mut scratch_list: Vec<(i32, u32)> = Vec::new();
        for pos in 0..len {
            scratch_list.clear();
            let mut kanji_count = 0usize;
            for id in lat.begin_head[pos].ids(&lat.extra_links) {
                let nd = &lat.nodes[id as usize];
                if nd.origin.is_some() {
                    continue;
                }
                let f = orig_best[id as usize];
                let b = bwd[id as usize];
                if f == i32::MAX || b == i32::MAX {
                    continue;
                }
                let margin = f.saturating_add(b).saturating_sub(orig_eos_best);
                if margin <= CUBE_WINDOW {
                    scratch_list.push((orig_wcosts[id as usize].saturating_add(b), id));
                }
            }
            if scratch_list.is_empty() {
                continue;
            }
            scratch_list.sort_unstable();
            if scratch_list.len() > CUBE_MAX_OUT {
                scratch_list.truncate(CUBE_MAX_OUT);
            }
            for &(_, id) in &scratch_list {
                let s = lat.nodes[id as usize].surface();
                if s.chars().any(|c| matches!(c, '\u{4e00}'..='\u{9fff}')) {
                    kanji_count += 1;
                }
                sorted_out[pos].push(id);
                active_nodes.push(id);
            }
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
        let mut node_u16_range: Vec<(u32, u16)> = vec![(0, 0); n_nodes];
        let mut node_kanji_range: Vec<(u32, u16)> = vec![(0, 0); n_nodes];
        let mut u16_arena: Vec<u16> = Vec::with_capacity(active_nodes.len() * 4);
        let mut kanji_arena: Vec<u16> = Vec::with_capacity(active_nodes.len() * 2);
        let mut tmp_u16 = Vec::with_capacity(16);
        for &id in &active_nodes {
            tmp_u16.clear();
            append(&mut tmp_u16, lat.nodes[id as usize].surface());
            let u_off = u16_arena.len() as u32;
            let u_len = tmp_u16.len().min(u16::MAX as usize) as u16;
            u16_arena.extend_from_slice(&tmp_u16[..u_len as usize]);
            node_u16_range[id as usize] = (u_off, u_len);

            let k_off = kanji_arena.len() as u32;
            for &c in &tmp_u16 {
                let kid = stats.kanji_id(c);
                if kid != 0 {
                    kanji_arena.push(kid);
                }
            }
            let k_len = (kanji_arena.len() as u32 - k_off).min(u16::MAX as u32) as u16;
            node_kanji_range[id as usize] = (k_off, k_len);
        }

        // Initial left context state (matching `weigh_context`'s 8-char context window).
        let context = active_context_line(left);
        let from = context.char_indices().rev().nth(7).map_or(0, |(i, _)| i);
        let mut ctx_u16 = Vec::with_capacity(16);
        append(&mut ctx_u16, &context[from..]);
        let mut init_last3 = [0u16; 3];
        let init_last3_len = ctx_u16.len().min(3);
        if init_last3_len > 0 {
            init_last3[..init_last3_len]
                .copy_from_slice(&ctx_u16[ctx_u16.len() - init_last3_len..]);
        }
        let mut init_kanji = [0u16; CUBE_MAX_KANJI];
        let mut init_kanji_len = 0usize;
        for &c in &ctx_u16 {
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
        let mut arena: Vec<CubeHyp> = Vec::with_capacity(len.min(256) * CUBE_BEAM);
        arena.push(CubeHyp {
            score: 0.0,
            rid: bos_rid,
            last3: init_last3,
            last3_len: init_last3_len as u8,
            kanji: init_kanji,
            kanji_len: init_kanji_len as u8,
            node_id: BOS,
            prev_hyp: NONE,
        });
        let mut hyps_at: Vec<Vec<u32>> = vec![Vec::new(); len + 1];
        hyps_at[0].push(0);

        let mut seen_state: HashSet<CubeStateKey> = HashSet::with_capacity(CUBE_BEAM * 2);
        let mut kept: Vec<u32> = Vec::with_capacity(CUBE_BEAM);
        let mut pq: BinaryHeap<CubeItem> = BinaryHeap::with_capacity(CUBE_MAX_POPS * 2);
        let mut visited: HashSet<(usize, usize)> = HashSet::with_capacity(CUBE_MAX_POPS * 2);

        // 4. Forward Cube Pruning across byte positions 0..len.
        for pos in 0..len {
            if hyps_at[pos].is_empty() || sorted_out[pos].is_empty() {
                continue;
            }
            let mut in_hyps = std::mem::take(&mut hyps_at[pos]);
            in_hyps.sort_unstable_by(|&a, &b| {
                arena[a as usize].score.total_cmp(&arena[b as usize].score)
            });
            seen_state.clear();
            kept.clear();
            for hid in in_hyps {
                let h = &arena[hid as usize];
                if seen_state.insert((h.rid, h.last3, h.last3_len, h.kanji, h.kanji_len)) {
                    kept.push(hid);
                    if kept.len() >= CUBE_BEAM {
                        break;
                    }
                }
            }
            let out_nodes = &sorted_out[pos];
            pq.clear();
            visited.clear();
            let eval_est = |arena: &[CubeHyp], i: usize, j: usize| -> f32 {
                let h = &arena[kept[i] as usize];
                let nid = out_nodes[j];
                let nd = &lat.nodes[nid as usize];
                h.score
                    + self.dict.connection(h.rid, nd.lid) as f32
                    + orig_wcosts[nid as usize] as f32
                    + bwd[nid as usize] as f32
            };
            pq.push(CubeItem {
                f_est: eval_est(&arena, 0, 0),
                i: 0,
                j: 0,
            });
            visited.insert((0, 0));

            let max_pops = CUBE_MAX_POPS.min(kept.len() * out_nodes.len());
            let mut pops = 0usize;
            while let Some(item) = pq.pop() {
                let hid = kept[item.i];
                let nid = out_nodes[item.j];
                let nd = &lat.nodes[nid as usize];
                let h = arena[hid as usize];
                let (u_off, u_len) = node_u16_range[nid as usize];
                let w_u16 = &u16_arena[u_off as usize..u_off as usize + u_len as usize];
                let (k_off, k_len) = node_kanji_range[nid as usize];
                let w_kanji = &kanji_arena[k_off as usize..k_off as usize + k_len as usize];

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

                let new_hid = arena.len() as u32;
                arena.push(CubeHyp {
                    score: new_score,
                    rid: nd.rid,
                    last3: new_last3,
                    last3_len: new_last3_len as u8,
                    kanji: new_kanji,
                    kanji_len: new_kanji_len as u8,
                    node_id: nid,
                    prev_hyp: hid,
                });
                hyps_at[nd.end].push(new_hid);

                pops += 1;
                if pops >= max_pops {
                    break;
                }
                if item.i + 1 < kept.len() && visited.insert((item.i + 1, item.j)) {
                    pq.push(CubeItem {
                        f_est: eval_est(&arena, item.i + 1, item.j),
                        i: item.i + 1,
                        j: item.j,
                    });
                }
                if item.j + 1 < out_nodes.len() && visited.insert((item.i, item.j + 1)) {
                    pq.push(CubeItem {
                        f_est: eval_est(&arena, item.i, item.j + 1),
                        i: item.i,
                        j: item.j + 1,
                    });
                }
            }
        }

        if hyps_at[len].is_empty() {
            return;
        }

        // 5. Rescore the top complete joint paths and `weigh_path` with the
        //    exact full-sentence bidirectional `ContextStats` objective.
        let mut final_hyps = std::mem::take(&mut hyps_at[len]);
        final_hyps.sort_unstable_by(|&a, &b| {
            let sa =
                arena[a as usize].score + self.dict.connection(arena[a as usize].rid, 0) as f32;
            let sb =
                arena[b as usize].score + self.dict.connection(arena[b as usize].rid, 0) as f32;
            sa.total_cmp(&sb)
        });
        final_hyps.truncate(CUBE_BEAM);

        let full_obj = |path: &[u32]| -> (f32, bool) {
            let mut dict_cost = 0i32;
            let mut rid = bos_rid;
            let mut line = Vec::with_capacity(ctx_u16.len() + len);
            line.extend_from_slice(&ctx_u16);
            let ctx_end = line.len();
            let mut word_spans: Vec<(usize, usize)> = Vec::with_capacity(path.len());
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
                let s = line.len();
                append(&mut line, nd.surface());
                word_spans.push((s, line.len()));
            }
            dict_cost = dict_cost.saturating_add(self.dict.connection(rid, 0));

            let ngram = stats.score(&line, ctx_end);
            let mut pair_total = 0.0f32;
            let mut outside = Vec::with_capacity(30);
            for &(a, b) in &word_spans {
                if a == b {
                    continue;
                }
                outside.clear();
                outside.extend_from_slice(&line[a.saturating_sub(15)..a.saturating_sub(1)]);
                if b + 1 < line.len() {
                    outside.extend_from_slice(&line[b + 1..(b + 15).min(line.len())]);
                }
                pair_total += stats.connection(&line[a..b], &outside);
            }
            // Bidirectional pair lift counts each kanji pair from both ends,
            // so halve its weight to keep scale parity with `weigh_context`.
            let total = dict_cost as f32 - ALPHA_4GRAM * ngram - (ALPHA_PAIR * 0.5) * pair_total;
            (total, has_kanji_diff_ok)
        };

        let (weigh_obj, _) = full_obj(weigh_path);
        let mut best_obj = weigh_obj;
        let mut best_path: Option<Vec<u32>> = None;
        let mut cand_path = Vec::with_capacity(weigh_path.len() + 4);

        for hid in final_hyps {
            cand_path.clear();
            let mut cur = hid;
            while cur != NONE && arena[cur as usize].node_id != BOS {
                cand_path.push(arena[cur as usize].node_id);
                cur = arena[cur as usize].prev_hyp;
            }
            cand_path.reverse();
            if cand_path.as_slice() == weigh_path {
                continue;
            }
            // Only accept joint refinements that actually change at least one
            // kanji word (matching `weigh_context`'s kanji guard).
            let has_kanji_change = cand_path.iter().any(|&id| {
                !weigh_path.contains(&id)
                    && lat.nodes[id as usize]
                        .surface()
                        .chars()
                        .any(|c| matches!(c, '\u{4e00}'..='\u{9fff}'))
            });
            if !has_kanji_change {
                continue;
            }
            let (obj, ok) = full_obj(&cand_path);
            if ok && obj + MIN_JOINT_GAIN < best_obj {
                best_obj = obj;
                best_path = Some(cand_path.clone());
            }
        }

        // 6. Apply winning joint Cube Pruning path onto lattice node costs so
        //    Viterbi, N-best, join_drafts, and Zenz all see it cleanly.
        let Some(winner) = best_path else {
            return;
        };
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
        let cur_win = current_path_cost(&winner);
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
        let mut adjustments: Vec<(u32, i32)> = Vec::new();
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
                        adjustments.push((id, delta));
                    }
                }
            }
        }
        let total_delta: i32 = adjustments
            .iter()
            .fold(0i32, |acc, &(_, d)| acc.saturating_add(d));
        if adjustments.is_empty()
            || total_delta > CUBE_WINDOW.saturating_mul(adjustments.len() as i32)
        {
            return;
        }
        let mut saved: Vec<(u32, i32)> = Vec::with_capacity(adjustments.len());
        let mut min_start = usize::MAX;
        for &(id, delta) in &adjustments {
            let nd = &mut lat.nodes[id as usize];
            saved.push((id, nd.wcost));
            nd.wcost = nd.wcost.saturating_sub(delta);
            min_start = min_start.min(nd.start);
        }
        lat.dirty_from = lat.dirty_from.min(min_start);
        self.viterbi(lat);
        // Keep the refinement only if Viterbi actually selects `winner`;
        // otherwise revert so an unscored hybrid can never win.
        if self.best_path(lat).as_deref() != Some(winner.as_slice()) {
            for &(id, old_wcost) in &saved {
                lat.nodes[id as usize].wcost = old_wcost;
            }
            lat.dirty_from = lat.dirty_from.min(min_start);
            self.viterbi(lat);
        }
    }
}
