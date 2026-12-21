//! Join the unchanged prefix and suffix around a typo. Only dictionary
//! matches spanning the edit and paths inside the edit need new scores.
use super::{CostLattice, CostPrefix, Extra, NONE, UNKNOWN_CHAR_COST, extra_cost, is_kana};
use crate::dict::{Cursor, Dictionary};

const JOIN_BITS: u32 = 12; // 4096 entries (32 KB, L1d-resident), reused in ViterbiScratch
const JOIN_LEN: usize = 1 << JOIN_BITS;
const JOIN_SHIFT: u32 = 32 - JOIN_BITS;
const VAR_JOIN_BITS: u32 = 10; // 1024 entries (8 KB) for multi-kana edit internal boundaries
const VAR_JOIN_LEN: usize = 1 << VAR_JOIN_BITS;
const VAR_JOIN_SHIFT: u32 = 32 - VAR_JOIN_BITS;

#[derive(Default)]
pub(super) struct Suffix {
    var_epoch: u8,
    base_epoch: u8,
    ready: bool,
    joins: Vec<(u32, i32)>,
    var_joins: Vec<(u32, i32)>,
    // Cheapest cost starting at a byte offset for each left POS id.
    next: Vec<Vec<(u16, i32)>>,
    // Exact lower bound on incoming cost at each base byte offset (indexed by pos / 3).
    left_lb: Vec<i32>,
    // Minimum reverse cost leaving each base byte offset (indexed by pos / 3).
    min_next: Vec<i32>,
    // Suffix minimum of `min_next[k..] + global_min_connection` (`i32::MAX` if unreachable).
    min_right_from: Vec<i32>,
    // Precomputed FST cursors for each 3-byte step of base.text[pos..].
    cursors: Vec<Cursor>,
    crossing: Vec<Vec<(usize, Cursor)>>,
    // Incoming edges at each boundary strictly inside the edit.
    middle: Vec<Vec<(u16, i32)>>,
}

#[inline]
fn insert_min(entries: &mut Vec<(u16, i32)>, id: u16, cost: i32) {
    if let Some((_, old)) = entries.iter_mut().find(|e| e.0 == id) {
        *old = (*old).min(cost);
    } else {
        entries.push((id, cost));
    }
}

#[inline]
fn right(dict: &Dictionary, table: Option<(&[i16], usize)>, rid: u16, next: &[(u16, i32)]) -> i32 {
    if let Some((t, dim)) = table {
        let base = rid as usize * dim;
        let row = &t[base..base + dim];
        let mut best = i32::MAX;
        for &(lid, cost) in next {
            let v = cost + i32::from(row[lid as usize]);
            if v < best {
                best = v;
            }
        }
        best
    } else {
        next.iter()
            .map(|&(lid, cost)| cost + dict.connection(rid, lid))
            .min()
            .unwrap()
    }
}

#[inline]
fn left(dict: &Dictionary, table: Option<(&[i16], usize)>, preds: &[(u16, i32)], lid: u16) -> i32 {
    if let Some((t, dim)) = table {
        let col = lid as usize;
        let mut best = i32::MAX;
        for &(r, c) in preds {
            let v = c + i32::from(t[r as usize * dim + col]);
            if v < best {
                best = v;
            }
        }
        best
    } else {
        preds
            .iter()
            .map(|&(r, c)| c + dict.connection(r, lid))
            .min()
            .unwrap()
    }
}

// A POS id often recurs in hundreds of alternatives around the
// same boundary. Collisions simply recompute the exact minimum.
#[inline]
fn join(
    table: &mut [(u32, i32)],
    shift: u32,
    epoch: u8,
    pos: usize,
    id: u16,
    reverse: bool,
    compute: impl FnOnce() -> i32,
) -> i32 {
    let slot_pos = ((pos / 3) << 1) | usize::from(reverse);
    let key = (u32::from(epoch) << 24) | ((slot_pos as u32) << 16) | u32::from(id);
    let i = (key.wrapping_mul(0x9e37_79b9) >> shift) as usize;
    let slot = &mut table[i];
    if slot.0 != key {
        *slot = (key, compute());
    }
    slot.1
}

impl Suffix {
    pub(super) fn reset(&mut self) {
        self.ready = false;
    }

    fn next_var_epoch(&mut self) -> u8 {
        if self.var_joins.len() < VAR_JOIN_LEN {
            self.var_joins.resize(VAR_JOIN_LEN, (0, 0));
        }
        self.var_epoch = self.var_epoch.wrapping_add(1);
        if self.var_epoch == 0 {
            self.var_joins.fill((0, 0));
            self.var_epoch = 1;
        }
        self.var_epoch
    }

    pub(super) fn record(&mut self, dict: &Dictionary, base: &CostPrefix, lat: &mut CostLattice) {
        self.ready = false;
        let len = base.text.len();
        // Restrict regrouping of costs to short kana paths with only i16
        // dictionary weights and connections, where saturation is impossible.
        if len > 256
            || base.kana_prefix_len != len
            || base.extras.iter().any(|e| i16::try_from(e.4).is_err())
            || len == 0
        {
            return;
        }
        if self.joins.len() < JOIN_LEN {
            self.joins.resize(JOIN_LEN, (0, 0));
        }
        self.base_epoch = self.base_epoch.wrapping_add(1);
        if self.base_epoch == 0 {
            self.joins.fill((0, 0));
            self.base_epoch = 1;
        }
        let epoch = self.base_epoch;

        if self.next.len() <= len {
            self.next.resize_with(len + 1, Vec::new);
        }
        for pos in (0..=len).step_by(3) {
            self.next[pos].clear();
        }
        self.next[len].push((0, 0));

        let n_chars = len / 3;
        self.left_lb.resize(n_chars + 1, 0);
        self.min_next.resize(n_chars + 1, 0);
        self.min_next[n_chars] = 0;

        let table = dict.connection_table_le();
        // Forward costs are already in CostPrefix. Reuse the node slots
        // for the reverse sweep, including the node's own word cost.
        for pos in (0..len).step_by(3).rev() {
            let end = pos + 3; // All is_kana characters have three UTF-8 bytes.
            let mut id = lat.end_head[end];
            while id != NONE {
                let node = &mut lat.nodes[id as usize];
                node.best = node.wcost
                    + join(
                        &mut self.joins,
                        JOIN_SHIFT,
                        epoch,
                        end,
                        node.rid,
                        true,
                        || right(dict, table, node.rid, &self.next[end]),
                    );
                id = lat.end_next[id as usize];
            }
            let slot = &mut self.next[pos];
            let mut id = lat.begin_head[pos];
            while id != NONE {
                let node = &lat.nodes[id as usize];
                slot.push((node.lid, node.best));
                id = lat.begin_next[id as usize];
            }
            slot.sort_unstable();
            slot.dedup_by_key(|e| e.0);
            let mut mn = i32::MAX;
            for &(_, c) in slot.iter() {
                if c < mn {
                    mn = c;
                }
            }
            self.min_next[pos / 3] = mn;
        }

        for pos in (0..=len).step_by(3) {
            let mut lb = i32::MAX;
            for &(r, c) in base.preds_at(pos) {
                let v = c.saturating_add(dict.row_min_connection(r));
                if v < lb {
                    lb = v;
                }
            }
            self.left_lb[pos / 3] = lb;
        }

        let g_min_conn = dict.global_min_connection();
        self.min_right_from.resize(n_chars + 1, i32::MAX);
        let mut suf_min = i32::MAX;
        for k in (0..=n_chars).rev() {
            let mn = self.min_next[k];
            if mn != i32::MAX {
                suf_min = suf_min.min(mn.saturating_add(g_min_conn));
            }
            self.min_right_from[k] = suf_min;
        }

        // Index viable word starts by edit boundary. Each variant visits
        // only prefixes still in the FST, in the same order as the lattice.
        if self.crossing.len() <= n_chars {
            self.crossing.resize_with(n_chars + 1, Vec::new);
        }
        for starts in &mut self.crossing[..=n_chars] {
            starts.clear();
        }
        for pos in (0..len).step_by(3) {
            self.cursors.clear();
            dict.prefix_cursors(&base.text[pos..], &mut self.cursors);
            for (i, &cursor) in self.cursors.iter().enumerate() {
                self.crossing[pos / 3 + i + 1].push((pos, cursor));
            }
        }
        self.ready = true;
    }

    pub(super) fn score(
        &mut self,
        dict: &Dictionary,
        base: &CostPrefix,
        text: &str,
        shared: usize,
        extras: &[Extra],
        upper_bound: i32,
    ) -> Option<i32> {
        if !self.ready || text.len() > 256 || !text[shared..].chars().all(is_kana) {
            return None;
        }
        let tb = &text.as_bytes()[shared..];
        let bb = base.text.as_bytes();
        let max_common = tb.len().min(bb.len());
        let mut common = 0usize;
        while common + 3 <= max_common
            && tb[tb.len() - common - 1] == bb[bb.len() - common - 1]
            && tb[tb.len() - common - 2] == bb[bb.len() - common - 2]
            && tb[tb.len() - common - 3] == bb[bb.len() - common - 3]
        {
            common += 3;
        }
        let cut = text.len() - common;
        let at = |end: usize| base.text.len() - (text.len() - end);
        // shared_len has already checked the prefix's learned edges.
        // All remaining learned words must be entirely in the suffix,
        // with the same positions, POS and context-adjusted costs.
        if !base.extras.is_empty() || !extras.is_empty() {
            let base_cut = at(cut);
            let mut saved = base.extras.iter().filter(|x| x.0 >= base_cut);
            for x in extras.iter().filter(|x| x.end > shared) {
                if x.start < cut
                    || saved.next().copied()
                        != Some((at(x.start), at(x.end), x.lid, x.rid, extra_cost(text, x)))
                {
                    return None;
                }
            }
            if saved.next().is_some() {
                return None;
            }
        }
        let table = dict.connection_table_le();
        let epoch = self.base_epoch;
        let mut best = upper_bound;
        if shared == cut {
            // Deletion: paths breaking exactly at the join are valid too.
            let offset = at(cut);
            let mn = self.min_next[offset / 3];
            for &(rid, cost) in base.preds_at(shared) {
                if cost
                    .saturating_add(mn)
                    .saturating_add(dict.row_min_connection(rid))
                    >= best
                {
                    continue;
                }
                let total = cost
                    + join(
                        &mut self.joins,
                        JOIN_SHIFT,
                        epoch,
                        offset,
                        rid,
                        true,
                        || right(dict, table, rid, &self.next[offset]),
                    );
                if total < best {
                    best = total;
                }
            }
        }
        let width = cut - shared;
        // With at most one new kana there can be no boundary in
        // the edit. Every path consists of a saved prefix, one crossing
        // word, and a saved suffix (or the direct join above).
        let res = if width <= 3 {
            self.bridge::<true>(dict, table, base, text, shared, cut, best)
        } else {
            self.bridge::<false>(dict, table, base, text, shared, cut, best)
        };
        Some(res)
    }

    #[allow(clippy::too_many_arguments)]
    fn bridge<const SINGLE: bool>(
        &mut self,
        dict: &Dictionary,
        table: Option<(&[i16], usize)>,
        base: &CostPrefix,
        text: &str,
        shared: usize,
        cut: usize,
        best: i32,
    ) -> i32 {
        let at = |end: usize| base.text.len() - (text.len() - end);
        let width = if SINGLE { 0 } else { cut - shared };
        if self.middle.len() < width {
            self.middle.resize_with(width, Vec::new);
        }
        for slot in &mut self.middle[..width] {
            slot.clear();
        }
        let base_epoch = self.base_epoch;
        let var_epoch = if !SINGLE { self.next_var_epoch() } else { 0 };
        let g_min_conn = dict.global_min_connection();
        let g_min_cost = dict.global_min_cost();
        let min_right = self.min_right_from[at(cut) / 3];
        let best = std::cell::Cell::new(best);
        let joins = &mut self.joins;
        let var_joins = &mut self.var_joins;
        let next = &self.next;
        let min_next = &self.min_next;
        let left_lbs = &self.left_lb;
        let crossing = self.crossing[shared / 3]
            .iter()
            .map(|&(pos, cursor)| (pos, Some(cursor)));
        let inside = (shared..cut).step_by(3).map(|pos| (pos, None));
        for (pos, prefix_cursor) in crossing.chain(inside) {
            let (before, after) = self.middle.split_at_mut(pos.saturating_sub(shared));
            let (preds, left_lb, use_var) = if SINGLE || pos <= shared {
                (base.preds_at(pos), left_lbs[pos / 3], false)
            } else {
                let p = before.last().unwrap();
                let mut lb = i32::MAX;
                for &(r, c) in p {
                    let v = c.saturating_add(dict.row_min_connection(r));
                    if v < lb {
                        lb = v;
                    }
                }
                (p.as_slice(), lb, true)
            };
            if preds.is_empty() || min_right == i32::MAX {
                continue;
            }
            if SINGLE {
                if i64::from(left_lb)
                    + i64::from(g_min_cost.min(UNKNOWN_CHAR_COST))
                    + i64::from(min_right)
                    >= i64::from(best.get())
                {
                    continue;
                }
            } else if g_min_conn >= 0
                && g_min_cost >= 0
                && i64::from(left_lb)
                    + i64::from(g_min_cost.min(UNKNOWN_CHAR_COST))
                    + i64::from(min_right)
                    >= i64::from(best.get())
            {
                continue;
            }
            let max_w = |len: usize| -> i32 {
                let end = pos + len;
                let tail_lb = if !SINGLE && end < cut {
                    if g_min_conn < 0 || g_min_cost < 0 {
                        return i32::MAX;
                    }
                    i64::from(g_min_conn)
                        + i64::from(g_min_cost.min(UNKNOWN_CHAR_COST))
                        + i64::from(min_right)
                } else {
                    let off3 = at(end) / 3;
                    let mn = min_next[off3];
                    if mn == i32::MAX {
                        return i32::MIN;
                    }
                    i64::from(mn) + i64::from(g_min_conn)
                };
                let limit = i64::from(best.get()) - i64::from(left_lb) - tail_lb;
                if limit > i64::from(i16::MAX) {
                    i32::MAX
                } else if limit <= i64::from(i16::MIN) {
                    i32::MIN
                } else {
                    limit as i32
                }
            };
            let mut visit = |len: usize, lid: u16, rid: u16, wcost: i16| {
                let end = pos + len;
                let w = i32::from(wcost);
                if SINGLE || end >= cut {
                    let offset = at(end);
                    let right_lb =
                        min_next[offset / 3].saturating_add(dict.row_min_connection(rid));
                    if left_lb.saturating_add(w).saturating_add(right_lb) >= best.get() {
                        return;
                    }
                    let incoming = if use_var {
                        join(
                            var_joins,
                            VAR_JOIN_SHIFT,
                            var_epoch,
                            pos,
                            lid,
                            false,
                            || left(dict, table, preds, lid),
                        )
                    } else {
                        join(joins, JOIN_SHIFT, base_epoch, pos, lid, false, || {
                            left(dict, table, preds, lid)
                        })
                    };
                    let cost = incoming + w;
                    if cost.saturating_add(right_lb) >= best.get() {
                        return;
                    }
                    let total = cost
                        + join(joins, JOIN_SHIFT, base_epoch, offset, rid, true, || {
                            right(dict, table, rid, &next[offset])
                        });
                    if total < best.get() {
                        best.set(total);
                    }
                } else {
                    let incoming = if use_var {
                        join(
                            var_joins,
                            VAR_JOIN_SHIFT,
                            var_epoch,
                            pos,
                            lid,
                            false,
                            || left(dict, table, preds, lid),
                        )
                    } else {
                        join(joins, JOIN_SHIFT, base_epoch, pos, lid, false, || {
                            left(dict, table, preds, lid)
                        })
                    };
                    let cost = incoming + w;
                    insert_min(&mut after[end - shared.max(pos) - 1], rid, cost);
                }
            };
            if let Some(cursor) = prefix_cursor {
                let skip = shared - pos;
                // The kana cache includes the two-character prefix and a
                // bitmap of valid third characters, including negative hits.
                if skip <= 6 {
                    dict.typo_prefix_costs_bounded(&text[pos..], skip, max_w, &mut visit);
                    continue;
                }
                dict.prefix_costs_from_cursor_bounded(
                    &text[pos..],
                    skip,
                    cursor,
                    skip,
                    max_w,
                    &mut visit,
                );
            } else {
                dict.typo_prefix_costs_bounded(&text[pos..], 0, max_w, &mut visit);
                if UNKNOWN_CHAR_COST < max_w(3) {
                    visit(
                        3,
                        dict.unknown_id(),
                        dict.unknown_id(),
                        UNKNOWN_CHAR_COST as i16,
                    );
                }
            }
        }
        best.get()
    }
}
