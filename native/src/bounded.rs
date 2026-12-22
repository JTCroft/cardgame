//! Experimental exact solver that prunes face-down moves on interval bounds.
//!
//! Every resolution of a face-down card carries a sound [lo, hi]. Probing one
//! reply per resolution lowers its hi; the summed intervals then cut the move
//! or narrow the window each resolution is searched in. Each idea has its own
//! switch so it can be measured alone. Not used by best_move.

use super::*;
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default, Clone, Copy)]
pub(super) struct FastHasher(u64);

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 32
    }
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.write_u64(b as u64));
    }
    fn write_u8(&mut self, v: u8) {
        self.write_u64(v as u64);
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(23) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

pub(super) type FastMap<K, T> = HashMap<K, T, BuildHasherDefault<FastHasher>>;

/// What is proven about a node, in its mover's perspective, and its best move.
#[derive(Clone, Copy)]
pub(super) struct Entry {
    pub(super) lo: V,
    pub(super) hi: V,
    pub(super) best: u8,
}

pub(super) const NO_MOVE: u8 = 255;
pub(super) const UNKNOWN: Entry = Entry { lo: V(-(1 << 45), 0), hi: INF, best: NO_MOVE };

/// A decision node: marker, taken cells, both hands, face-down cards left.
#[derive(Clone, Copy)]
pub(super) struct Node {
    pub(super) cell: usize,
    pub(super) rows: u64,
    pub(super) cols: u64,
    pub(super) mi: u32,
    pub(super) mk: u8,
    pub(super) oi: u32,
    pub(super) ok: u8,
    pub(super) nu: usize,
}

impl Node {
    /// The opponent's node once the mover takes `card` (0 = king) from `target`.
    #[inline]
    pub(super) fn take(&self, target: usize, card: i64, nu: usize) -> Node {
        Node {
            cell: target,
            rows: self.rows | 1 << target,
            cols: self.cols | col_bit(target),
            mi: self.oi,
            mk: self.ok,
            oi: self.mi | card as u32,
            ok: self.mk + (card == 0) as u8,
            nu,
        }
    }
    #[inline]
    pub(super) fn key(&self) -> IdKey {
        id_key(self.cell, self.rows, self.mi, self.mk, self.oi, self.ok)
    }
    #[inline]
    pub(super) fn cards_left(&self) -> u32 {
        36 - self.rows.count_ones()
    }
}

#[derive(Clone, Copy)]
pub(super) struct Config {
    pub(super) score_bound: i64,  // assumed limit on |score difference|
    pub(super) interior_tt: bool, // keep proven bounds above the gate too
    pub(super) probes: usize,     // rounds of single-reply probes over the resolutions
    pub(super) probe_by: u8,      // order resolutions are probed in - see draws_by
    pub(super) search_by: u8,     // order they are searched in full
    pub(super) face_up_probe: bool, // probe a face-up reply even if the best move is face-down
    pub(super) stop_hopeless: bool, // stop probing once probes alone can't cut the move
    pub(super) one_by_one: bool,  // probe then search each resolution, not probe all first
    pub(super) gate_cells: u32,
}

impl Config {
    pub(super) const DEFAULT: Config = Config {
        score_bound: 36, interior_tt: true, probes: 1, probe_by: 0, search_by: 1, face_up_probe: false,
        stop_hopeless: false, one_by_one: false, gate_cells: GATE_CELLS,
    };
}

#[derive(Default)]
pub(super) struct Stats {
    pub(super) nodes: u64,
    pub(super) chance: u64,       // face-down moves searched above the gate
    pub(super) free_cuts: u64,    // ... cut before any search
    pub(super) probe_cuts: u64,   // ... cut while probing
    pub(super) early_cuts: u64,   // ... cut with resolutions left unsearched
    pub(super) probes: u64,
    pub(super) resolutions: u64,  // resolutions searched in full
    pub(super) cuts: u64,         // decision nodes cut above the gate
    pub(super) gates: u64,        // small subtrees solved in one go by solve_refine
    pub(super) first_cuts: u64,   // ... by the first move tried
}

/// A face-down move as the search met it, kept to be replayed.
#[derive(Clone, Copy)]
pub(super) struct Sample {
    node: Node,
    target: usize,
    unknowns: [i64; 12],
    alpha: V,
    beta: V,
}

/// (step, resolution, summed lo, summed hi, nodes so far)
pub(super) type Event = (&'static str, usize, (i64, i64), (i64, i64), u64);

/// Fixes the order at the next face-down move only, and logs how it's bounded.
#[derive(Default)]
pub(super) struct Focus {
    order: Option<[usize; 12]>,
    log: Vec<Event>,
}

pub(super) struct BCtx {
    pub(super) cells: [i64; 36],
    pub(super) unknowns: [i64; 12],
    pub(super) deadline: Option<Instant>,
    pub(super) cfg: Config,
    pub(super) aborted: bool,
    pub(super) trunc: bool, // the subtree just searched hit the depth cutoff
    pub(super) table: FastMap<IdKey, Entry>,
    pub(super) scores: FastMap<u64, i32>,
    pub(super) stats: Stats,
    pub(super) hints: FastMap<IdKey, u8>, // best moves from an earlier solve, for replays
    pub(super) samples: Option<Vec<(u64, Vec<Sample>)>>, // (seen, kept) by cards left
    pub(super) focus: Option<Focus>,
}

#[inline]
pub(super) fn unit(diff: i64, m: i64) -> V {
    V(m * diff.signum(), m * diff)
}

impl BCtx {
    #[inline]
    pub(super) fn tick(&mut self) {
        self.stats.nodes += 1;
        if self.stats.nodes & 0x3ff == 0 && self.deadline.is_some_and(|d| Instant::now() >= d) {
            self.aborted = true;
        }
    }

    #[inline]
    fn score(&mut self, hand: u32, kings: u8) -> i64 {
        let key = hand as u64 | (kings as u64) << 32;
        *self.scores.entry(key).or_insert_with(|| score_dp(hand, kings)) as i64
    }

    /// Proven [lo, hi] of a node without searching it, in its mover's view.
    #[inline]
    pub(super) fn known(&self, n: &Node) -> (V, V) {
        let m = FACT[n.nu];
        let mut hi = unit(self.cfg.score_bound, m);
        let mut lo = hi.neg();
        if self.cfg.interior_tt {
            if let Some(e) = self.table.get(&n.key()) {
                lo = lo.max(e.lo);
                hi = hi.min(e.hi);
            }
        }
        (lo, hi)
    }

    #[inline]
    pub(super) fn leaf(&mut self, n: &Node) -> V {
        let diff = self.score(n.mi, n.mk) - self.score(n.oi, n.ok);
        unit(diff, FACT[n.nu])
    }

    pub(super) fn best_known(&self, n: &Node) -> u8 {
        let key = n.key();
        match self.table.get(&key) {
            Some(e) if e.best != NO_MOVE => e.best,
            _ if self.hints.is_empty() => NO_MOVE,
            _ => self.hints.get(&key).copied().unwrap_or(NO_MOVE),
        }
    }

    /// Resolution order: 0 as dealt, 1 widest bounds, 2 best draw for the mover
    /// first, 3 worst, 4 worst if nearer failing low than high, else best.
    fn draws_by(&mut self, by: u8, n: &Node, lo: &[V; 12], hi: &[V; 12], low: bool) -> [usize; 12] {
        let mut order: [usize; 12] = std::array::from_fn(|i| i);
        let draws = &mut order[..n.nu];
        if by == 1 {
            draws.sort_by_key(|&i| lo[i].sub(hi[i]));
        } else if by > 1 {
            let mut gain = [0i64; 12];
            for i in 0..n.nu {
                let card = self.unknowns[i];
                let king = (card == 0) as u8;
                gain[i] = self.score(n.mi | card as u32, n.mk + king)
                    + self.score(n.oi | card as u32, n.ok + king);
            }
            let sign = if by == 3 || by == 4 && low { 1 } else { -1 };
            draws.sort_by_key(|&i| sign * gain[i]);
        }
        order
    }

    /// Reservoir-sample face-down moves, evenly by cards left.
    fn sample(&mut self, sample: Sample) {
        const KEEP: usize = 6;
        let roll = hint_hash(&sample.node.key()).wrapping_add(self.stats.nodes).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 16;
        if let Some(strata) = self.samples.as_mut() {
            let (seen, kept) = &mut strata[sample.node.cards_left() as usize];
            *seen += 1;
            if kept.len() < KEEP {
                kept.push(sample);
            } else if ((roll % *seen) as usize) < KEEP {
                kept[(roll % *seen) as usize] = sample;
            }
        }
    }

    pub(super) fn draw(&mut self, i: usize, nu: usize) -> i64 {
        let card = self.unknowns[i];
        self.unknowns.copy_within(i + 1..nu, i);
        card
    }

    pub(super) fn undraw(&mut self, i: usize, nu: usize, card: i64) {
        self.unknowns.copy_within(i..nu - 1, i + 1);
        self.unknowns[i] = card;
    }

    /// Unordered search below the gate; its results aren't cached per node.
    pub(super) fn plain(&mut self, n: &Node, mut alpha: V, beta: V) -> V {
        self.tick();
        if self.aborted {
            return alpha;
        }
        let mut buf = [0usize; 10];
        let count = legal(n.cell, n.rows, n.cols, &mut buf);
        if count == 0 {
            return self.leaf(n);
        }
        let mut best = INF.neg();
        for &t in &buf[..count] {
            let card = self.cells[t];
            let v = if card < 0 {
                self.plain_chance(n, t, alpha, beta)
            } else {
                self.plain(&n.take(t, card, n.nu), beta.neg(), alpha.neg()).neg()
            };
            if v > best {
                best = v;
                if v >= beta {
                    return v;
                }
                alpha = alpha.max(v);
            }
        }
        best
    }

    fn plain_chance(&mut self, n: &Node, t: usize, alpha: V, beta: V) -> V {
        let m = FACT[n.nu - 1];
        let hi = unit(self.cfg.score_bound, m);
        let lo = hi.neg();
        let mut done = V(0, 0);
        for i in 0..n.nu {
            let rem = (n.nu - 1 - i) as i64;
            let (rest_lo, rest_hi) = (V(lo.0 * rem, lo.1 * rem), V(hi.0 * rem, hi.1 * rem));
            let a = alpha.sub(done).sub(rest_hi);
            let b = beta.sub(done).sub(rest_lo);
            let card = self.draw(i, n.nu);
            let r = self.plain(&n.take(t, card, n.nu - 1), b.neg(), a.neg()).neg();
            self.undraw(i, n.nu, card);
            if self.aborted {
                return alpha;
            }
            if r >= b {
                return done.add(r).add(rest_lo);
            }
            if r <= a {
                return done.add(r).add(rest_hi);
            }
            done = done.add(r);
        }
        done
    }

    /// Best move from an earlier pass, then face-up cards by score gain, then
    /// face-down ones.
    pub(super) fn order(&mut self, n: &Node, hint: u8, out: &mut [usize; 10]) -> usize {
        let count = legal(n.cell, n.rows, n.cols, out);
        let mut keyed = [(0i64, 0usize); 10];
        for i in 0..count {
            let t = out[i];
            let card = self.cells[t];
            let rank = if t == hint as usize {
                i64::MIN
            } else if card < 0 {
                i64::MAX
            } else {
                -self.score(n.mi | card as u32, n.mk + (card == 0) as u8)
            };
            keyed[i] = (rank, t);
        }
        keyed[..count].sort_unstable();
        for i in 0..count {
            out[i] = keyed[i].1;
        }
        count
    }

    /// Record what a finished search of `n` in (alpha, beta) proved.
    pub(super) fn store(&mut self, n: &Node, alpha: V, beta: V, v: V, best: u8) {
        if self.aborted {
            return;
        }
        let proven = !self.trunc;
        let e = self.table.entry(n.key()).or_insert(UNKNOWN);
        if best != NO_MOVE {
            e.best = best;
        }
        if proven {
            if v > alpha {
                e.lo = e.lo.max(v);
            }
            if v < beta {
                e.hi = e.hi.min(v);
            }
        }
    }

    fn search(&mut self, n: &Node, mut alpha: V, beta: V, depth: i64) -> V {
        self.tick();
        self.trunc = false;
        if self.aborted {
            return alpha;
        }
        let mut order = [0usize; 10];
        if legal(n.cell, n.rows, n.cols, &mut order) == 0 {
            return self.leaf(n);
        }
        let entry = self.table.get(&n.key()).copied().unwrap_or(UNKNOWN);
        let gate = n.cards_left() <= self.cfg.gate_cells && n.nu <= GATE_UNKNOWNS;
        if gate || self.cfg.interior_tt {
            if entry.lo >= beta || entry.lo == entry.hi {
                return entry.lo;
            }
            if entry.hi <= alpha {
                return entry.hi;
            }
        }
        if gate {
            let v = self.plain(n, alpha, beta);
            self.store(n, alpha, beta, v, NO_MOVE);
            return v;
        }
        if depth == 0 {
            self.trunc = true;
            return self.leaf(n);
        }
        let hint = self.best_known(n);
        let count = self.order(n, hint, &mut order);
        let alpha0 = alpha;
        let mut trunc = false;
        let mut best = INF.neg();
        let mut best_t = NO_MOVE;
        for &t in &order[..count] {
            let v = self.step(n, t, alpha, beta, depth);
            trunc |= self.trunc;
            if v > best {
                best = v;
                best_t = t as u8;
                if v >= beta {
                    self.stats.cuts += 1;
                    self.stats.first_cuts += (t == order[0]) as u64;
                    break;
                }
                alpha = alpha.max(v);
            }
        }
        self.trunc = trunc;
        self.store(n, alpha0, beta, best, best_t);
        best
    }

    /// Value of the mover playing to `t`; leaves self.trunc set for it.
    #[inline]
    fn step(&mut self, n: &Node, t: usize, alpha: V, beta: V, depth: i64) -> V {
        let card = self.cells[t];
        if card < 0 {
            self.chance(n, t, alpha, beta, depth - 1)
        } else {
            self.search(&n.take(t, card, n.nu), beta.neg(), alpha.neg(), depth - 1).neg()
        }
    }

    /// Bound the sum over a face-down card's resolutions from each one's [lo, hi].
    fn chance(&mut self, n: &Node, t: usize, alpha: V, beta: V, depth: i64) -> V {
        self.stats.chance += 1;
        self.trunc = false;
        let nu = n.nu;
        let mut lo = [V(0, 0); 12];
        let mut hi = [V(0, 0); 12];
        let (mut sum_lo, mut sum_hi) = (V(0, 0), V(0, 0));
        for i in 0..nu {
            let child = n.take(t, self.unknowns[i], nu - 1);
            let (l, h) = self.known(&child);
            lo[i] = h.neg();
            hi[i] = l.neg();
            sum_lo = sum_lo.add(lo[i]);
            sum_hi = sum_hi.add(hi[i]);
        }
        if sum_hi <= alpha {
            self.stats.free_cuts += 1;
            return sum_hi;
        }
        if sum_lo >= beta {
            self.stats.free_cuts += 1;
            return sum_lo;
        }
        if self.samples.is_some() {
            let unknowns = self.unknowns;
            self.sample(Sample { node: *n, target: t, unknowns, alpha, beta });
        }
        let mut focus = self.focus.take();
        let forced = focus.as_ref().and_then(|f| f.order);
        let start = self.stats.nodes;
        let mut trunc = false;
        let probing = alpha > INF.neg() && depth > 0;
        let low = sum_hi.sub(alpha) < beta.sub(sum_lo);
        let probe_order = forced.unwrap_or_else(|| self.draws_by(self.cfg.probe_by, n, &lo, &hi, low));
        let mut result = None;
        if probing && !self.cfg.one_by_one {
            // The least the sum can reach if every probe still to come is ideal
            let mut floor = sum_lo;
            for (round, &i) in (0..self.cfg.probes).flat_map(|r| probe_order[..nu].iter().map(move |i| (r, i))) {
                if lo[i] == hi[i] {
                    continue;
                }
                if self.cfg.stop_hopeless && floor > alpha {
                    break;
                }
                self.probe_draw(n, t, i, round, alpha, depth, &lo, &mut hi, &mut sum_hi);
                if self.aborted {
                    return alpha;
                }
                trunc |= self.trunc;
                if round + 1 == self.cfg.probes {
                    floor = floor.sub(lo[i]).add(hi[i]);
                }
                if let Some(f) = focus.as_mut() {
                    f.log.push(("probe", i, (sum_lo.0, sum_lo.1), (sum_hi.0, sum_hi.1), self.stats.nodes - start));
                }
                if sum_hi <= alpha {
                    self.stats.probe_cuts += 1;
                    result = Some(sum_hi);
                    break;
                }
            }
        }
        if result.is_none() {
            let low = sum_hi.sub(alpha) < beta.sub(sum_lo);
            let draws = forced.unwrap_or_else(|| self.draws_by(self.cfg.search_by, n, &lo, &hi, low));
            for (searched, &i) in draws[..nu].iter().enumerate() {
                if lo[i] == hi[i] {
                    continue;
                }
                if probing && self.cfg.one_by_one {
                    self.probe_draw(n, t, i, 0, alpha, depth, &lo, &mut hi, &mut sum_hi);
                    trunc |= self.trunc;
                    if sum_hi <= alpha && !self.aborted {
                        self.stats.probe_cuts += 1;
                        result = Some(sum_hi);
                        break;
                    }
                }
                let (rest_lo, rest_hi) = (sum_lo.sub(lo[i]), sum_hi.sub(hi[i]));
                let a = alpha.sub(rest_hi);
                let b = beta.sub(rest_lo);
                self.stats.resolutions += 1;
                let card = self.draw(i, nu);
                let child = n.take(t, card, nu - 1);
                let r = self.search(&child, b.neg(), a.neg(), depth).neg();
                self.undraw(i, nu, card);
                if self.aborted {
                    return alpha;
                }
                trunc |= self.trunc;
                // Past the window r is only a bound on this resolution
                let (l, h) = (if r <= a { lo[i] } else { r }, if r >= b { hi[i] } else { r });
                sum_lo = rest_lo.add(l);
                sum_hi = rest_hi.add(h);
                lo[i] = l;
                hi[i] = h;
                if let Some(f) = focus.as_mut() {
                    f.log.push(("search", i, (sum_lo.0, sum_lo.1), (sum_hi.0, sum_hi.1), self.stats.nodes - start));
                }
                if r >= b || r <= a {
                    self.stats.early_cuts += (searched + 1 < nu) as u64;
                    result = Some(if r >= b { sum_lo } else { sum_hi });
                    break;
                }
            }
        }
        self.focus = focus;
        self.trunc = trunc;
        result.unwrap_or(sum_lo)
    }

    /// Lower hi[i] by one reply to resolution i, keeping the summed hi in step.
    #[allow(clippy::too_many_arguments)]
    fn probe_draw(
        &mut self, n: &Node, t: usize, i: usize, round: usize, alpha: V, depth: i64, lo: &[V; 12],
        hi: &mut [V; 12], sum_hi: &mut V,
    ) {
        self.trunc = false;
        let rest = sum_hi.sub(hi[i]);
        let card = self.draw(i, n.nu);
        let child = n.take(t, card, n.nu - 1);
        let v = self.probe(&child, round, hi[i].neg(), rest.sub(alpha), depth);
        self.undraw(i, n.nu, card);
        match v {
            Some(v) if !self.aborted && v.neg() < hi[i] => {
                hi[i] = v.neg().max(lo[i]);
                *sum_hi = rest.add(hi[i]);
            }
            _ => self.trunc = false, // nothing learnt, so nothing to distrust
        }
    }

    /// Lower-bound a node by one reply: its `round`-th most promising (the
    /// remembered best move leads). None if that isn't a cheap face-up card.
    fn probe(&mut self, n: &Node, round: usize, alpha: V, beta: V, depth: i64) -> Option<V> {
        if n.cards_left() <= self.cfg.gate_cells && n.nu <= GATE_UNKNOWNS {
            return None;
        }
        let hint = self.best_known(n);
        let mut order = [0usize; 10];
        let count = self.order(n, hint, &mut order);
        if self.cfg.face_up_probe && count > 0 && self.cells[order[0]] < 0 {
            order.copy_within(1..count, 0);
        }
        if count <= round || self.cells[order[round]] < 0 {
            return None;
        }
        self.stats.probes += 1;
        let v = self.step(n, order[round], alpha, beta, depth);
        // One reply only proves a lower bound, and only if it isn't one itself.
        if v <= alpha {
            return None;
        }
        if self.cfg.interior_tt && !self.trunc && !self.aborted {
            let e = self.table.entry(n.key()).or_insert(UNKNOWN);
            e.lo = e.lo.max(v);
            if e.best == NO_MOVE || !self.cfg.face_up_probe {
                e.best = order[round] as u8;
            }
        }
        Some(v)
    }

    pub(super) fn root_pass(&mut self, n: &Node, depth: i64) -> (V, usize, Vec<MoveRow>) {
        let hint = self.best_known(n);
        let mut order = [0usize; 10];
        let count = self.order(n, hint, &mut order);
        let mut best: Option<(V, usize)> = None;
        let mut moves = Vec::with_capacity(count);
        let mut trunc = false;
        for &t in &order[..count] {
            let alpha = best.map_or(INF.neg(), |(v, _)| v.sub(V(0, 1)));
            let v = self.step(n, t, alpha, INF, depth);
            trunc |= self.trunc;
            if self.aborted {
                return (V(0, 0), 0, Vec::new());
            }
            moves.push(((t / 6, t % 6), (v.0, v.1), v > alpha));
            // t orders like its (row, col) marker
            if best.is_none_or(|b| (v, t) > b) {
                best = Some((v, t));
            }
        }
        let (v, t) = best.unwrap();
        self.table.entry(n.key()).or_insert(UNKNOWN).best = t as u8;
        self.trunc = trunc;
        (v, t, moves)
    }
}

type Solved = (Option<(usize, usize)>, (i64, i64), Vec<MoveRow>, HashMap<&'static str, u64>);

impl BCtx {
    pub(super) fn new(base: Ctx, cfg: Config) -> BCtx {
        BCtx {
            cells: base.cells,
            unknowns: base.unknowns,
            deadline: base.deadline,
            cfg,
            aborted: false,
            trunc: false,
            table: FastMap::default(),
            scores: FastMap::default(),
            stats: Stats::default(),
            hints: FastMap::default(),
            samples: None,
            focus: None,
        }
    }

    /// Deepen until a pass is exact. Returns its result and the nodes it took.
    fn solve(&mut self, node: &Node, mut depth: i64) -> Option<(V, usize, Vec<MoveRow>, u64, i64)> {
        loop {
            let started = self.stats.nodes;
            if let Some(strata) = self.samples.as_mut() {
                *strata = vec![(0, Vec::new()); 37]; // keep the last pass only
            }
            let (v, t, moves) = self.root_pass(node, depth);
            if self.aborted {
                return None;
            }
            if !self.trunc {
                return Some((v, t, moves, self.stats.nodes - started, depth));
            }
            depth += 1;
        }
    }
}

/// solve_root's result plus search counters, under the switches in Config.
#[pyfunction]
#[pyo3(signature = (cells, cell, rows, cols, mi, mk, oi, ok, unknowns, deadline_secs=None,
    score_bound=36, interior_tt=true, probes=1, probe_by=0, search_by=1, face_up_probe=false,
    stop_hopeless=false, one_by_one=false, gate_cells=GATE_CELLS, resolve=false))]
#[allow(clippy::too_many_arguments)]
pub fn solve_bounded(
    py: Python<'_>, cells: Vec<i64>, cell: usize, rows: u64, cols: u64, mi: u32, mk: u8, oi: u32,
    ok: u8, unknowns: Vec<i64>, deadline_secs: Option<f64>, score_bound: i64, interior_tt: bool,
    probes: usize, probe_by: u8, search_by: u8, face_up_probe: bool, stop_hopeless: bool,
    one_by_one: bool, gate_cells: u32, resolve: bool,
) -> PyResult<Option<Solved>> {
    let cfg = Config {
        score_bound, interior_tt, probes, probe_by, search_by, face_up_probe, stop_hopeless, one_by_one, gate_cells,
    };
    let mut ctx = BCtx::new(new_ctx(cells, &unknowns, deadline_secs)?, cfg);
    let node = Node { cell, rows, cols, mi, mk, oi, ok, nu: unknowns.len() };
    py.detach(move || {
        if legal(cell, rows, cols, &mut [0usize; 10]) == 0 {
            let v = ctx.leaf(&node);
            return Ok(Some((None, (v.0, v.1), Vec::new(), HashMap::new())));
        }
        let Some((v, t, moves, last, depth)) = ctx.solve(&node, 1) else {
            return Ok(None);
        };
        let s = &ctx.stats;
        let mut stats = HashMap::from([
            ("nodes", s.nodes),
            ("last_pass_nodes", last),
            ("depth", depth as u64),
            ("chance", s.chance),
            ("free_cuts", s.free_cuts),
            ("probe_cuts", s.probe_cuts),
            ("early_cuts", s.early_cuts),
            ("probes", s.probes),
            ("resolutions", s.resolutions),
            ("cuts", s.cuts),
            ("first_cuts", s.first_cuts),
            ("table", ctx.table.len() as u64),
        ]);
        if resolve {
            // Solve again knowing only each node's best move from the first time
            ctx.hints = ctx.table.drain().map(|(k, e)| (k, e.best)).collect();
            match ctx.solve(&node, depth) {
                Some(again) => stats.insert("resolve_nodes", again.3),
                None => return Ok(None),
            };
        }
        Ok(Some((Some((t / 6, t % 6)), (v.0, v.1), moves, stats)))
    })
}

/// Orders tried per face-down move: all of them up to this many, else a sample.
const MAX_ORDERS: usize = 120;
/// Past any line's length, so a replay is never cut short.
const FULL_DEPTH: i64 = 99;

fn orders(nu: usize) -> Vec<[usize; 12]> {
    let base: [usize; 12] = std::array::from_fn(|i| i);
    let total = FACT[nu] as usize;
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    (0..total.min(MAX_ORDERS))
        .map(|k| {
            let mut left: Vec<usize> = (0..nu).collect();
            let mut code = k;
            if total > MAX_ORDERS {
                state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
                code = (state >> 20) as usize % total;
            }
            let mut out = base;
            for i in 0..nu {
                let f = FACT[nu - 1 - i] as usize;
                out[i] = left.remove(code / f % (nu - i));
                code %= f;
            }
            out
        })
        .collect()
}

/// (cards left, face-down cards, outcome, seen in its stratum, nodes per policy,
///  nodes per order tried, alpha, beta, bounding steps under the first policy)
type Replay = (u32, usize, &'static str, u64, Vec<u64>, Vec<u64>, (i64, i64), (i64, i64), Vec<Event>);

/// Replay sampled face-down moves from a solve under each policy (probe_by,
/// search_by, face_up_probe, stop_hopeless, one_by_one) and under many fixed
/// orders, each from the same knowledge: best moves but no bounds.
#[pyfunction]
#[pyo3(signature = (cells, cell, rows, cols, mi, mk, oi, ok, unknowns, policies, max_nodes=50_000, deadline_secs=None))]
#[allow(clippy::too_many_arguments)]
pub fn replay_orders(
    py: Python<'_>, cells: Vec<i64>, cell: usize, rows: u64, cols: u64, mi: u32, mk: u8, oi: u32,
    ok: u8, unknowns: Vec<i64>, policies: Vec<(u8, u8, bool, bool, bool)>, max_nodes: u64,
    deadline_secs: Option<f64>,
) -> PyResult<Option<(Vec<Replay>, u64)>> {
    let config = |&(probe_by, search_by, face_up_probe, stop_hopeless, one_by_one): &(u8, u8, bool, bool, bool)| Config {
        score_bound: 36, interior_tt: true, probes: 1, probe_by, search_by, face_up_probe, stop_hopeless,
        one_by_one, gate_cells: GATE_CELLS,
    };
    let mut ctx = BCtx::new(new_ctx(cells, &unknowns, deadline_secs)?, config(&policies[0]));
    let node = Node { cell, rows, cols, mi, mk, oi, ok, nu: unknowns.len() };
    py.detach(move || {
        ctx.samples = Some(Vec::new());
        if ctx.solve(&node, 1).is_none() {
            return Ok(None);
        }
        let strata = ctx.samples.take().unwrap();
        ctx.hints = ctx.table.drain().map(|(k, e)| (k, e.best)).collect();
        let mut out = Vec::new();
        let mut skipped = 0;
        for (seen, kept) in strata {
            for s in kept {
                let mut run = |cfg: Config, order: Option<[usize; 12]>| {
                    ctx.cfg = cfg;
                    ctx.table = FastMap::default();
                    ctx.unknowns = s.unknowns;
                    ctx.focus = Some(Focus { order, log: Vec::new() });
                    let started = ctx.stats.nodes;
                    let v = ctx.chance(&s.node, s.target, s.alpha, s.beta, FULL_DEPTH);
                    let log = ctx.focus.take().map_or(Vec::new(), |f| f.log);
                    (v, ctx.stats.nodes - started, log, ctx.aborted)
                };
                let (v, cost, log, _) = run(config(&policies[0]), None);
                if cost > max_nodes {
                    skipped += 1;
                    continue;
                }
                let costs = policies.iter().map(|p| run(config(p), None).1).collect();
                let tried: Vec<u64> =
                    orders(s.node.nu).into_iter().map(|o| run(config(&policies[0]), Some(o)).1).collect();
                if run(config(&policies[0]), None).3 {
                    return Ok(None);
                }
                let outcome = if v <= s.alpha { "low" } else if v >= s.beta { "high" } else { "exact" };
                let (a, b) = ((s.alpha.0, s.alpha.1), (s.beta.0, s.beta.1));
                out.push((s.node.cards_left(), s.node.nu, outcome, seen, costs, tried, a, b, log));
            }
        }
        Ok(Some((out, skipped)))
    })
}
