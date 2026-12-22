//! Iterative deepening for live display: the bot's search, valued by expected
//! result rather than points, one resumable pass per depth.

use super::*;

/// Depth recorded for subtrees played out to the end, so later passes reuse them.
pub(super) const FINISHED: i64 = 99;
/// Weight of the score margin: too small to outweigh any difference in results,
/// which is at least 1 in 12! with 12 face-down cards.
const MARGIN: f64 = 1e-12;
/// Positions remembered, about 250 MB, before those saving least work are dropped.
pub(super) const MAX_POSITIONS: usize = 3_500_000;

/// Hand scores remembered, about 150 MB, before starting afresh.
pub(super) const MAX_SCORES: usize = 7_000_000;

/// Long searches would otherwise grow the score cache without end.
pub(super) fn limit_scores() {
    SCORE_CACHE.with(|c| {
        if c.borrow().len() > MAX_SCORES {
            c.take();
        }
    });
}

/// Halve the table, keeping the positions that took the deepest search.
pub(super) fn trim(tt: &mut HashMap<TTKey, TTEntry>) {
    let work = |key: &TTKey, entry: &TTEntry| entry.0.min(36 - key.0.count_ones() as i64) as usize;
    let mut counts = [0usize; 37];
    tt.iter().for_each(|(k, e)| counts[work(k, e)] += 1);
    let (mut least, mut left) = (0, tt.len());
    while left > MAX_POSITIONS / 2 {
        left -= counts[least];
        least += 1;
    }
    // Refilled rather than thinned in place, which would let the table double
    let mut kept = Vec::with_capacity(MAX_POSITIONS / 2); // one size, so its memory is reused
    kept.extend(tt.drain().filter(|(k, e)| work(k, e) >= least));
    tt.extend(kept);
}

/// A finished game's value: 1 win, 0 draw, -1 loss, nudged by the margin.
#[inline]
pub(super) fn result(diff: f64) -> f64 {
    if diff == 0.0 { 0.0 } else { diff.signum() + diff * MARGIN }
}

/// How a position at the depth limit is turned into an expected result.
#[derive(Clone, Copy)]
pub(super) struct Live {
    score_only: bool, // judge by the score so far rather than the bot's evaluation
    spread: (f64, f64), // points worth of doubt: base, and per card left
}

impl Live {
    #[inline]
    pub(super) fn estimate(&self, value: f64, score: f64, cards_left: f64) -> f64 {
        if self.score_only {
            return result(score);
        }
        (value / (self.spread.0 + self.spread.1 * cards_left)).tanh()
    }
}

/// (depth finished, best line, [(marker, value, whether exact)], done, nodes)
type Pass = (i64, Vec<(usize, usize)>, Vec<((usize, usize), f64, bool)>, bool, u64);

#[pyclass]
pub struct DeepSearch {
    ctx: HCtx,
    root: (usize, u64, u64, u32, u8, u32, u8, usize),
    depth: i64,
    moves: Vec<(usize, bool)>, // (cell, face-down), best first
    every_move: bool,
}

#[pymethods]
impl DeepSearch {
    /// `spread` None keeps the bot's own points scale. `every_move` values each
    /// root move in full, rather than only far enough to rule it out.
    #[new]
    #[pyo3(signature = (cells, cell, rows, cols, mi, mk, oi, ok, unknowns, params, resolution_cap,
        spread, score_only=false, every_move=true))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        cells: Vec<i64>, cell: usize, rows: u64, cols: u64, mi: u32, mk: u8, oi: u32, ok: u8,
        unknowns: Vec<i64>, mut params: Vec<f64>, resolution_cap: usize, spread: Option<(f64, f64)>,
        score_only: bool, every_move: bool,
    ) -> PyResult<Self> {
        if spread.is_some() && !params.is_empty() {
            params[0] = 1.0 + 36.0 * MARGIN; // value_bound
        }
        let (mut ctx, nu) = new_hctx(cells, unknowns, &params, None)?;
        ctx.p.resolution_cap = resolution_cap;
        ctx.live = spread.map(|spread| Live { score_only, spread });
        let moves = ctx.ordered(cell, rows, cols, mi, mk, oi, ok, nu);
        Ok(DeepSearch { ctx, root: (cell, rows, cols, mi, mk, oi, ok, nu), depth: 0, moves, every_move })
    }

    /// Search one ply deeper. None if `secs` ran out first: call again to carry on.
    fn deepen(&mut self, py: Python<'_>, secs: f64) -> Option<Pass> {
        py.detach(|| {
            limit_scores();
            let (_, rows, cols, mi, mk, oi, ok, nu) = self.root;
            let ctx = &mut self.ctx;
            ctx.deadline = Some(Instant::now() + Duration::from_secs_f64(secs));
            ctx.aborted = false;
            let bound = ctx.p.value_bound;
            let depth = self.depth + 1;
            let mut alpha = -bound;
            let mut values = Vec::with_capacity(self.moves.len());
            let mut done = true;
            for &(t, fd) in &self.moves {
                let floor = if self.every_move { -bound } else { alpha };
                ctx.estimated = false;
                let v = ctx.child_value(t, fd, rows, cols, mi, mk, oi, ok, nu, depth, floor, bound);
                if ctx.aborted {
                    return None;
                }
                done &= !ctx.estimated;
                values.push((t, fd, v, !ctx.estimated && v > floor));
                alpha = alpha.max(v);
            }
            self.depth = depth;
            values.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap().then(a.0.cmp(&b.0)));
            self.moves = values.iter().map(|v| (v.0, v.1)).collect();
            let at = |t: usize| (t / 6, t % 6);
            let line = self.line().into_iter().map(at).collect();
            let moves = values.iter().map(|&(t, _, v, exact)| (at(t), v, exact)).collect();
            Some((depth, line, moves, done, self.ctx.nodes))
        })
    }
}

impl DeepSearch {
    /// Expected play, up to the first face-down card taken.
    fn line(&self) -> Vec<usize> {
        let (_, mut rows, _, mut mi, mut mk, mut oi, mut ok, _) = self.root;
        let (mut t, mut face_down) = self.moves[0];
        let mut out = Vec::new();
        loop {
            out.push(t);
            if face_down {
                return out;
            }
            rows |= 1 << t;
            let card = self.ctx.cells[t];
            (mi, mk, oi, ok) = (oi, ok, mi | card as u32, mk + (card == 0) as u8);
            match self.ctx.tt.get(&(rows, t as u8, mi, mk, oi, ok)) {
                Some(&(_, _, _, best)) if best < 36 => t = best,
                _ => return out,
            }
            face_down = self.ctx.cells[t] < 0;
        }
    }
}

/// The bot's evaluation of a position in points, unsearched, for its mover.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub fn leaf_value(
    cells: Vec<i64>, cell: usize, rows: u64, cols: u64, mi: u32, mk: u8, oi: u32, ok: u8,
    unknowns: Vec<i64>, params: Vec<f64>,
) -> PyResult<f64> {
    let (ctx, nu) = new_hctx(cells, unknowns, &params, None)?;
    let n = legal(cell, rows, cols, &mut [0usize; 10]);
    Ok(ctx.eval_leaf(mi, mk, oi, ok, rows, nu, n))
}
