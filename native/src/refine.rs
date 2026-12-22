//! Experimental best-first exact solver: every node keeps a proven [lo, hi].
//!
//! Asking a node to refine makes it pick a child, pass down the window in which
//! that child still matters, and hand back control once its own bounds have
//! tightened enough - so a face-down card's resolutions take turns, at every
//! level of nesting. Bounds live in the table, so a node resumes where it left
//! off. Not used by best_move.

use super::bounded::*;
use super::*;
use std::sync::Mutex;

#[derive(Clone, Copy)]
struct Rules {
    /// Share of a node's open window to close before returning: 0 returns on
    /// any new bound, 1 only once the node is settled.
    shrink: f64,
    /// Next resolution: 0 widest open window, 1 fewest visits, 2 best
    /// tightening per node spent so far, 3 up as Focus from its first option.
    pick: u8,
    /// Which move to refine next at the root, and below it.
    root_by: Focus,
    move_by: Focus,
    /// Stop once the best move is proven, without its exact value.
    best_only: bool,
}

type Bounds = (V, V);

/// What to refine next among options that still matter, earlier ones on a tie.
#[derive(Clone, Copy)]
enum Focus {
    HighestHigh,
    Average,
    LowestLow,
    HighestLow,
    InOrder,
}

impl Focus {
    fn new(code: u8) -> Focus {
        [Focus::HighestHigh, Focus::Average, Focus::LowestLow, Focus::HighestLow, Focus::InOrder][code.min(4) as usize]
    }

    #[inline]
    fn merit(self, b: Bounds) -> (V, V) {
        match self {
            Focus::HighestHigh => (b.1, b.0),
            Focus::Average => (b.0.add(b.1), b.1),
            Focus::LowestLow => (b.0.neg(), b.1),
            Focus::HighestLow => (b.0, b.1),
            Focus::InOrder => (V(0, 0), V(0, 0)),
        }
    }
}

#[inline]
fn flip(b: Bounds) -> Bounds {
    (b.1.neg(), b.0.neg())
}

#[inline]
fn settled(b: Bounds, alpha: V, beta: V) -> bool {
    b.0 >= beta || b.1 <= alpha || b.0 == b.1
}

/// Size of the part of [lo, hi] still open inside the window.
#[inline]
fn open(b: Bounds, alpha: V, beta: V) -> f64 {
    let (lo, hi) = (b.0.max(alpha), b.1.min(beta));
    // One outcome changing sign outweighs any score margin
    ((hi.0 - lo.0) as f64 * 64.0 + (hi.1 - lo.1) as f64).max(0.0)
}

/// Whether a node that started at `was` has tightened enough to return.
#[inline]
fn enough(was: Bounds, now: Bounds, alpha: V, beta: V, rules: &Rules) -> bool {
    settled(now, alpha, beta)
        || now != was && open(now, alpha, beta) <= open(was, alpha, beta) * (1.0 - rules.shrink)
}

/// Key for the running total of playing to face-down `t`, apart from any node's.
#[inline]
fn chance_key(n: &Node, t: usize) -> IdKey {
    id_key(t + 64, n.rows, n.mi, n.mk, n.oi, n.ok)
}

impl BCtx {
    /// Proven bounds in the node's mover's view; exact if the game is over.
    fn bounds(&mut self, n: &Node) -> Bounds {
        if let Some(e) = self.table.get(&n.key()) {
            let limit = unit(self.cfg.score_bound, FACT[n.nu]);
            return (e.lo.max(limit.neg()), e.hi.min(limit));
        }
        if legal(n.cell, n.rows, n.cols, &mut [0usize; 10]) == 0 {
            let v = self.leaf(n);
            return (v, v);
        }
        self.known(n)
    }

    /// Bounds of the mover playing to `t`, in the mover's view.
    fn move_bounds(&mut self, n: &Node, t: usize) -> Bounds {
        let card = self.cells[t];
        if card >= 0 {
            return flip(self.bounds(&n.take(t, card, n.nu)));
        }
        if let Some(e) = self.table.get(&chance_key(n, t)) {
            return (e.lo, e.hi);
        }
        let mut sum = (V(0, 0), V(0, 0));
        for i in 0..n.nu {
            let b = flip(self.bounds(&n.take(t, self.unknowns[i], n.nu - 1)));
            sum = (sum.0.add(b.0), sum.1.add(b.1));
        }
        sum
    }

    fn refine_move(&mut self, n: &Node, t: usize, alpha: V, beta: V, rules: &Rules) -> Bounds {
        let card = self.cells[t];
        if card < 0 {
            self.refine_chance(n, t, alpha, beta, rules)
        } else {
            flip(self.refine(&n.take(t, card, n.nu), beta.neg(), alpha.neg(), rules))
        }
    }

    /// Tighten a decision node that is still open in (alpha, beta).
    fn refine(&mut self, n: &Node, alpha: V, beta: V, rules: &Rules) -> Bounds {
        self.tick();
        let was = self.bounds(n);
        if self.aborted || settled(was, alpha, beta) {
            return was;
        }
        if n.cards_left() <= self.cfg.gate_cells && n.nu <= GATE_UNKNOWNS {
            let v = self.plain(n, alpha, beta);
            self.trunc = false;
            self.stats.gates += !self.aborted as u64;
            self.store(n, alpha, beta, v, NO_MOVE);
            return self.known(n);
        }
        let mut order = [0usize; 10];
        let hint = self.best_known(n);
        let count = self.order(n, hint, &mut order);
        let mut moves = [(V(0, 0), V(0, 0)); 10];
        for i in 0..count {
            moves[i] = self.move_bounds(n, order[i]);
        }
        let mut now;
        loop {
            let lo = moves[..count].iter().map(|m| m.0).max().unwrap().max(was.0);
            let hi = moves[..count].iter().map(|m| m.1).max().unwrap().min(was.1);
            now = (lo, hi);
            if self.aborted || enough(was, now, alpha, beta, rules) {
                break;
            }
            // A move that can't beat the best proven one is pruned
            let floor = alpha.max(lo);
            let i = self.pick_move(&moves[..count], floor, rules);
            moves[i] = self.refine_move(n, order[i], floor, beta, rules);
        }
        // Bounds are proven even if the search was paused below here
        let best = (0..count).rev().max_by_key(|&i| (moves[i].0, moves[i].1)).unwrap();
        let e = self.table.entry(n.key()).or_insert(UNKNOWN);
        e.lo = e.lo.max(now.0);
        e.hi = e.hi.min(now.1);
        e.best = order[best] as u8;
        now
    }

    /// Which of the moves that could still beat `floor` to refine.
    fn pick_move(&self, moves: &[Bounds], floor: V, rules: &Rules) -> usize {
        let live = (0..moves.len()).rev().filter(|&i| moves[i].1 > floor);
        live.max_by_key(|&i| rules.move_by.merit(moves[i])).expect("an open node has a move that could beat its floor")
    }

    /// Tighten a face-down move: its resolutions take turns, each told the
    /// window in which its value could still settle the sum.
    fn refine_chance(&mut self, n: &Node, t: usize, alpha: V, beta: V, rules: &Rules) -> Bounds {
        self.stats.chance += 1;
        let nu = n.nu;
        let mut each = [(V(0, 0), V(0, 0)); 12];
        let mut sum = (V(0, 0), V(0, 0));
        for i in 0..nu {
            each[i] = flip(self.bounds(&n.take(t, self.unknowns[i], nu - 1)));
            sum = (sum.0.add(each[i].0), sum.1.add(each[i].1));
        }
        let was = sum;
        let mut visits = [0u32; 12];
        let mut rate = [f64::INFINITY; 12];
        while !self.aborted && !enough(was, sum, alpha, beta, rules) {
            let window = |i: usize, each: &[Bounds; 12], sum: Bounds| {
                (alpha.sub(sum.1.sub(each[i].1)), beta.sub(sum.0.sub(each[i].0)))
            };
            let mut choice = (usize::MAX, f64::NEG_INFINITY);
            let mut focus: Option<(V, V)> = None;
            for i in (0..nu).filter(|&i| each[i].0 < each[i].1) {
                if rules.pick > 2 {
                    let merit = Focus::new(rules.pick - 3).merit(each[i]);
                    if focus.is_none_or(|f| merit > f) {
                        focus = Some(merit);
                        choice.0 = i;
                    }
                    continue;
                }
                let (a, b) = window(i, &each, sum);
                let size = open(each[i], a, b);
                let merit = match rules.pick {
                    0 => size,
                    1 => -(visits[i] as f64),
                    _ => rate[i],
                };
                if merit > choice.1 {
                    choice = (i, merit);
                }
            }
            let i = choice.0;
            let (a, b) = window(i, &each, sum);
            let rest = (sum.0.sub(each[i].0), sum.1.sub(each[i].1));
            let before = (open(each[i], a, b), self.stats.nodes);
            let card = self.draw(i, nu);
            let child = n.take(t, card, nu - 1);
            each[i] = flip(self.refine(&child, b.neg(), a.neg(), rules));
            self.undraw(i, nu, card);
            self.stats.resolutions += 1;
            visits[i] += 1;
            rate[i] = (before.0 - open(each[i], a, b)) / (self.stats.nodes - before.1) as f64;
            sum = (rest.0.add(each[i].0), rest.1.add(each[i].1));
        }
        let e = self.table.entry(chance_key(n, t)).or_insert(UNKNOWN);
        *e = Entry { lo: e.lo.max(sum.0), hi: e.hi.min(sum.1), best: NO_MOVE };
        (e.lo, e.hi)
    }

    fn root(&mut self, n: &Node) -> Root {
        let mut order = [0usize; 10];
        let hint = self.best_known(n);
        let count = self.order(n, hint, &mut order);
        let moves = order[..count].iter().map(|&t| (t, self.move_bounds(n, t))).collect();
        Root { moves, done: false }
    }

    /// Refine one root move, or note that the best is known.
    fn refine_root(&mut self, n: &Node, root: &mut Root, rules: &Rules) {
        let moves = &mut root.moves;
        let count = moves.len();
        let lead = lead(moves);
        let top = moves[lead].1 .0;
        let picked = if rules.best_only {
            // Raise the leader or lower its closest rival until they part
            let rival = (0..count).rev().filter(|&i| i != lead).max_by_key(|&i| (moves[i].1 .1, moves[i].1 .0));
            rival.filter(|&r| moves[r].1 .1 > top).map(|r| {
                let wide = |i: usize| open(moves[i].1, INF.neg(), INF);
                if wide(lead) >= wide(r) { lead } else { r }
            })
        } else {
            // Equal moves are valued too, to break ties as solve_root does
            (0..count).rev().filter(|&i| moves[i].1 .1 >= top && moves[i].1 .0 < moves[i].1 .1)
                .max_by_key(|&i| rules.root_by.merit(moves[i].1))
        };
        let Some(i) = picked else {
            root.done = true;
            return;
        };
        let (mut alpha, mut beta) = (top.sub(V(0, 1)), INF);
        if rules.best_only {
            let others = (0..count).filter(|&j| j != i);
            alpha = others.clone().map(|j| moves[j].1 .0).max().unwrap();
            // Never empty, or a result equal to both ends would prove nothing
            beta = others.map(|j| moves[j].1 .1).max().unwrap().max(alpha.add(V(0, 1)));
        }
        let (t, was) = moves[i];
        // A move may be past its window already, yet not be fully valued
        if settled(was, alpha, beta) {
            (alpha, beta) = (INF.neg(), INF);
        }
        let now = self.refine_move(n, t, alpha, beta, rules);
        moves[i].1 = (was.0.max(now.0), was.1.min(now.1));
    }

    /// Forget the bounds furthest from the root until at most half of `cap` remain.
    fn trim(&mut self, cap: usize) {
        if self.scores.len() > deepen::MAX_SCORES {
            self.scores = FastMap::default();
        }
        if self.table.len() <= cap {
            return;
        }
        let mut layers = [0usize; 37];
        self.table.keys().for_each(|k| layers[k.1.count_ones() as usize] += 1);
        let mut kept = 0;
        let cut = layers.iter().position(|&l| { kept += l; kept > cap / 2 }).unwrap_or(37) as u32;
        // Refilled rather than thinned in place, which would let the table double
        let mut kept = Vec::with_capacity(cap / 2);
        kept.extend(self.table.drain().filter(|(k, _)| k.1.count_ones() < cut));
        self.table.extend(kept);
    }

    /// Best play from `n` as far as it's known, ending when a face-down card is
    /// taken as play then depends on the draw.
    fn line(&mut self, n: &Node, first: usize) -> Vec<usize> {
        let (mut n, mut t, mut out) = (*n, first, Vec::new());
        loop {
            out.push(t);
            let card = self.cells[t];
            if card < 0 {
                return out;
            }
            n = n.take(t, card, n.nu);
            let best = self.best_known(&n);
            if best == NO_MOVE {
                return out;
            }
            t = best as usize;
        }
    }
}

struct Root {
    moves: Vec<(usize, Bounds)>, // (cell, bounds), likeliest first
    done: bool,
}

/// The move with the best proven worst case, then the best hope.
fn lead(moves: &[(usize, Bounds)]) -> usize {
    (0..moves.len()).rev().max_by_key(|&i| moves[i].1).unwrap()
}

/// The best move once done, equal ones broken as solve_root does.
fn winner(moves: &[(usize, Bounds)]) -> usize {
    moves.iter().max_by_key(|m| (m.1 .0, m.0)).unwrap().0
}

type Refined = ((usize, usize), Vec<((usize, usize), (i64, i64), (i64, i64))>, HashMap<&'static str, u64>);

/// Best move by refining bounds: (marker, [(marker, lo, hi)], counters). `warm`
/// first runs that many depth-limited passes to learn a move order.
#[pyfunction]
#[pyo3(signature = (cells, cell, rows, cols, mi, mk, oi, ok, unknowns, deadline_secs=None,
    shrink=0.0, pick=0, root_by=0, move_by=4, best_only=false, warm=0, gate_cells=GATE_CELLS, score_bound=36))]
#[allow(clippy::too_many_arguments)]
pub fn solve_refine(
    py: Python<'_>, cells: Vec<i64>, cell: usize, rows: u64, cols: u64, mi: u32, mk: u8, oi: u32,
    ok: u8, unknowns: Vec<i64>, deadline_secs: Option<f64>, shrink: f64, pick: u8, root_by: u8, move_by: u8,
    best_only: bool, warm: i64, gate_cells: u32, score_bound: i64,
) -> PyResult<Option<Refined>> {
    let mut ctx = BCtx::new(new_ctx(cells, &unknowns, deadline_secs)?, Config { gate_cells, score_bound, ..Config::DEFAULT });
    let node = Node { cell, rows, cols, mi, mk, oi, ok, nu: unknowns.len() };
    if legal(cell, rows, cols, &mut [0usize; 10]) == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("no legal moves"));
    }
    let rules = Rules { shrink, pick, root_by: Focus::new(root_by), move_by: Focus::new(move_by), best_only };
    py.detach(move || {
        for depth in 1..=warm {
            ctx.root_pass(&node, depth);
            if ctx.aborted || !ctx.trunc {
                break;
            }
        }
        let mut root = ctx.root(&node);
        while !root.done && !ctx.aborted {
            ctx.refine_root(&node, &mut root, &rules);
        }
        if ctx.aborted {
            return Ok(None);
        }
        let moves = root.moves;
        let best = if best_only { moves[lead(&moves)].0 } else { winner(&moves) };
        let at = |t: usize| (t / 6, t % 6);
        let rows = moves.into_iter().map(|(t, b)| (at(t), (b.0 .0, b.0 .1), (b.1 .0, b.1 .1))).collect();
        let stats = HashMap::from([
            ("nodes", ctx.stats.nodes),
            ("chance", ctx.stats.chance),
            ("resolutions", ctx.stats.resolutions),
            ("table", ctx.table.len() as u64),
        ]);
        Ok(Some((at(best), rows, stats)))
    })
}

/// Passes a BoundSearch first makes to learn a move order, and their time limit.
const WARM_PASSES: i64 = 7;
const WARM_SECS: f64 = 0.5;

/// (best line, [(marker, lo, hi)], done, nodes, bounds held)
type Snapshot = (Vec<(usize, usize)>, Vec<((usize, usize), (i64, i64), (i64, i64))>, bool, u64, usize);

/// A pausable solve_refine. Each step narrows the root moves' proven bounds and
/// leaves its work in a table shared with searches from later positions.
#[pyclass]
pub struct BoundSearch {
    ctx: Arc<Mutex<BCtx>>,
    node: Node,
    unknowns: [i64; 12],
    root: Option<Root>,
    cap: usize,
    rules: Rules,
    slice: f64, // seconds per step, raised if too short to prove anything
}

#[pymethods]
impl BoundSearch {
    #[new]
    #[pyo3(signature = (cells, cell, rows, cols, mi, mk, oi, ok, unknowns, cap, pick=4, root_by=4, move_by=4))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        cells: Vec<i64>, cell: usize, rows: u64, cols: u64, mi: u32, mk: u8, oi: u32, ok: u8,
        unknowns: Vec<i64>, cap: usize, pick: u8, root_by: u8, move_by: u8,
    ) -> PyResult<Self> {
        let ctx = BCtx::new(new_ctx(cells, &unknowns, None)?, Config::DEFAULT);
        let node = Node { cell, rows, cols, mi, mk, oi, ok, nu: unknowns.len() };
        let unknowns = ctx.unknowns;
        let rules = Rules {
            shrink: 0.0, pick, root_by: Focus::new(root_by), move_by: Focus::new(move_by), best_only: false,
        };
        Ok(BoundSearch { ctx: Arc::new(Mutex::new(ctx)), node, unknowns, root: None, cap, rules, slice: 0.0 })
    }

    /// A search from a later position of the same deal, sharing this one's work.
    #[allow(clippy::too_many_arguments)]
    fn later(
        &self, cells: Vec<i64>, cell: usize, rows: u64, cols: u64, mi: u32, mk: u8, oi: u32, ok: u8,
        unknowns: Vec<i64>,
    ) -> PyResult<Self> {
        let fresh = BoundSearch::new(cells, cell, rows, cols, mi, mk, oi, ok, unknowns, self.cap, 0, 0, 4)?;
        let same = {
            let (old, new) = (self.ctx.lock().unwrap(), fresh.ctx.lock().unwrap());
            rows & self.node.rows == self.node.rows
                && (0..36).all(|i| rows >> i & 1 == 1 || old.cells[i] == new.cells[i])
        };
        if !same {
            return Err(pyo3::exceptions::PyValueError::new_err("not a later position of the same deal"));
        }
        Ok(BoundSearch { ctx: self.ctx.clone(), rules: self.rules, ..fresh })
    }

    /// Search for about `secs`, or until the best move and its value are proven.
    fn step(&mut self, py: Python<'_>, secs: f64) -> Snapshot {
        self.slice = self.slice.max(secs);
        let (node, slice, cap, rules) = (self.node, self.slice, self.cap, self.rules);
        let (shared, root, unknowns) = (&self.ctx, &mut self.root, self.unknowns);
        let (snapshot, starved) = py.detach(move || {
            deepen::limit_scores();
            let mut ctx = shared.lock().unwrap();
            let ctx = &mut *ctx;
            ctx.unknowns = unknowns;
            ctx.aborted = false;
            ctx.trim(cap);
            let start = Instant::now();
            let gates = ctx.stats.gates;
            if legal(node.cell, node.rows, node.cols, &mut [0usize; 10]) == 0 {
                return ((Vec::new(), Vec::new(), true, ctx.stats.nodes, 0), false);
            }
            if root.is_none() {
                ctx.deadline = Some(start + Duration::from_secs_f64(WARM_SECS.min(slice / 2.0)));
                for depth in 1..=WARM_PASSES {
                    ctx.root_pass(&node, depth);
                    if ctx.aborted || !ctx.trunc {
                        break;
                    }
                }
                ctx.aborted = false;
                *root = Some(ctx.root(&node));
            }
            let root = root.as_mut().unwrap();
            ctx.deadline = Some(start + Duration::from_secs_f64(slice));
            while !root.done && !ctx.aborted && Instant::now() < start + Duration::from_secs_f64(slice) {
                ctx.refine_root(&node, root, &rules);
            }
            let at = |t: usize| (t / 6, t % 6);
            let best = if root.done { winner(&root.moves) } else { root.moves[lead(&root.moves)].0 };
            let line = ctx.line(&node, best).into_iter().map(at).collect();
            let moves = root.moves.iter().map(|&(t, b)| (at(t), (b.0 .0, b.0 .1), (b.1 .0, b.1 .1))).collect();
            let starved = !root.done && ctx.stats.gates == gates;
            ((line, moves, root.done, ctx.stats.nodes, ctx.table.len()), starved)
        });
        self.slice = if starved { self.slice * 2.0 } else { 0.0 };
        snapshot
    }
}
