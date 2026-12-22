"""Live analysis, as iterators to follow for as long as you like.

    for analysis in LiveSearch(game):
        for marker, move in analysis.ranked:
            print(marker, move.value, move.low, move.high, move.ruled_out)

LiveSearch runs the other two side by side, and is the one to use for a display:

- DeepeningSearch estimates every move's expected result, looking one move
  further each time. It has something to say at once, at any stage of the game.
- BoundSearch proves bounds on every move, which only ever narrow. They take hold
  from about 18 cards left; with 20 or more they can stay at 0 to 1 for minutes.

Results are for the player to move: 1 a certain win, 0.5 a draw, 0 a certain loss.
Stop iterating whenever you like and carry on later; no work is lost.

Requires the optional cardgame-native package.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from .ai import AlphaBetaBot
from .solver import _FACT, _root_state

try:
    from cardgame_native import BoundSearch as _NativeSearch
except ImportError:
    _NativeSearch = None

try:
    from cardgame_native import DeepSearch as _NativeDeepening
except ImportError:
    _NativeDeepening = None

__all__ = (
    "Analysis", "BoundSearch", "DeepeningSearch", "Estimate", "LiveSearch",
    "MoveAnalysis", "MoveBounds", "Snapshot",
)

INTERVAL = 0.25  # seconds of search between snapshots
FIRST_INTERVAL = 0.02  # LiveSearch's first, doubling from there up to its interval
MAX_BOUNDS = 3_000_000  # positions remembered before the deepest are dropped; far too few can stall it
EVERY_CARD = 12  # consider every possible face-down card, not a sample
# Turns the bot's evaluation into an expected result: tanh(points / (base + per
# card left)), fitted to exactly solved positions with 6 to 14 cards left.
SPREAD = (3.5, 0.2)
SAME = 1e-9  # smaller than any real difference between two expected results


@dataclass(frozen=True)
class Estimate:
    """`moves` maps each marker to its expected result (1 win, 0.5 draw, 0 loss)
    for the player making it. Those in `exact` are played out to the end, not estimated."""

    moves: dict
    exact: frozenset
    line: tuple
    depth: int
    done: bool

    @property
    def best(self):
        return self.line[0]


@dataclass(frozen=True)
class MoveBounds:
    """What is proven about a move for the player making it. `low` and `high`
    bound the expected result: 1 a certain win, 0.5 a draw, 0 a certain loss."""

    low: float
    high: float
    margin: float | None  # mean final score difference, once exactly known

    @property
    def exact(self):
        return self.margin is not None


@dataclass(frozen=True)
class Snapshot:
    """The state of a search. Until `done`, `line` is the best play found so far
    and is not proven; it stops where a face-down card is taken."""

    moves: dict  # marker -> MoveBounds
    line: tuple
    done: bool
    nodes: int

    @property
    def best(self):
        return self.line[0] if self.line else None

    @property
    def contenders(self):
        """Moves not yet proven worse than another."""
        floor = max((m.low for m in self.moves.values()), default=0)
        return {marker for marker, m in self.moves.items() if m.high >= floor}


def _native_state(game):
    cells, *rest, unknowns = _root_state(game)
    return [-1 if c is None else c for c in cells], *rest, list(unknowns)


class BoundSearch:
    """Iterate over Snapshots of `game`, one every `interval` seconds, ending
    with the one that proves the best move and its value."""

    def __init__(self, game, interval=INTERVAL, max_bounds=MAX_BOUNDS):
        if _NativeSearch is None:
            raise ImportError("BoundSearch needs an up to date cardgame-native: `uv pip install ./native`")
        self._start(game, interval, _NativeSearch(*_native_state(game), max_bounds))

    def _start(self, game, interval, native):
        self.interval = interval
        self._native = native
        self._multiplicity = _FACT[len(game.board.facedown_cards)]
        self._finished = False

    def later(self, game):
        """A search from a later position in the same game, reusing this one's work."""
        search = object.__new__(type(self))
        search._start(game, self.interval, self._native.later(*_native_state(game)))
        return search

    def __iter__(self):
        return self

    def __next__(self):
        if self._finished:
            raise StopIteration
        line, moves, done, nodes, _held = self._native.step(self.interval)
        self._finished = done
        return Snapshot({marker: self._bounds(lo, hi) for marker, lo, hi in moves}, tuple(line), done, nodes)

    def _bounds(self, lo, hi):
        m = self._multiplicity
        return MoveBounds((lo[0] / m + 1) / 2, (hi[0] / m + 1) / 2, lo[1] / m if lo == hi else None)


class DeepeningSearch:
    """Iterate over Estimates of `game`, ending with the exact one if it gets there.

    A new one comes with each depth finished; when a depth takes longer than
    `interval` seconds the last one is repeated, so the caller can stop."""

    def __init__(self, game, interval=INTERVAL):
        if _NativeDeepening is None:
            raise ImportError("DeepeningSearch needs an up to date cardgame-native: `uv pip install ./native`")
        if not game.legal_moves:
            raise ValueError("Game is over - no legal moves to search")
        *state, _ = _native_state(game)
        codes = [int(card[0]) * 4 + int(card[1]) for card in game.board.facedown_cards]
        self.interval = interval
        self._native = _NativeDeepening(*state, codes, AlphaBetaBot()._native_params(), EVERY_CARD, SPREAD)
        self._previous = {}
        self._shown = None

    def __iter__(self):
        return self

    def __next__(self):
        if self._shown is not None and self._shown.done:
            raise StopIteration
        found = self._native.deepen(self.interval)
        while found is None and self._shown is None:
            found = self._native.deepen(self.interval)
        if found is not None:
            self._shown = self._estimate(*found[:4])
        return self._shown

    def _estimate(self, depth, line, moves, done):
        """Average the last two depths, as whose turn the search stops on sways the estimate."""
        latest = {marker: (value + 1) / 2 for marker, value, _ in moves}
        exact = frozenset(marker for marker, _, known in moves if known)
        shown = {
            marker: value if marker in exact else (value + self._previous.get(marker, value)) / 2
            for marker, value in latest.items()
        }
        self._previous = latest
        best = line[0] if done else max(shown, key=shown.get)
        return Estimate(shown, exact, tuple(line) if best == line[0] else (best,), depth, done)


@dataclass(frozen=True)
class MoveAnalysis:
    """What is known about a move. `value` is the best estimate of its expected
    result, always within the proven `low` to `high`."""

    value: float
    low: float
    high: float
    ruled_out: bool  # proven worse than another move

    @property
    def exact(self):
        return self.high - self.low < SAME


@dataclass(frozen=True)
class Analysis:
    """The state of a LiveSearch. Until `done`, `best` and `line` (which stops
    where a face-down card is taken) are likely rather than proven. Once done,
    `best` is, though moves ruled out along the way may never be valued exactly."""

    moves: dict  # marker -> MoveAnalysis
    line: tuple
    depth: int  # moves ahead the estimates look
    done: bool

    @property
    def best(self):
        return self.line[0]

    @property
    def ranked(self):
        """(marker, MoveAnalysis) pairs: the best, the rest by value, then those ruled out."""
        return sorted(
            self.moves.items(),
            key=lambda item: (item[0] != self.best, item[1].ruled_out, -item[1].value, item[0]),
        )


class LiveSearch:
    """Iterate over Analyses of `game`, one every `interval` seconds and sooner to
    begin with, ending with one that proves the best move.

    Uses two threads, both idle between iterations, and up to about 1GB."""

    def __init__(self, game, interval=INTERVAL):
        self._start(game, interval, DeepeningSearch(game, interval), BoundSearch(game, interval))

    def _start(self, game, interval, deepening, bounds):
        self.interval = interval
        self._deepening = deepening
        self._bounds = bounds
        self._thread = ThreadPoolExecutor(1, thread_name_prefix="cardgame-bounds")
        self._estimate = self._snapshot = None
        self._next_interval = min(FIRST_INTERVAL, interval)
        self._finished = False

    def later(self, game):
        """A search from a later position in the same game, reusing what is proven."""
        search = object.__new__(type(self))
        search._start(game, self.interval, DeepeningSearch(game, self.interval), self._bounds.later(game))
        return search

    def __iter__(self):
        return self

    def __next__(self):
        if self._finished:
            raise StopIteration
        secs = self._next_interval
        self._next_interval = min(2 * secs, self.interval)
        self._bounds.interval = secs
        until = time.monotonic() + secs
        proving = self._thread.submit(next, self._bounds)
        while True:
            self._deepening.interval = max(until - time.monotonic(), 0)
            self._estimate = next(self._deepening)
            if self._estimate.done or proving.done() or time.monotonic() >= until:
                break
        self._snapshot = proving.result()
        analysis = self._combine(self._estimate, self._snapshot)
        self._finished = analysis.done
        if self._finished:
            self._thread.shutdown()
        return analysis

    @staticmethod
    def _combine(estimate, snapshot):
        proven = {
            marker: (value, value) if marker in estimate.exact else (snapshot.moves[marker].low, snapshot.moves[marker].high)
            for marker, value in estimate.moves.items()
        }
        floor = max(low for low, _ in proven.values())
        moves = {
            marker: MoveAnalysis(min(max(estimate.moves[marker], low), high), low, high, high < floor - SAME)
            for marker, (low, high) in proven.items()
        }
        if snapshot.done or estimate.done:
            line = snapshot.line if snapshot.done else estimate.line
        else:
            open_moves = [marker for marker, move in moves.items() if not move.ruled_out]
            best = max(open_moves, key=lambda marker: (moves[marker].value, marker == estimate.best))
            line = next((found for found in (estimate.line, snapshot.line) if found and found[0] == best), (best,))
        return Analysis(moves, tuple(line), estimate.depth, snapshot.done or estimate.done)
