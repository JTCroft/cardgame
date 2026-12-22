"""Background preparation of a game's review: the position values behind the
report and the per-move comparison tables, plus on-demand "Calculate" requests.

Work starts while the game is still being played (see ReviewJobs), since a
slow game leaves time to search far deeper than a short wait afterwards could.
"""

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from ..analysis import AnalysisAborted, analyse_moves_by_deadline
from ..analysis_native import FINAL, NATIVE_AVAILABLE, iter_move_analyses
from ..solver_native import SolveLimit
from ..valuation import played_move_value, value_of_position
from .extensions import app_holder
from .rendering import broadcast_review_state
from .rooms import finished_rooms_lock

__all__ = (
    "ReviewJobs",
    "track_review_locked",
    "finish_review_locked",
    "start_ondemand_analysis",
)

# How long solves may go on after a game ends, or after everyone leaves one.
_REVIEW_TIME_CAP = 120.0

# How long each new position is tried for until one has been solved.
_PROBE_SECONDS = 10.0

# Solves allowed at once across the whole server, bounding review memory however
# many games are on. All but one may be long (expected to outlast
# _LONG_SOLVE_SECONDS), so new moves and just-finished games aren't stuck behind
# deep searches.
_SOLVE_SLOTS = max(2, int(os.environ.get("CARDGAME_REVIEW_SOLVES", "3")))
_LONG_SOLVE_SECONDS = 10.0
_SLOT_POLL_SECONDS = 0.1

# Entries each solver cache holds before being emptied: about 150MB a job, where
# an unbounded solve can take gigabytes. Costs no measurable speed.
_SOLVE_CACHE_CAP = 450_000

# Cards left at which that starts; nothing earlier comes close to solving.
_BOARD_CARDS = 36
_VALUE_FIRST_CARDS = 22
_TABLE_FIRST_CARDS = 18

# Typical cost of a position relative to the one after it in the game, used to
# pick which walk back to extend next.
_VALUE_COST_GROWTH = 3
_TABLE_COST_GROWTH = 7

# Deadline for an explicit "Calculate" request - a much longer leash, since the
# user is opting into the wait.
_ONDEMAND_ANALYSIS_DEADLINE = 30 * 60

# Runs "Calculate" requests. Threads, not processes: the native solver releases
# the GIL.
_ondemand_pool = None
_ondemand_pool_lock = threading.Lock()


def _get_ondemand_pool():
    global _ondemand_pool
    with _ondemand_pool_lock:
        if _ondemand_pool is None:
            _ondemand_pool = ThreadPoolExecutor(max_workers=max(2, os.cpu_count() or 2))
        return _ondemand_pool


class _SolveSlots:
    """Shares the solves allowed to run at once between every game: finished
    games first, as someone may be waiting to read the review, then whoever has
    waited longest."""

    def __init__(self, total):
        self.total = total
        self.running = self.long = 0
        self._waiting = {}  # key -> [rank, long, last asked]
        self._lock = threading.Lock()

    def try_acquire(self, key, long, finished):
        """Take a slot if it's this caller's turn; if not, it keeps its place in
        the queue for as long as it keeps asking."""
        with self._lock:
            now = time.monotonic()
            for other, (_rank, _long, asked) in list(self._waiting.items()):
                if now - asked > 4 * _SLOT_POLL_SECONDS:
                    del self._waiting[other]  # gave up
            since = self._waiting[key][0][1] if key in self._waiting else now
            rank = (not finished, since)
            self._waiting[key] = [rank, long, now]
            if not self._has_room(long) or any(
                other_rank < rank and self._has_room(other_long)
                for other_rank, other_long, _asked in self._waiting.values()
            ):
                return False
            del self._waiting[key]
            self.running += 1
            self.long += long
            return True

    def _has_room(self, long):
        return self.running < self.total and not (long and self.long >= self.total - 1)

    def release(self, long):
        with self._lock:
            self.running -= 1
            self.long -= long


_slots = _SolveSlots(_SOLVE_SLOTS)


@contextmanager
def _ondemand_slot(entry, index):
    """Wait for, then hold, a solve slot for a "Calculate" request."""
    while not _slots.try_acquire((id(entry), index), long=True, finished=True):
        time.sleep(_SLOT_POLL_SECONDS)
    try:
        yield
    finally:
        _slots.release(long=True)


def _in_app_context(fn):
    """Run fn inside the Flask app context (needed for render_template on a
    background thread). No-op if the app hasn't been constructed."""
    app = app_holder.get("app")
    if app is None:
        return
    with app.app_context():
        fn()


def _stream_analysis(cache, lock, position, index, limit, broadcast):
    """Analyse one position, folding results into cache[index] and calling
    `broadcast` after each update. Shared by the automatic worker and the
    on-demand path.

    Native path streams one root move at a time; fallback path computes the
    whole dict and writes it once. Returns the finished move_data, or None if
    `limit` cut it short (any streamed partial is left in place).
    """
    if not NATIVE_AVAILABLE:
        result = analyse_moves_by_deadline(position, limit.deadline)
        if result is not None:
            with lock:
                cache[index] = result
            broadcast()
        return result

    total = len(position.legal_moves)
    try:
        final = None
        for marker, data in iter_move_analyses(position, limit=limit):
            with lock:
                if marker is FINAL:
                    final = data
                    cache[index] = data  # complete move_data (marker -> stats)
                else:
                    # Distinct shape from a finished move_data (keyed by (row, col)).
                    cache[index] = {
                        "streaming": True,
                        "moves": dict(data),
                        "done": len(data),
                        "total": total,
                    }
            broadcast()
        return final
    except AnalysisAborted:
        # Keep whatever streamed, but settle it so the UI stops spinning.
        with lock:
            existing = cache.get(index)
            if isinstance(existing, dict) and existing.get("streaming"):
                existing["streaming"] = False
        broadcast()
        return None


def _broadcaster(entry, index):
    """Push an analysis update to the reviewers it matters to: a partial table
    only to those looking at that position, a finished one to everybody (the
    move list quotes it)."""
    def broadcast():
        data = entry["analysis"].get(index)
        partial = isinstance(data, dict) and "streaming" in data
        _in_app_context(
            lambda: broadcast_review_state(entry, index if partial else None)
        )
    return broadcast


def _next_unvalued(values, index, total):
    """The latest move from `index` on that the report has no value for, or
    None. `total` is the final position, where no move is played."""
    for i in range(total, index - 1, -1):
        if i not in values or (i < total and "played" not in values[i]):
            return i
    return None


def _extend_report(entry, index, limit):
    """Value every move from `index` on that the report is missing, latest
    first as each builds on the next, updating the page after each. Stops if
    `limit` trips."""
    game, values = entry["game"], entry["values"]
    total = len(game.moves)
    while _next_unvalued(values, index, total) is not None:
        # One request at a time, so two never solve the same position.
        with entry["values_lock"]:
            i = _next_unvalued(values, index, total)
            if i is None:
                return
            with _ondemand_slot(entry, index):
                record = value_of_position(game.undo(total - i), limit=limit)
                if record is None:
                    return
                if i < total:
                    record["played"] = played_move_value(
                        game, i, values, exact=record.pop("exact"), limit=limit
                    )
                    if record["played"] is None:
                        return
            values[i] = record
        _in_app_context(lambda: broadcast_review_state(entry))


def start_ondemand_analysis(entry, index):
    """Analyse one position of a finished game that the automatic worker gave
    up on, in the background with the longer _ONDEMAND_ANALYSIS_DEADLINE. The
    report is extended back to it first, being much the cheaper part.
    Returns False if it's out of range, already done or already running."""
    game = entry["game"]
    total = len(game.moves)
    if not (0 <= index < total):
        return False
    cache, inflight = entry["analysis"], entry["analysis_inflight"]
    calc_started = entry["analysis_calc_started"]
    with finished_rooms_lock:
        if index in cache or index in inflight:
            return False
        inflight.add(index)
        calc_started[index] = time.monotonic()

    def run():
        limit = SolveLimit(
            time.monotonic() + _ONDEMAND_ANALYSIS_DEADLINE, _SOLVE_CACHE_CAP
        )
        try:
            _extend_report(entry, index, limit)
            with _ondemand_slot(entry, index):
                _stream_analysis(
                    cache, finished_rooms_lock, game.undo(total - index), index,
                    limit, _broadcaster(entry, index),
                )
        finally:
            with finished_rooms_lock:
                inflight.discard(index)
                calc_started.pop(index, None)
            _in_app_context(lambda: broadcast_review_state(entry))

    _get_ondemand_pool().submit(run)
    return True


class _Track:
    """Progress of one kind of solve through a game. `anchor` is the first
    position solved: new moves are filled in after it, and the walk back goes
    on from `frontier`."""

    def __init__(self, first_cards, cost_growth):
        self.first_cards = first_cards
        self.cost_growth = cost_growth
        self.anchor = None
        self.frontier = None
        self.cost = 0.0


class ReviewJobs:
    """Prepares one game's review in the background, from the endgame of the
    live game until _REVIEW_TIME_CAP after it ends.

    Each new position is tried for up to _PROBE_SECONDS until one solves. From
    then on there are two jobs: "forward" solves newly played moves, and
    "backward" works back through the game for as long as the game lasts. Both
    fill the report's position values and the comparison tables.

    Belongs to a game rather than its room, so a rematch doesn't disturb it.
    """

    def __init__(self, game):
        self.game = game
        self.values = {}
        self.analysis = {}
        self.inflight = set()
        self.entry = None  # the finished_rooms entry, once the game is over
        self._cond = threading.Condition()
        self._deadline = None  # set once the game ends or everyone leaves
        self._watched = True
        self._value_track = _Track(_VALUE_FIRST_CARDS, _VALUE_COST_GROWTH)
        self._table_track = _Track(_TABLE_FIRST_CARDS, _TABLE_COST_GROWTH)
        self._probed = set()
        self._running = {}  # role -> (SolveLimit, whether it's a probe)
        self._roles = set()  # roles with a live thread

    def update(self, game):
        """Follow the live game to its newest position."""
        with self._cond:
            self.game = game
            self._start_locked()

    def set_watched(self, watched):
        """Stop, after a grace period, while nobody is at a live game."""
        with self._cond:
            if self.entry is not None or watched == self._watched:
                return
            self._watched = watched
            self._bound_locked(None if watched else time.monotonic() + _REVIEW_TIME_CAP)
            if watched:
                self._start_locked()

    def abandon(self):
        """Drop an unfinished game that has been replaced."""
        with self._cond:
            if self.entry is None:
                self._watched = False
                self._bound_locked(time.monotonic(), probes=True)

    def finish(self, entry, game):
        """The game is over: whatever is running gets _REVIEW_TIME_CAP more.
        A probe is dropped, as the final position now gives a start for free."""
        with self._cond:
            self.game, self.entry = game, entry
            deadline = time.monotonic() + _REVIEW_TIME_CAP
            self._bound_locked(deadline)
            for limit, probe in self._running.values():
                if probe:
                    limit.set(time.monotonic())
            entry["values"] = self.values
            entry["values_lock"] = threading.Lock()
            entry["analysis"] = self.analysis
            entry["analysis_inflight"] = self.inflight
            entry["analysis_calc_started"] = {}
            entry["analysis_deadline"] = deadline
            entry["report_running"] = True
            self._start_locked()

    def _bound_locked(self, deadline, probes=False):
        self._deadline = deadline
        for limit, probe in self._running.values():
            if probes or not probe:
                limit.set(deadline)
        self._cond.notify_all()

    def _start_locked(self):
        self._cond.notify_all()
        if self.entry is None and _cards_left(self.game) > _VALUE_FIRST_CARDS:
            return
        for role in ("forward", "backward"):
            if role not in self._roles:
                self._roles.add(role)
                threading.Thread(target=self._run, args=(role,), daemon=True).start()

    def _expired(self):
        return self._deadline is not None and time.monotonic() >= self._deadline

    def _missing(self, track, index):
        if track is self._value_track:
            return index not in self.values
        data = self.analysis.get(index)
        return data is None or "streaming" in data

    def _next_locked(self, role):
        """The next (track, index, probe) for a job, or None. A None track
        means valuing the move played at a position already valued."""
        if self._expired() or not (self._watched or self.entry):
            return None
        return self._next_forward() if role == "forward" else self._next_backward()

    def _next_forward(self):
        over = self.entry is not None
        top = len(self.game.moves)
        for track in (self._value_track, self._table_track):
            # A finished position has a value but no moves to compare.
            newest = top - 1 if over and track is self._table_track else top
            if track.anchor is None:
                probed = (track, newest) in self._probed
                if over or (not probed and _cards_left(self.game) <= track.first_cards):
                    return track, newest, not over
                continue
            for index in range(newest, track.anchor, -1):
                if self._missing(track, index):
                    return track, index, False
            if track is self._value_track:
                for index in range(top - 1, track.anchor - 1, -1):
                    if "played" not in self.values[index]:
                        return None, index, False
        return None

    def _next_backward(self):
        """Whichever of the two walks back looks cheaper to extend."""
        ready = [
            track for track in (self._value_track, self._table_track)
            if track.anchor is not None and track.frontier >= 0
        ]
        if not ready:
            return None
        track = min(ready, key=lambda track: track.cost * track.cost_growth)
        return track, track.frontier, False

    def _run(self, role):
        try:
            while (task := self._wait_for_task(role)) is not None:
                *solve, long = task
                try:
                    self._solve(role, *solve)
                finally:
                    _slots.release(long)
        finally:
            with self._cond:
                self._roles.discard(role)
                self._running.pop(role, None)
                settled = self.entry is not None and not self._roles
                self._cond.notify_all()
            if settled:
                # Offers "Calculate" for whatever wasn't reached.
                self.entry["report_running"] = False
                self.entry["analysis_deadline"] = time.monotonic()
                self._broadcast()

    def _wait_for_task(self, role):
        """Block until there's something to solve, or None once there won't be."""
        with self._cond:
            while True:
                if self._expired():
                    self._roles.discard(role)
                    return None
                task = self._next_locked(role)
                long = (
                    task is not None and role == "backward"
                    and task[0].cost * task[0].cost_growth > _LONG_SOLVE_SECONDS
                )
                if task is not None and not _slots.try_acquire(
                    (id(self), role), long, finished=self.entry is not None
                ):
                    self._cond.wait(_SLOT_POLL_SECONDS)
                    continue
                if task is not None:
                    track, index, probe = task
                    limit = SolveLimit(
                        time.monotonic() + _PROBE_SECONDS if probe else self._deadline,
                        _SOLVE_CACHE_CAP,
                    )
                    self._running[role] = (limit, probe)
                    if probe:
                        self._probed.add((track, index))
                    if track is self._table_track:
                        self.inflight.add(index)
                    return track, index, probe, limit, self.game, long
                if self.entry is not None and (
                    role == "forward" or "forward" not in self._roles
                ):
                    self._roles.discard(role)
                    return None
                self._cond.wait(
                    None if self._deadline is None
                    else max(0.0, self._deadline - time.monotonic())
                )

    def _solve(self, role, track, index, probe, limit, game):
        started = time.monotonic()
        position = game.undo(len(game.moves) - index)
        if track is self._table_track:
            done = self._solve_table(position, index, limit)
        else:
            done = self._solve_value(role, track, position, index, limit, game)
        with self._cond:
            self._running.pop(role, None)
            if track is self._table_track:
                self.inflight.discard(index)
            if done and track is not None:
                if track.anchor is None:
                    track.anchor, track.frontier = index, index - 1
                    track.cost = time.monotonic() - started
                elif role == "backward":
                    track.frontier = index - 1
                    track.cost = time.monotonic() - started
            self._cond.notify_all()
        if done:
            self._broadcast()

    def _solve_table(self, position, index, limit):
        done = _stream_analysis(
            self.analysis, finished_rooms_lock, position, index, limit,
            lambda: self._broadcast(index),
        )
        if done is None and self.entry is None:
            self.analysis.pop(index, None)  # it'll be tried again
        return done is not None

    def _solve_value(self, role, track, position, index, limit, game):
        if track is None:
            record = dict(self.values[index])
        else:
            record = value_of_position(position, limit=limit)
            if record is None:
                return False
        if track is None or role == "backward":
            played = played_move_value(
                game, index, self.values, exact=record.pop("exact"), limit=limit
            )
            if played is None:
                return False
            record["played"] = played
        self.values[index] = record
        return True

    def _broadcast(self, index=None):
        """Push progress to the review page, once there is one. `index` marks a
        partial table, of interest only to those looking at that position."""
        if self.entry is not None:
            _in_app_context(lambda: broadcast_review_state(self.entry, index))


def _cards_left(game):
    return _BOARD_CARDS - len(game.moves)


def track_review_locked(room):
    """Keep the room's review preparation up with its live game. Caller holds
    room.lock. Without the native solver a solve can't be stopped, so nothing
    runs during play."""
    if not NATIVE_AVAILABLE or not room.game.moves or room.game_over:
        return
    if room.review is None:
        room.review = ReviewJobs(room.game)
    room.review.set_watched(bool(room.sid_players))
    room.review.update(room.game)


def finish_review_locked(room, entry):
    """Hand the review of a game that just finished to its frozen entry. Caller
    holds room.lock."""
    jobs = room.review or ReviewJobs(room.game)
    room.review = None
    jobs.finish(entry, room.game)
