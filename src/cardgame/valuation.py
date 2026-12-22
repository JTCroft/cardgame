"""
Exact position values along a played-out game
-------------------------------------------------------------------------
Everything the post-game report needs, from the exact solver rather than the
full per-move analysis: what each position was worth, which move was best, and
what the move actually played was worth.

`analysis.analyse_moves` values *every* legal move exactly, which is what the
review's move-comparison table shows - and it is far more than a report needs.
One `solver_native.best_move` call already carries the position's exact value
(`sign_sum`/`score_sum` against the root multiplicity give the expected result
and the mean score difference) plus the best move, at a fraction of the cost:
measured at 1.3s / 2.9s / 11.9s against 24s / 107s / >1800s for the full slate
at 16, 17 and 18 cards left. That difference is worth several more moves of
coverage, since the cost of a position grows several-fold per move back.

The other half is free. Walking the game backwards, the move actually played
leads to the position already valued one step on, so for a face-up card - which
resolves one way only - the played move is worth exactly the negation of that.
Only a face-down card needs more: its value is the average over the unseen
orderings, so the resolutions that did not happen are solved too (each a move
deeper, and cheaper than the position itself). That is what keeps luck and
error separable - see cardgame.report.

Values here follow the solver's (2w+d, s) order throughout, which is not quite
`analyse_moves`' (2w+d, w, s): where optimal lines tie, the two pick different
continuations and the score-sums differ slightly. Both are self-consistent, so
a report must take every number from one of them - these.
"""

import time

from .solver import decode
from .solver_native import best_move

__all__ = ("extend_values", "value_of_position", "played_move_value")


def _remaining(deadline):
    """Absolute time.monotonic() deadline -> seconds left, which is what the
    native solver takes (`best_move`'s `deadline` is a duration, unlike
    analysis.analyse_moves_by_deadline's absolute one). None stays None.
    Clamped at zero so a deadline already past aborts rather than reading as
    an enormous budget."""
    if deadline is None:
        return None
    return max(0.0, deadline - time.monotonic())


def _terminal_value(game):
    """The value of a finished game, in the perspective of the player who would
    move next - the convention every value here follows."""
    diff = game.p1.score() - game.p2.score()
    if len(game.moves) % 2:
        diff = -diff
    return {
        "mean": float(diff),
        "result": 100.0 if diff > 0 else (50.0 if diff == 0 else 0.0),
        "best": None,
        "gap_points": 0.0,
        "gap_result": 0.0,
        "unique_best": False,
    }


def _rival_gap(solved, multiplicity):
    """How far the best move provably beats every alternative, as (points,
    expected-result). Rival values from the solver are upper bounds unless
    flagged exact, so both gaps are lower bounds on the truth - a move is never
    called more critical than it is - and a rival whose bound reaches the best
    value leaves the best move unprovably unique.
    """
    best_sign, best_score = decode(solved["value"])
    best_marker = tuple(solved["marker"])
    rivals = [
        value for marker, (value, _exact) in solved["moves"].items()
        if tuple(marker) != best_marker
    ]
    if not rivals:
        return 0.0, 0.0, False
    top = max(rivals)
    rival_sign, rival_score = decode(top)
    return (
        (best_score - rival_score) / multiplicity,
        100 * (best_sign - rival_sign) / (2 * multiplicity),
        top < solved["value"],
    )


def value_of_position(position, deadline=None):
    """Exact value of a position from one solver call, in the mover's own
    perspective: mean final score difference, expected result (0-100, a draw
    counting half), the best move, and how far it beats the alternatives.
    `deadline` is an absolute time.monotonic() one, as everywhere else in the
    post-game path; None if it trips first, and the terminal case needs no
    search at all.
    """
    if not position.legal_moves:
        return _terminal_value(position)
    solved = best_move(position, _remaining(deadline))
    if solved is None:
        return None
    multiplicity = solved["multiplicity"]
    gap_points, gap_result, unique = _rival_gap(solved, multiplicity)
    return {
        "mean": solved["score_sum"] / multiplicity,
        # 2w + d = sign_sum + multiplicity, so this is (w + d/2) / m as a
        # percentage - the same expected result analyse_moves reports.
        "result": 100 * (solved["sign_sum"] + multiplicity) / (2 * multiplicity),
        "best": tuple(solved["marker"]),
        "gap_points": gap_points,
        "gap_result": gap_result,
        "unique_best": unique,
    }


def _negate(value):
    """A value seen from the other side of the move that led to it."""
    return {"mean": -value["mean"], "result": 100.0 - value["result"]}


def played_move_value(game, index, values, deadline=None):
    """What the move played at `index` was worth to the player who made it.

    Face-up cards resolve one way only, so the move is worth exactly the
    negation of the position it led to - already valued, one step on, by the
    backward walk. A face-down card is worth the average over the orderings the
    unseen cards could have taken, so the resolutions that did not happen are
    solved as well. Returns None if `deadline` trips.
    """
    following = values.get(index + 1)
    if following is None:
        return None
    total = len(game.moves)
    position = game.undo(total - index)
    marker = game.moves[index]
    if not position.board[marker[0]][marker[1]].facedown:
        return _negate(following)

    # Every resolution carries the same chance weight (each child's own
    # multiplicity is (k-1)! of the position's k!), so a plain mean is right.
    realised = game.undo(total - index - 1)
    revealed = realised.board[marker[0]][marker[1]]
    means, results = [], []
    for child in position.move(*marker):
        if child.board[marker[0]][marker[1]] == revealed:
            child_value = following  # the one that actually happened
        else:
            child_value = value_of_position(child, deadline)
            if child_value is None:
                return None
        flipped = _negate(child_value)
        means.append(flipped["mean"])
        results.append(flipped["result"])
    return {"mean": sum(means) / len(means), "result": sum(results) / len(results)}


def extend_values(game, values, deadline=None, on_result=None, should_continue=None):
    """Walk a finished game backwards, filling `values` (index -> record) with
    each position's value and what the move played from it was worth. Stops at
    the first position `deadline` cuts short, leaving everything already
    computed in place; `on_result` runs after each index lands.

    Returns the indices it completed, newest first. `should_continue`, checked
    before each position, stops the walk early - a caller following a live game
    uses it to abandon a deep position's turn when a move has been played,
    since the new (cheap) positions matter more than one more step back.

    Index `len(game.moves)` is the game as it stands, so the walk always has the
    following position to hand - which is what makes a face-up move's value
    free. Safe to call repeatedly as a game goes on: it fills in what's new,
    completes what the previous pass left half-done (the position that was
    newest then has a move played from it now), and skips the rest.
    """
    total = len(game.moves)
    completed = []
    if total not in values:
        # The game as it stands: its final score if it's over, else a solve -
        # so the walk works mid-game too, and the review is ready the moment it
        # ends. This is the cheapest position of the lot; cost grows going back.
        latest = value_of_position(game, deadline)
        if latest is None:
            return completed
        values[total] = latest
    for index in reversed(range(total)):
        if should_continue is not None and not should_continue():
            break
        entry = values.get(index)
        if entry is not None and "played" in entry:
            continue
        if entry is None:
            entry = value_of_position(game.undo(total - index), deadline)
            if entry is None:
                break
        # A position valued while it was the newest has no played move yet;
        # once the game moves on it needs one, so keep its value and fill that
        # in rather than skipping the index as already done.
        played = played_move_value(game, index, values, deadline)
        if played is None:
            break
        values[index] = {**entry, "played": played}
        completed.append(index)
        if on_result is not None:
            on_result(index)
    return completed
