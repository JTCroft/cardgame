"""Pure policy predicates for the post-game move-analysis subsystem.

These decide whether a comparison may be promised to a viewer, and whether the
automatic work on a finished game is over, with no side effects and no
dependency on room state, rendering, or the worker itself.
"""

import time

__all__ = ("analysis_feasible", "grace_period_over")


def analysis_feasible(game):
    """Whether a position's full comparison is cheap enough that the review may
    promise it's coming before the worker reaches it. Calibrated against worst
    cases over sampled random games (2026-07): a full slate values every legal
    move, and the chance branching from face-down cards drives the cost.
    """
    # The next combinations out - (14, 5), (15, 4), (16, 4), (17, 3) -
    # were measured at 100-336s for a single position, past any sensible
    # budget; this ceiling sits exactly at that cliff edge.
    cards_left = 36 - len(game.moves)
    facedown = len(game.board.facedown_cards)
    if cards_left <= 9:
        return True
    if cards_left <= 10:
        return facedown <= 7
    if cards_left <= 11:
        return facedown <= 6
    if cards_left <= 13:
        return facedown <= 5
    if cards_left <= 14:
        return facedown <= 4
    if cards_left <= 16:
        return facedown <= 3
    return False


def grace_period_over(deadline):
    """Whether the automatic worker is done with a finished game (it moves the
    deadline up when it stops early) - the gate for offering "Calculate"."""
    return deadline is None or time.monotonic() >= deadline
