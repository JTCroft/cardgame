"""Check cardgame.live against exact values: every proven range must hold the
true value and never widen, no best move may be ruled out, and each search must
end on a best move - including when carried on from later in the game.

    python -m cardgame.validation.live --games 40 --jobs 4
"""

import argparse
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

from ..live import SAME, LiveSearch
from ..solver_native import best_move
from ..solver import decode
from .oracle import sample_position

CARDS = (8, 14)  # cards left in the starting positions
MAX_FACEDOWN = 6
INTERVALS = (0.001, 0.05)


def value(game):
    """Exact expected result for the player to move."""
    if not game.legal_moves:
        score = game.score if len(game.moves) % 2 == 0 else -game.score
        return (1 + (score > 0) - (score < 0)) / 2
    solved = best_move(game)
    return (solved["sign_sum"] / solved["multiplicity"] + 1) / 2


def exact_values(game):
    children = {marker: game.move(*marker) for marker in game.legal_moves}
    return {m: sum(1 - value(child) for child in after) / len(after) for m, after in children.items()}


def follow(search, truth):
    """Check one search to its end, returning how many analyses it gave."""
    top, last, count = max(truth.values()), None, 0
    for analysis in search:
        count += 1
        assert analysis.moves.keys() == truth.keys()
        for marker, move in analysis.moves.items():
            assert move.low - SAME <= truth[marker] <= move.high + SAME, (marker, move, truth)
            assert move.low <= move.value <= move.high
            assert not (move.ruled_out and truth[marker] > top - SAME)
            if last is not None:
                before = last.moves[marker]
                assert move.low >= before.low - SAME and move.high <= before.high + SAME
        assert not analysis.moves[analysis.best].ruled_out
        assert analysis.ranked[0][0] == analysis.best
        last = analysis
    assert last.done and truth[last.best] > top - SAME
    assert abs(last.moves[last.best].value - top) < SAME
    return count


def check(seed):
    """Follow a random game to its end, at a fine and a coarse interval."""
    rng = random.Random(seed)
    game = None
    while game is None:
        game = sample_position(rng, *CARDS, MAX_FACEDOWN)
    searches = [LiveSearch(game, interval) for interval in INTERVALS]
    positions = analyses = 0
    while True:
        truth = exact_values(game)
        analyses += sum(follow(search, truth) for search in searches)
        positions += 1
        game = rng.choice(game.move(*rng.choice(sorted(game.legal_moves))))
        if not game.legal_moves:
            return positions, analyses
        searches = [search.later(game) for search in searches]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    started = time.perf_counter()
    positions = analyses = 0
    with ProcessPoolExecutor(args.jobs) as pool:
        for done in pool.map(check, range(args.seed, args.seed + args.games)):
            positions, analyses = positions + done[0], analyses + done[1]
    print(f"{args.games} games, {positions} positions, {analyses} analyses: all sound "
          f"({time.perf_counter() - started:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
