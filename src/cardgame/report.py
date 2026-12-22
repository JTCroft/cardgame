"""
Post-game report for Cross Kings
-------------------------------------------------------------------------
Turns the exact values of an already-played game's positions (see
cardgame.valuation) into a whole-game verdict: how accurately each player
played, which moves were critical (one move keeps the result, the rest throw
it), which were blunders, and how much the face-down reveals swung the
outcome for or against each player.

Everything is measured in points of expected final score difference under
optimal play, on a fixed Player 1 - Player 2 axis:

    value(i) = the score difference the position before move `i` is worth

A played move splits the change in that value into two independent parts:

    value(i + 1) - value(i) = luck(i) - loss(i)

`loss` is what the mover gave away by not playing the best move (zero if
they did); `luck` is how the face-down card they turned over resolved
compared with its average over the unseen orderings (exactly zero for a
face-up card, which is deterministic). Summed over a contiguous run of
analysed moves, the two account for the whole swing from the first analysed
position to the final score - see `build_report`'s "account".

The values themselves come from cardgame.valuation, which solves each position
rather than analysing every move from it - far cheaper, and so reaching several
moves further back. The review's move-comparison table still rides on
analysis.analyse_moves; the two must not be mixed, since they break ties
between equal-ranking lines differently (see valuation's module docstring).
"""

import math

__all__ = ("build_report",)


# Move quality, in points of expected score difference given away. The scale
# sets how fast the headline accuracy decays: a move losing exactly
# MOVE_QUALITY_SCALE points scores 1/e (37%). Calibrated so random play lands
# around 65% and the search-backed bot in the low 90s.
MOVE_QUALITY_SCALE = 1.5
INACCURACY_POINTS = 0.5
MISTAKE_POINTS = 1.5
BLUNDER_POINTS = 3.0

# A drop this large in expected result (win% + draw%/2) counts as throwing the
# result outright, however few points it costs - the endgame is often already
# decided on points while the win/draw/loss shape still hangs on one move.
RESULT_FLIP_PCT = 25.0

# A position is "critical" when exactly one move is best and every alternative
# is at least this much worse - the moves worth finding.
CRITICAL_GAP_POINTS = 2.0

# A face-down reveal swinging the position by this much is worth calling out.
NOTABLE_LUCK_POINTS = 1.0

# Tags that make a move one of the game's turning points, rather than another
# competent move in a row of them - the review highlights these.
NOTABLE_TAGS = frozenset(
    {"blunder", "mistake", "missed_critical", "critical_found", "lucky", "unlucky"}
)


def _tags(record):
    """What a played move was, as (at most) one quality tag plus one luck tag.
    Every analysed move gets at least one, so the review can list them all and
    highlight the notable ones rather than showing only those."""
    if record["critical"] and not record["played_best"]:
        quality = "missed_critical"
    elif record["grade"] in ("blunder", "mistake", "inaccuracy"):
        quality = record["grade"]
    elif record["critical"]:
        quality = "critical_found"
    elif record["played_best"]:
        quality = "best"
    else:
        quality = "good"
    tags = [{"kind": quality, "severity": record["loss"]}]
    luck = record["luck"]
    if luck is not None and abs(luck) >= NOTABLE_LUCK_POINTS:
        tags.append(
            {"kind": "lucky" if luck > 0 else "unlucky", "severity": abs(luck)}
        )
    return tags


def _classify(loss, result_loss):
    """Grade a played move from what it gave away."""
    if loss >= BLUNDER_POINTS or result_loss >= RESULT_FLIP_PCT:
        return "blunder"
    if loss >= MISTAKE_POINTS:
        return "mistake"
    if loss >= INACCURACY_POINTS:
        return "inaccuracy"
    return "good"


# Values are rationals built from integer sums, so equality is meaningful; the
# tolerance only absorbs the final division.
_EPSILON = 1e-9


def _played_move_record(game, values, index, total):
    """Per-move record for one played move, or None if it hasn't been valued.

    Everything here comes from `valuation`: the position's own value and best
    move, and what the move actually played was worth. The value of the
    position it led to (already known - the walk runs backwards) is what the
    move *realised*, and the gap between that and what it was worth on average
    is the luck of the card turned over.
    """
    entry = values.get(index)
    following = values.get(index + 1)
    if entry is None or following is None or "played" not in entry:
        return None

    seat = 1 if index % 2 == 0 else 2
    sign = 1 if seat == 1 else -1
    played_marker = game.moves[index]
    position = game.undo(total - index)
    played = entry["played"]

    # What the choice of move did to the position's value. Usually a cost, but
    # moves rank by expected result first and score second, so a move can lose
    # on the result while netting more points on average - about 2% of played
    # moves, by tenths of a point. The swing accounting needs that signed
    # figure to add up; grading must not credit a worse move, so `loss` clamps.
    cost = entry["mean"] - played["mean"]
    result_loss = max(0.0, entry["result"] - played["result"])
    loss = max(0.0, cost)
    played_best = loss <= _EPSILON and result_loss <= _EPSILON
    if played_best:
        loss = result_loss = 0.0

    # "Only move": one move provably better than every alternative. The
    # solver's rival values are upper bounds, so this is never overstated.
    critical = entry["unique_best"] and (
        entry["gap_points"] >= CRITICAL_GAP_POINTS
        or entry["gap_result"] >= RESULT_FLIP_PCT
    )

    best_marker = entry["best"]
    record = {
        "index": index,
        "move_number": index + 1,
        "seat": seat,
        "marker": played_marker,
        "card": position.board[played_marker[0]][played_marker[1]],
        "best_marker": best_marker,
        "best_card": position.board[best_marker[0]][best_marker[1]],
        "played_best": played_best,
        "loss": loss,
        # Signed, and so exactly what the swing accounting telescopes over.
        "cost": cost,
        "result_loss": result_loss,
        "grade": "best" if played_best else _classify(loss, result_loss),
        "critical": critical,
        "critical_gap": entry["gap_points"],
        # What the position was worth before the move, on the P1 - P2 axis.
        "value_before": sign * entry["mean"],
        # The move realised the position it led to; the difference from what it
        # was worth on average is the reveal's luck, in the mover's perspective.
        "luck": -following["mean"] - played["mean"],
    }
    record["tags"] = _tags(record)
    record["notable"] = any(tag["kind"] in NOTABLE_TAGS for tag in record["tags"])
    return record


def _blank_player():
    return {
        "analysed": 0,
        "best_count": 0,
        "mistakes": 0,
        "blunders": 0,
        "critical_total": 0,
        "critical_found": 0,
        "total_cost": 0.0,
        "own_luck": 0.0,
        "luck": 0.0,
        "quality_sum": 0.0,
    }


def _finish_player(player):
    """Turn the running totals into the reported per-player figures."""
    analysed = player["analysed"]
    player["accuracy"] = 100 * player["quality_sum"] / analysed if analysed else None
    player["best_pct"] = 100 * player["best_count"] / analysed if analysed else None
    del player["quality_sum"]
    return player


def build_report(game, values):
    """Build the whole-game report from a finished game and its per-position
    values ({move_index: record}, as cardgame.valuation fills them - missing
    entries are simply skipped).

    Returns None when no played move has been valued, else a dict of:

    ``moves``     per-move records, oldest first (see _played_move_record),
                  each tagged with what it was and whether that makes it one
                  of the game's turning points (see _tags)
    ``players``   {seat: accuracy/best_pct/counts/luck}
    ``account``   where the final score difference came from, present only
                  when the valued moves run unbroken to the end of the game:
                  the first valued position's value, what each player's choices
                  cost, and the reveals that fell for and against
                  Player 1 - which sum to the final score
                  difference on the P1 - P2 axis exactly. The per-player costs
                  here are signed (see "cost" above).
    ``analysed``/``total``/``first_index``  analysis coverage.
    """
    total = len(game.moves)
    final_diff = game.p1.score() - game.p2.score()
    values = values or {}

    records = []
    for index in range(total):
        record = _played_move_record(game, values, index, total)
        if record is not None:
            records.append(record)
    if not records:
        return None

    players = {1: _blank_player(), 2: _blank_player()}
    for record in records:
        player = players[record["seat"]]
        player["analysed"] += 1
        player["total_cost"] += record["cost"]
        player["quality_sum"] += math.exp(-record["loss"] / MOVE_QUALITY_SCALE)
        if record["played_best"]:
            player["best_count"] += 1
        elif record["grade"] == "blunder":
            player["blunders"] += 1
        elif record["grade"] == "mistake":
            player["mistakes"] += 1
        if record["critical"]:
            player["critical_total"] += 1
            player["critical_found"] += int(record["played_best"])
        if record["luck"] is not None:
            player["own_luck"] += record["luck"]

    # Luck is zero-sum on the score-difference axis, so each player's reported
    # figure is the *net* swing in their favour - their own reveals minus the
    # opponent's. (own_luck, kept alongside, is just their own reveals.)
    net_luck = players[1]["own_luck"] - players[2]["own_luck"]
    players[1]["luck"], players[2]["luck"] = net_luck, -net_luck

    indices = [record["index"] for record in records]
    contiguous = indices == list(range(indices[0], total))
    account = None
    if contiguous:
        # Every reveal by either player, as it fell for Player 1.
        swings = [
            record["luck"] if record["seat"] == 1 else -record["luck"]
            for record in records
        ]
        account = {
            "start_value": records[0]["value_before"],
            "start_index": indices[0],
            "p1_loss": players[1]["total_cost"],
            "p2_loss": players[2]["total_cost"],
            "lucky_p1": sum(swing for swing in swings if swing > 0),
            "unlucky_p1": sum(swing for swing in swings if swing < 0),
            "final_diff": final_diff,
        }

    return {
        "moves": records,
        "players": {seat: _finish_player(player) for seat, player in players.items()},
        "account": account,
        "analysed": len(records),
        "total": total,
        "first_index": indices[0],
        "contiguous": contiguous,
        "final_diff": final_diff,
    }
