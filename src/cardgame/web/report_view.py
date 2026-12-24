"""View layer for the post-game report: turns report.build_report's numbers
into the review page's template context - per-player summary cards, the swing
chart's SVG geometry, and the move-by-move list.

Pure presentation; all of the actual measurement lives in cardgame.report.
"""

import math

from ..report import NOTABLE_TAGS, RESULT_FLIP_PCT, build_report

__all__ = ("game_report_context", "position_label")


# Swing-chart geometry, in the SVG's own user units. The width matches the
# desktop sidebar's, so a unit is about a pixel and the labels stay legible.
_CHART_WIDTH = 440
_CHART_HEIGHT = 150
_CHART_PAD_LEFT = 28
_CHART_PAD_RIGHT = 10
_CHART_PAD_TOP = 6
_CHART_PAD_BOTTOM = 22
# Every Nth position gets a number under the axis (the first and last always do).
_LABEL_EVERY = 5
_BAR_FILL = 0.62  # share of each slot the bar itself takes
# Smallest half-height the value axis ever covers, so a quiet game doesn't
# blow small swings up into cliffs.
_MIN_AXIS_POINTS = 3.0

# Badge label and colour for each turning point (report.NOTABLE_TAGS). Other
# moves get no badge, and a row shows only its first (quality before luck).
_BADGES = {
    "blunder": ("Blunder", "bad"),
    "missed_critical": ("Missed", "bad"),
    "mistake": ("Mistake", "warn"),
    "critical_found": ("Only move", "good"),
    "lucky": ("Lucky", "luck"),
    "unlucky": ("Unlucky", "luck"),
}


def position_label(index):
    """A position's name in the review: the number of moves played to reach it,
    so position 1 is the board after the first move."""
    return f"Position {index}" if index else "Start"


def _player_card(report, seat, name):
    player = report["players"][seat]
    return {
        "seat": seat,
        "name": name or f"Player {seat}",
        "empty": player["analysed"] == 0,
        **player,
    }


def _revealed(game, marker, card):
    """The identity a face-down card turned out to have, from the final board -
    None for a face-up card, and for one the game never turned over (a move
    that was best but not played may still be sitting there face-down)."""
    if not card.facedown:
        return None
    final = game.board[marker[0]][marker[1]]
    return None if final.facedown else final


def _chart(report, game, history_index):
    """Bar-per-move swing chart: each bar is what the position was worth on the
    P1 - P2 axis before that move, the last one the score actually reached.
    Bars are clickable, jumping the board to that position."""
    records = report["moves"]
    points = [
        {
            "index": record["index"],
            "seat": record["seat"],
            "value": record["value_before"],
            "final": False,
        }
        for record in records
    ]
    points.append(
        {
            "index": report["total"],
            "seat": None,
            "value": report["final_diff"],
            "final": True,
        }
    )

    span = max(_MIN_AXIS_POINTS, max(abs(point["value"]) for point in points))
    plot_top = _CHART_PAD_TOP
    plot_height = _CHART_HEIGHT - _CHART_PAD_TOP - _CHART_PAD_BOTTOM
    zero_y = plot_top + plot_height / 2
    scale = (plot_height / 2) / span
    slot = (_CHART_WIDTH - _CHART_PAD_LEFT - _CHART_PAD_RIGHT) / len(points)

    last = len(points) - 1
    for position, point in enumerate(points):
        value = point["value"]
        height = abs(value) * scale
        left = _CHART_PAD_LEFT + position * slot
        labelled = (
            point["final"]
            or position in (0, last)
            or point["index"] % _LABEL_EVERY == 0
        )
        point.update(
            {
                "x": left + slot * (1 - _BAR_FILL) / 2,
                "width": slot * _BAR_FILL,
                "y": zero_y - height if value > 0 else zero_y,
                "height": max(height, 1.0),
                "slot_x": left,
                "slot_mid": left + slot / 2,
                "slot_width": slot,
                "leader": 1 if value > 0 else (2 if value < 0 else 0),
                "current": point["index"] == history_index,
                "name": "Final score" if point["final"] else position_label(point["index"]),
                "label": (
                    "final" if point["final"] else str(point["index"] or "start")
                ) if labelled else None,
            }
        )
    return {
        "label_y": plot_top + plot_height + 15,
        "width": _CHART_WIDTH,
        "height": _CHART_HEIGHT,
        "plot_top": plot_top,
        "plot_bottom": plot_top + plot_height,
        "left": _CHART_PAD_LEFT,
        "right": _CHART_WIDTH - _CHART_PAD_RIGHT,
        "zero_y": zero_y,
        "span": span,
        "points": points,
    }


def _move_rows(report, game, p1_name, p2_name, analysis):
    """One row per move of the game, oldest first, numbered by the position it
    was played from (the one the row opens). Moves not valued yet carry
    just the card taken; valued ones add what they cost and any badge."""
    records = {record["index"]: record for record in report["moves"]} if report else {}
    total = len(game.moves)
    rows = []
    for index, marker in enumerate(game.moves):
        seat = 1 if index % 2 == 0 else 2
        record = records.get(index)
        card = game.undo(total - index).board[marker[0]][marker[1]]
        row = {
            "index": index,
            "position": index or "Start",
            "player_name": p1_name if seat == 1 else p2_name,
            "marker": marker,
            "card": card,
            "revealed": _revealed(game, marker, card),
            "solved": record is not None,
            "badge": None,
        }
        if record is not None:
            row.update(_verdict(record, game, analysis.get(index)))
        rows.append(row)
    return rows


def _verdict(record, game, compared=None):
    """What a valued move's row says: its badge, what the choice of move cost,
    the luck of the card it turned over (None if face-up), and the better move
    when it was a clear error. `compared` is the position's
    comparison-table entry: once finished, the row quotes its cost and best
    move, since the table breaks ties differently (see cardgame.valuation) and
    the two are shown together."""
    badge = next(
        (tag["kind"] for tag in record["tags"] if tag["kind"] in NOTABLE_TAGS), None
    )
    label, colour = _BADGES.get(badge, (None, None))
    cost, best_marker, played_best = (
        record["cost"], record["best_marker"], record["played_best"]
    )
    if compared and "streaming" not in compared:
        cost = -compared[record["marker"]]["combined"]
        best_marker = next(m for m, move in compared.items() if move["best"])
        played_best = best_marker == record["marker"] or (played_best and cost == 0)
    position = game.undo(len(game.moves) - record["index"])
    best_card = position.board[best_marker[0]][best_marker[1]]
    error = badge in ("blunder", "missed_critical", "mistake")
    luck = round(record["luck"], 2) if record["card"].facedown else None
    return {
        "badge": label,
        "colour": colour,
        "best": played_best,
        "points": None if played_best else -cost,
        "luck": luck,
        "better": {
            "marker": best_marker,
            "card": best_card,
            "revealed": _revealed(game, best_marker, best_card),
        } if error and not played_best else None,
        "hint": _hint(badge, record, cost, played_best, luck),
    }


def _hint(badge, record, cost, played_best, luck):
    """The hover text explaining a row: the choice of move, then the luck."""
    choice = _choice_hint(badge, record, cost, played_best)
    if not luck:
        return choice
    return f"{choice}. The card turned over was {abs(luck):.2f} pts {'better' if luck > 0 else 'worse'} than average for this player"


def _choice_hint(badge, record, cost, played_best):
    if badge == "critical_found":
        return f"The only move that held the position: every alternative was at least {record['critical_gap']:.2f} pts worse"
    if played_best:
        return "Best move"
    if cost < 0:
        return f"Averaged {-cost:.2f} pts more than the best move, but with a worse chance of winning"
    lost = f"Gave away {cost:.2f} pts" if cost >= 0.005 else "Very slightly worse than the best move"
    if badge == "missed_critical":
        lost = f"Missed the only move that held the position. {lost}"
    return lost + (" and cost the result" if record["result_loss"] >= RESULT_FLIP_PCT else "")


def _account(account, p1_name, p2_name):
    """The final score difference as a sum, from Player 1's side: what the
    first solved position was worth, plus luck and errors since. Rounded so the
    figures shown add up exactly."""
    if account is None:
        return None
    start = account["start_index"]
    lines = [
        (f"Evaluation at {f'position {start}' if start else 'the start'}", account["start_value"]),
        ("Lucky face-down cards", account["lucky_p1"]),
        ("Unlucky face-down cards", account["unlucky_p1"]),
        (f"{p1_name}'s non-optimal moves", -account["p1_loss"]),
        (f"{p2_name}'s non-optimal moves", account["p2_loss"]),
    ]
    # Largest remainder: round down to hundredths, then hand out what's missing.
    exact = [round(100 * value, 6) for _label, value in lines]
    cents = [math.floor(value) for value in exact]
    short = 100 * account["final_diff"] - sum(cents)
    by_remainder = sorted(range(len(lines)), key=lambda i: cents[i] - exact[i])
    for i in by_remainder[:short]:
        cents[i] += 1
    return {
        "lines": [
            {"label": label, "value": value / 100}
            for (label, _value), value in zip(lines, cents)
        ],
        "final": account["final_diff"],
    }


def game_report_context(values, game, p1_name, p2_name, history_index, analysis=None):
    """Build the game-report panel's context. The move list is always there;
    `solved` is False, and the rest absent, until a position has been valued.
    Rebuilt on every render, so it fills out live as the valuation worker
    reaches further back through the game. `analysis` is the move-comparison
    cache, which the move list quotes where it has a result."""
    report = build_report(game, values)
    p1_display = p1_name or "Player 1"
    p2_display = p2_name or "Player 2"
    moves = _move_rows(report, game, p1_display, p2_display, analysis or {})
    if report is None:
        return {"solved": False, "moves": moves, "history_index": history_index}
    return {
        "solved": True,
        "players": [
            _player_card(report, 1, p1_display),
            _player_card(report, 2, p2_display),
        ],
        "p1_name": p1_display,
        "p2_name": p2_display,
        "chart": _chart(report, game, history_index),
        "moves": moves,
        "account": _account(report["account"], p1_display, p2_display),
        "analysed": report["analysed"],
        "total": report["total"],
        "first_position": report["first_index"],
        "partial": report["analysed"] < report["total"],
        "history_index": history_index,
    }
