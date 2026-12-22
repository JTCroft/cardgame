"""A ready-made finished game to develop the review page against.

Playing a game out and waiting for its post-game analysis takes minutes, which
is a poor loop when what you're changing is the review page. This module plays
one bot-vs-bot game, analyses it, and saves both to a file; the server then
inserts it into the finished-games history on start, where it appears in /rooms
and reviews at /review/demo exactly like a real finished game.

    uv run cardgame-demo generate --out data/demo_game.pkl
    CARDGAME_DEMO_GAME=data/demo_game.pkl uv run cardgame-web

Analysis is the slow part, and it gets slower the further back through the game
it reaches - so the generator saves after every position and resumes where it
left off. Run it again on the same file to push the review's coverage deeper
(`--fresh` plays a new game instead), and stop it whenever the coverage is
enough; what it has analysed is already on disk.

The file is a pickle of the game's save string plus the per-move analyses (the
analyse_moves dicts the review reads); it holds only Game/Card/Eval/Counter
values, all of which pickle by value. Regenerate it if those change.
"""

import argparse
import os
import pickle
import random
import threading
import time

from ..ai import choose_move, choose_placement
from ..analysis import analyse_moves_by_deadline
from ..game import Game
from ..valuation import extend_values
from .rooms import RoomState, finished_rooms, finished_rooms_lock, normalize_code

__all__ = ("generate", "install_demo_game")

# Fixture files to install, os.pathsep-separated (so several demo games can be
# installed at once). Unset means none.
DEMO_PATH_ENV = "CARDGAME_DEMO_GAME"

# Each fixture carries the room code it claims to have been played in; the
# review URL is that code lower-cased, so it's stable across restarts.
DEFAULT_CODE = "DEMO"
DEMO_NAMES = ("Bot A", "Bot B")

# Per-position ceiling when analysing the fixture. Generous - this runs once,
# offline, and the deeper positions near the middle of the game are where the
# review gets interesting, so it's worth waiting for them.
_ANALYSIS_SECONDS = 1800.0

# Default share of moves played at random rather than by the bot - see
# _play_game. Enough to seed a handful of errors for the report to find.
_NOISE = 0.3

# Defaults picked by searching seeds for a game whose report exercises every
# kind of key moment (mistake, blunder, missed and found critical moves, lucky
# and unlucky reveals). The bot is time-budgeted, so a slower or faster machine
# can still play a different game - try another --seed if this one comes out
# dull.
_SEED = 6
_MOVE_SECONDS = 2


def _play_game(time_budget, noise, seed=None):
    """One complete bot-vs-bot game, marker placement included.

    `noise` is the chance of playing a random legal move instead of the bot's
    choice. Some is wanted: over the stretch the review analyses, the bot
    solves exactly and so plays perfectly, and a flawless game exercises none
    of the report's mistake, blunder or missed-critical-move paths.
    """
    if seed is not None:
        random.seed(seed)
    game = Game.deal(marker=None)
    game = game.place_marker(*choose_placement(game, time_budget=time_budget))
    while game.legal_moves:
        if noise and random.random() < noise:
            row, col = random.choice(sorted(game.legal_moves))
        else:
            row, col = choose_move(game, time_budget=time_budget)
        # As in the live server: a face-down card resolves to a random unseen one.
        game = random.choice(game.move(row, col))
    return game


def _value_tail(game, values, seconds, on_result):
    """Value played positions backwards for the game report - one solve each,
    so this reaches much further back than the per-move analysis below (see
    cardgame.valuation)."""
    total = len(game.moves)
    def progress(index):
        print(f"  valued move {index + 1}/{total}", flush=True)
        on_result()
    if extend_values(game, values, time.monotonic() + seconds, on_result=progress):
        first = min(i for i in values if i != total) + 1
        print(f"  valued back to move {first}", flush=True)
    return values


def _analyse_tail(game, analysis, seconds, on_result):
    """Analyse played positions backwards from the end into `analysis`, skipping
    any already there, and stopping once one outruns the deadline - everything
    deeper only costs more. `on_result` is called after each one lands, so a
    long run can be saved as it goes and interrupted at any point.

    One at a time, deliberately. Cost grows several-fold per position, so a
    batch's wall time is the deepest position in it whether or not the rest run
    alongside - and those deeper ones are exactly the ones that won't finish.
    Running them anyway just takes cores away from the one position still
    within reach of the deadline.

    Not bounded by analysis_feasible either: that's the live server's policy,
    whereas this runs once, offline,
    where the only real limit is how long you're willing to wait.
    """
    total = len(game.moves)
    for index in reversed(range(total)):
        if index in analysis:
            continue
        started = time.monotonic()
        data = analyse_moves_by_deadline(
            game.undo(total - index), started + seconds
        )
        elapsed = time.monotonic() - started
        if data is None:
            print(
                f"  move {index + 1}/{total}: gave up after {elapsed:.0f}s"
                " - deeper positions would only cost more",
                flush=True,
            )
            break
        analysis[index] = data
        print(f"  analysed move {index + 1}/{total} in {elapsed:.1f}s", flush=True)
        on_result()
    return analysis


def generate(
    out,
    time_budget=_MOVE_SECONDS,
    seconds=_ANALYSIS_SECONDS,
    noise=_NOISE,
    seed=_SEED,
    fresh=False,
    code=DEFAULT_CODE,
):
    """Play and analyse a game, writing the fixture to `out` as it goes.

    Re-running against an existing fixture resumes it: the same game is kept
    and its analysis extended one position deeper at a time, so the demo can be
    deepened over several runs (or a long one stopped part way) rather than
    having to finish in a sitting. `fresh` plays a new game instead.
    """
    payload = None if fresh else _load(out)
    if payload is None:
        print(
            f"playing a bot-vs-bot game ({time_budget}s per move, "
            f"{noise:.0%} random moves)...",
            flush=True,
        )
        game = _play_game(time_budget, noise, seed)
        payload = {
            "save": game.save(),
            "code": code,
            "p1_name": DEMO_NAMES[0],
            "p2_name": DEMO_NAMES[1],
            "values": {},
            "analysis": {},
        }
    else:
        game = Game.load(payload["save"])
        payload.setdefault("values", {})
        print(
            f"resuming {out}: {len(payload['values'])} positions valued, "
            f"{len(payload['analysis'])} moves analysed"
        )
    total = len(game.moves)
    print(
        f"  {total} moves, final score {game.p1.score()} - {game.p2.score()}; "
        f"analysing backwards, up to {seconds:.0f}s per position...",
        flush=True,
    )

    def save():
        _save(out, payload)

    try:
        _value_tail(game, payload["values"], seconds, save)
        _analyse_tail(game, payload["analysis"], seconds, save)
    except KeyboardInterrupt:
        # Everything analysed so far is already on disk; the position that was
        # in flight runs on to its own deadline before the process can exit.
        print("interrupted - keeping what has been analysed", flush=True)
    save()
    analysed, valued = payload["analysis"], payload["values"]
    played = [index for index in valued if index != total]
    print(
        f"wrote {out}: {len(played)} of {total} positions valued"
        + (f" back to move {min(played) + 1}" if played else "")
        + f"; {len(analysed)} moves analysed"
        + (f" back to move {min(analysed) + 1}" if analysed else "")
    )
    return payload


def _load(path):
    """The fixture at `path`, or None if there isn't one to resume."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _save(path, payload):
    """Write the fixture, atomically - a long run rewrites the file after every
    position, and a server may be reading it (or about to) the whole time."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    temp = f"{path}.tmp"
    with open(temp, "wb") as handle:
        pickle.dump(payload, handle)
    os.replace(temp, path)


def _entry_from(game, code, p1_name, p2_name, analysis, values):
    """Freeze a game into a finished_rooms entry, the same shape
    game_flow.record_room_finished_locked builds (its summary fields come from
    the same helper), but without a live room or its analysis worker."""
    from .rendering import room_summary_locked

    room = RoomState(game=game)
    room.seats = {1: f"{code}-p1", 2: f"{code}-p2"}
    room.player_names = {f"{code}-p1": p1_name, f"{code}-p2": p2_name}
    entry = room_summary_locked(code, room)
    entry.update(
        {
            "id": code.lower(),
            "game": game,
            "history_index": {},
            "sids": {},
            "values": values,
            "values_lock": threading.Lock(),
            "analysis": analysis,
            "analysis_inflight": set(),
            "analysis_calc_started": {},
            # In the past: no worker is coming, so unanalysed positions offer
            # their "Calculate" button straight away.
            "analysis_deadline": time.monotonic() - 1,
        }
    )
    return entry


def install_demo_game(path):
    """Insert one fixture file into the finished-games history, replacing any
    entry it already has there. Returns the entry, or None if the file is
    missing."""
    if not os.path.exists(path):
        print(
            f"{DEMO_PATH_ENV} names {path}, which does not exist - generate it with:\n"
            f"  cardgame-demo generate --out {path}"
        )
        return None
    payload = _load(path)
    game = Game.load(payload["save"])
    code = payload.get("code", DEFAULT_CODE)
    entry = _entry_from(
        game,
        code,
        payload["p1_name"],
        payload["p2_name"],
        payload.get("analysis") or {},
        payload.get("values") or {},
    )
    with finished_rooms_lock:
        finished_rooms[:] = [e for e in finished_rooms if e["id"] != entry["id"]]
        finished_rooms.append(entry)
    played = [index for index in entry["values"] if index != len(game.moves)]
    print(
        f"demo game installed at /review/{entry['id']} "
        f"({len(played)} of {len(game.moves)} positions valued, "
        f"{len(entry['analysis'])} moves analysed)"
    )
    return entry


def install_demo_games():
    """Insert every fixture CARDGAME_DEMO_GAME names into the finished-games
    history. Called on server start; a no-op unless the variable is set."""
    paths = [p for p in os.environ.get(DEMO_PATH_ENV, "").split(os.pathsep) if p]
    return [entry for entry in map(install_demo_game, paths) if entry is not None]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="play and analyse a game, then save it")
    gen.add_argument("--out", default="data/demo_game.pkl", help="fixture file to write")
    gen.add_argument(
        "--time-budget", type=float, default=_MOVE_SECONDS, help="seconds per bot move"
    )
    gen.add_argument(
        "--seconds", type=float, default=_ANALYSIS_SECONDS,
        help="deadline for analysing a single position",
    )
    gen.add_argument(
        "--fresh", action="store_true",
        help="play a new game instead of resuming the fixture at --out",
    )
    gen.add_argument(
        "--code", default=DEFAULT_CODE,
        help="4-letter room code the game claims to have been played in; the "
             "review URL is /review/<code lower-cased>",
    )
    gen.add_argument(
        "--noise", type=float, default=_NOISE,
        help="chance of a random move instead of the bot's, to seed mistakes",
    )
    gen.add_argument(
        "--seed", type=int, default=_SEED, help="seed the deal, reveals and noise"
    )
    args = parser.parse_args(argv)
    code = normalize_code(args.code)
    if code is None:
        parser.error("--code must be 4 letters, like DEMO or TEST")
    generate(
        args.out, args.time_budget, args.seconds, args.noise, args.seed,
        args.fresh, code,
    )


if __name__ == "__main__":
    main()
