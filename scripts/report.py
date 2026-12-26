"""Print every reported table as markdown, from results/*.json and the training log summary."""
import json, pathlib

R = pathlib.Path(__file__).resolve().parent.parent / "results"
read = lambda n: json.loads((R / f"{n}.json").read_text())
pc = lambda v: f"{100*v[0]:.1f} ({100*v[1]:.1f}–{100*v[2]:.1f})"
S = ["opening", "early middle", "late middle", "endgame", "all"]


def table(title, head, rows):
    print(f"\n### {title}\n\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")


for key, name in (("result", "Keeps the best result"), ("exact", "Also the fastest win or slowest loss")):
    table(f"{name}: % of test positions (95% interval)", ["player", "games", "sims", *S],
          [[r["player"], "" if r["games"] is None else f"{r['games']:,}", r["sims"]] + [pc(r["stages"][s][key]) for s in S]
           for r in read("moves")])
e = read("elo")
table(f"Elo, {e['games_per_pair']} games per pair, {e['anchor']}", ["player", "games", "Elo", "95% interval"],
      [[p["name"], f"{p['games']:,}" if "games" in p else "", p["elo"], f"{p['low']} to {p['high']}"] for p in e["players"]])
table("Matches: score %, 400 games each", ["checkpoint", "sims", "opponent", "score", "W/D/L", "moving first", "moving second"],
      [[r["generation"], r["sims"], r["opponent"], pc(r["score"]), f"{r['wins']}/{r['draws']}/{r['losses']}",
        f"{100*r['moving_first']:.1f}", f"{100*r['moving_second']:.1f}"] for r in read("baselines")])
table("Equal time, one thread, 200 games each", ["network sims", "plain sims", "ms per move, network", "ms per move, plain", "score", "W/D/L"],
      [[r["sims"], f"{r['plain_sims']:,}", r["net_ms_per_move"], r["plain_ms_per_move"], pc(r["score"]),
        f"{r['wins']}/{r['draws']}/{r['losses']}"] for r in read("equal_time")])
f = read("first_player")
table("Checkpoint against itself from the empty board, 400 games", ["checkpoint", "first wins", "draws", "second wins", "distinct games", "own estimate for first player", "visits per column"],
      [[r["generation"], r["first_wins"], r["draws"], r["second_wins"], r["distinct_games"],
        f"{50+50*r['empty_board_value']:.0f}%", r["empty_board_visits"]] for r in f["head_to_head"]])
table("Against the perfect player, agent first", ["checkpoint", "sims", "games", "W/D/L", "distinct games"],
      [[r["generation"], r["sims"], r["games"], f"{r['wins']}/{r['draws']}/{r['losses']}", r["distinct_games"]] for r in read("versus_perfect")])
if "training" in {p.stem for p in R.glob("*.json")}:
    print("\n### Training\n\n" + json.dumps(read("training"), indent=1))
