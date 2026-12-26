"""results/training.json and results/training_log.jsonl from a run folder."""
import json, pathlib, shutil, sys
folder, R = pathlib.Path(sys.argv[1]), pathlib.Path(__file__).resolve().parent.parent / "results"
log = [json.loads(l) for l in (folder / "log.jsonl").read_text().splitlines()]
tot = lambda k: sum(r[k] for r in log)
shutil.copy(folder / "log.jsonl", R / "training_log.jsonl")
(R / "training.json").write_text(json.dumps(dict(
    config=json.loads((folder / "config.json").read_text()), games=tot("games"), positions=tot("positions"),
    simulations=tot("sims"), network_evaluations=tot("evals"), training_steps=tot("steps"),
    hours_self_play=round(tot("play_seconds") / 3600, 2), hours_total=round(tot("seconds") / 3600, 2)), indent=1) + "\n")
