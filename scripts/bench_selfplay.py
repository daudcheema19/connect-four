"""Self-play throughput of one worker: games per second at several settings."""
import pathlib, sys
import torch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from c4.net import Net, load
from c4.selfplay import Bf16Evaluator, play_games
torch.set_num_threads(1)
torch.manual_seed(0)
net = load(sys.argv[1]) if len(sys.argv) > 1 else Net().eval()
ev = Bf16Evaluator(net)
play_games(ev, 2, 2, 5, 0)
for slots, sims in ((128, 100), (256, 100), (128, 200), (256, 200)):
    _, s = play_games(ev, slots, slots, sims, 1)
    print(f"slots {slots} sims {sims}: {s['games']/s['seconds']:.2f} games/s "
          f"{s['evals']/s['seconds']:.0f} evals/s {s['sims']/s['seconds']:.0f} sims/s "
          f"batch {s['evals']/s['batches']:.0f} length {s['mean_length']:.1f}", flush=True)
