"""Figures for the README and write-up, drawn from results/*.json."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
BG, INK, SOFT, GRID = "#efe8d3", "#1b2f2a", "#465a50", "#d2c7a5"
STAGE = {"opening": "#b87008", "early middle": "#0c8263", "late middle": "#7a4fa0", "endgame": "#3b86c4"}
PINE = "#0c8263"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
                     "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "lines.linewidth": 2,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": .8,
                     "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold"})


def read(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def ends(ax, x, items, gap):
    """Direct labels at line ends, nudged apart."""
    last = 1e9
    for y, text, colour in sorted(items, reverse=True):
        y = last = min(y, last - gap)
        ax.annotate(text, (x, y), xytext=(9, 0), textcoords="offset points", va="center", color=INK, fontsize=9, annotation_clip=False)
        ax.annotate("●", (x, y), xytext=(2, 0), textcoords="offset points", va="center", color=colour, fontsize=6, annotation_clip=False)


def save(fig, name):
    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    fig.savefig(out / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def perfect_moves():
    rows = read("moves")
    chance = next(r for r in rows if r["player"] == "random")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, sims, title in zip(axes, (0, 200), ("Network alone", "Network with 200 simulations")):
        run = [r for r in rows if r["generation"] is not None and r["sims"] == sims]
        x = [r["games"] / 1000 for r in run]
        items = []
        for s, colour in STAGE.items():
            v = [[100 * a for a in r["stages"][s]["result"]] for r in run]
            ax.fill_between(x, [a[1] for a in v], [a[2] for a in v], color=colour, alpha=.13, lw=0)
            ax.plot(x, [a[0] for a in v], color=colour)
            items.append((v[-1][0], f"{s} {v[-1][0]:.0f}%", colour))
        c = 100 * chance["stages"]["all"]["result"][0]
        ax.axhline(c, color=SOFT, lw=1, ls=(0, (4, 3)))
        ax.annotate(f"random moves {c:.0f}%", (x[-1], c), xytext=(0, -11), textcoords="offset points",
                    ha="right", color=SOFT, fontsize=9)
        ends(ax, x[-1], items, 4.2)
        ax.set(title=title, xlabel="self-play games (thousands)", ylim=(8, 103), xlim=(0, x[-1]))
    axes[0].set_ylabel("perfect moves, % of test positions")
    fig.subplots_adjust(wspace=.42)
    save(fig, "perfect_moves.png")


def elo():
    d = read("elo")["players"]
    gens = [p for p in d if p["name"].startswith("gen")]
    x = [p["games"] / 1000 for p in gens]
    fig, ax = plt.subplots(figsize=(7.4, 4))
    ax.fill_between(x, [p["low"] for p in gens], [p["high"] for p in gens], color=PINE, alpha=.18, lw=0)
    ax.plot(x, [p["elo"] for p in gens], color=PINE, marker="o", ms=5, mec=BG, mew=1.2)
    for p in d:
        if not p["name"].startswith("gen"):
            ax.axhline(p["elo"], color=SOFT, lw=1, ls=(0, (4, 3)))
            name = p["name"].replace("plain search ", "plain search, ")
            ax.annotate(name + (" sims" if "plain" in name else " moves"), (1, p["elo"]), xycoords=("axes fraction", "data"),
                        xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=SOFT)
    ax.set(title="Rating over training (200 simulations per move)", xlabel="self-play games (thousands)", ylabel="Elo",
           xlim=(-2, x[-1] * 1.02))
    save(fig, "elo.png")


if __name__ == "__main__":
    perfect_moves()
    elo()
