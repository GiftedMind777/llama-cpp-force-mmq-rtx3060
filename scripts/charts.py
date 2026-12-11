"""Generates the charts in charts/ from the benchmark JSON files."""
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "resultados"
NEW = HERE.parent / "results-cooldown"
OUT = HERE.parent / "charts"

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#5c5b57", "#e6e5e0"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 15,
})


def load(path):
    return {(t["n_prompt"], t["n_gen"]): t["avg_ts"] for t in json.loads(path.read_text())}


new = [(i, "mmq" if "mmq" in p.name else "std", load(p))
       for i in range(1, 8) for p in NEW.glob(f"{i}-*.json")]


def figure(title, subtitle, foot):
    fig = plt.figure(figsize=(16, 9), dpi=100)
    fig.text(.05, .93, title, fontsize=28, fontweight="bold", va="top")
    fig.text(.05, .85, subtitle, fontsize=17, color=MUTED, va="top")
    fig.text(.05, .035, foot, fontsize=13, color=MUTED)
    return fig


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def legend(fig):
    for x, color, label in ((.05, BLUE, "Standard build"), (.22, ORANGE, "With GGML_CUDA_FORCE_MMQ=ON")):
        fig.add_artist(Rectangle((x, .757), .012, .021, color=color, transform=fig.transFigure))
        fig.text(x + .018, .768, label, fontsize=15, va="center")


# 1. Bars: session with cooldown
fig = figure("llama.cpp throughput with and without FORCE_MMQ",
             "RTX 3060 Laptop 6 GB · CUDA arch 86 · Mistral 7B Q4_0 · tokens per second (higher is better)",
             "Mean of 4 standard and 3 FORCE_MMQ runs (5 repetitions each), with cooldown between runs. llama.cpp ece963f, CUDA 13.0.")
legend(fig)
panels = [("Prompt processing", [("512 tokens", (512, 0)), ("2048 tokens", (2048, 0))], "{:,.0f}", .07),
          ("Generation", [("32 tokens", (0, 32)), ("128 tokens", (0, 128))], "{:.1f}", .56)]
for name, tests, fmt, left in panels:
    ax = fig.add_axes([left, .14, .39, .52])
    clean(ax)
    top = 0
    for j, (label, key) in enumerate(tests):
        for build, color, off in (("std", BLUE, -.18), ("mmq", ORANGE, .18)):
            v = st.mean(r[key] for _, b, r in new if b == build)
            top = max(top, v)
            ax.bar(j + off, v, .33, color=color)
            ax.annotate(fmt.format(v), (j + off, v), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=17, fontweight="bold")
    ax.set_xticks([0, 1], [t[0] for t in tests])
    ax.set_ylim(0, top * 1.15)
    ax.set_title(name, loc="left", fontsize=18, pad=14)
fig.savefig(OUT / "1-resultado.png")
plt.close(fig)

# 2. Run by run: without and with cooldown
old_order = [("std", 1), ("mmq", 1), ("mmq", 2), ("std", 2), ("std", 3), ("mmq", 3)]
old = [(b, load(OLD / f"{'normal' if b == 'std' else 'mmq'}-{n}.json")) for b, n in old_order]
fig = figure("Generation speed, run by run",
             "128-token generation, tokens per second, in the order the runs happened. Same two builds in both sessions.",
             "Each dot is the mean of 5 repetitions. The cause of the late drop in session 1 was not measured (no telemetry was saved).")
legend(fig)
sessions = [("Session 1: back to back", old, .07),
            ("Session 2: cooldown between runs", [(b, r) for _, b, r in new], .56)]
for name, runs, left in sessions:
    ax = fig.add_axes([left, .16, .39, .50])
    clean(ax)
    for i, (b, r) in enumerate(runs, 1):
        v = r[(0, 128)]
        ax.plot(i, v, "o" if b == "std" else "s", ms=15, color=BLUE if b == "std" else ORANGE)
        ax.annotate(f"{v:.1f}", (i, v), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=15)
    ax.set_xlim(.4, 7.6)
    ax.set_ylim(0, 60)
    ax.set_xticks(range(1, len(runs) + 1))
    ax.set_xlabel("run #")
    ax.set_title(name, loc="left", fontsize=18, pad=14)
fig.savefig(OUT / "2-variacion.png")
plt.close(fig)

# 3. Source excerpt
fig = figure("Why the flag does nothing on this GPU",
             "ggml/src/ggml-cuda/mmq.cu, function ggml_cuda_should_use_mmq (excerpt, comments added)",
             "llama.cpp commit ece963f. GPU code compared with cuobjdump -sass on the two builds of libggml-cuda.so.")
fig.add_artist(Rectangle((.05, .25), .90, .52, color="#f4f3ef", transform=fig.transFigure))
code = [
    ("if (turing_mma_available(cc)) {      // NVIDIA, built for arch >= 75", True),
    ("    return true;                     // arch 86 always exits here", True),
    ("}", True),
    ("if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {", False),
    ("    return false;", False),
    ("}", False),
    ("#ifdef GGML_CUDA_FORCE_MMQ", False),
    ("    return true;                     // never reached on arch 86", False),
    ("#endif", False),
]
for i, (line, hot) in enumerate(code):
    fig.text(.075, .72 - i * .052, line, family="DejaVu Sans Mono", fontsize=19,
             color=INK if hot else MUTED, fontweight="bold" if hot else "normal")
fig.text(.05, .17, "Result: the GPU machine code of both builds is identical.", fontsize=22, fontweight="bold")
fig.text(.05, .115, "SHA-256 of both disassemblies: 1f9d04a8e7e7b9ca…", fontsize=16, family="DejaVu Sans Mono", color=MUTED)
fig.savefig(OUT / "3-codigo.png")
plt.close(fig)
