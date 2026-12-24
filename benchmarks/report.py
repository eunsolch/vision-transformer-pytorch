"""Tables and figures from the raw results. Nothing here contains a measured number.

    python -m benchmarks.report              # rewrites the figures and the tables in the documentation
    python -m benchmarks.report --check      # fails if a table does not match the raw results
    python -m benchmarks.report --collect    # first copies runs and chosen weights from the data folder; needs the dataset
    python -m benchmarks.report --results artifacts/my-mac    # own results: writes tables.md there, and figures if it has a test.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import statistics
from pathlib import Path

import numpy as np

from wafer_vit import metrics, models
from wafer_vit.labels import CLASSES, DEFECTS, NONE
from wafer_vit.train import LEARNING_RATES, SEEDS, Settings

from . import stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS, WEIGHTS = ROOT / "docs/results", ROOT / "weights"
PAGES = ("README.md", "docs/results/README.md")
NAMES = models.NAMES
LOCAL = ("Edge-Loc", "Loc", "Scratch")  # named in docs/protocol.md before the test
# Checked for colour-blind readers in all pairs. Markers and labels carry the same information.
COLOURS = {"cnn": "#257de0", "vit-8": "#f47230", "vit-4": "#8e2f8f"}
MARKERS = {"cnn": "o", "vit-8": "s", "vit-4": "D"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


# --- Raw results ----------------------------------------------------------------------------


FILES = {"dataset": "dataset.json", "lots": "lots.csv", "parity": "parity.json", "test": "test.json", "answers": "test_predictions.csv", "runs": "runs", "latency": "latency.jsonl", "latency_environment": "latency_environment.json"}


def load(results: Path = RESULTS) -> dict:
    """All raw results. What an own folder does not contain is taken from the published ones and named under "published"."""
    data = {"published": [name for name in FILES.values() if not (results / name).exists()]}
    for key, name in FILES.items():
        path = (RESULTS if name in data["published"] else results) / name
        if key == "runs":
            data[key] = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(path.glob("*.json"))}
        elif path.suffix == ".csv":
            with path.open(encoding="utf-8", newline="") as f:
                data[key] = list(csv.DictReader(f))
        else:
            text = path.read_text(encoding="utf-8")
            data[key] = [json.loads(line) for line in text.splitlines()] if path.suffix == ".jsonl" else json.loads(text)
    return data


def final_runs(data: dict, name: str) -> list[dict]:
    rate = data["test"]["learning_rates"][name]
    return [data["runs"][Settings(name, rate, seed).folder] for seed in SEEDS]


def tested(data: dict, name: str, wafers: str = "metrics") -> list[dict]:
    """The metrics of the three seeds on the test part, or on its wafers "without_near_copies"."""
    return [data["test"]["models"][f"{name}, seed {seed}"][wafers] for seed in SEEDS]


def mean(values) -> float:
    return statistics.fmean(values)


def published_seed(data: dict, name: str) -> int:
    """The seed whose weights are in the repository: the best one in validation, never chosen by the test."""
    return max(SEEDS, key=lambda s: final_runs(data, name)[s]["best_macro_f1"])


def collect(data_folder: Path, results: Path = RESULTS, weights: Path = WEIGHTS) -> None:
    from wafer_vit.train import chosen_learning_rates

    runs, chosen = data_folder / "runs", None
    chosen = chosen_learning_rates(runs)
    wanted = {Settings(n, rate, SEEDS[0]).folder for n in ("cnn", "vit-8") for rate in LEARNING_RATES} | {Settings(n, chosen[n], s).folder for n in NAMES for s in SEEDS}
    for folder in (results / "runs", weights):
        folder.mkdir(parents=True, exist_ok=True)
    found = {}
    for name in sorted(wanted):
        shutil.copyfile(runs / name / "run.json", results / "runs" / f"{name}.json")
        found[name] = json.loads((runs / name / "run.json").read_text(encoding="utf-8"))
    for name in NAMES:
        best = max((Settings(name, chosen[name], s).folder for s in SEEDS), key=lambda f: found[f]["best_macro_f1"])
        shutil.copyfile(runs / best / "best.safetensors", weights / f"{name}.safetensors")


# --- Tables ---------------------------------------------------------------------------------


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(["| " + " | ".join(r) + " |" for r in (header, ["---"] * len(header), *rows)])


def spread(values: list[float], digits: int = 3) -> str:
    return f"{mean(values):.{digits}f} ({min(values):.{digits}f} to {max(values):.{digits}f})"


def low_high(m: list[dict], digits: int = 3) -> str:
    values = [x["macro_f1"] for x in m]
    return f"{min(values):.{digits}f} to {max(values):.{digits}f}"


def overview_table(data: dict) -> str:
    cells, majority = stats.cells(data["latency"]), data["test"]["models"]["majority"]["metrics"]
    rows = [["Always \"none\"", "0", f"{majority['accuracy']:.1%}", f"{majority['macro_f1']:.3f}", f"{majority['normal_or_defective']['missed_share']:.0%}",
             f"{majority['normal_or_defective']['false_alarm_share']:.0%}", ""]]
    for name, label in NAMES.items():
        m = tested(data, name)
        rows.append([label, f"{final_runs(data, name)[0]['parameters']:,}", f"{mean(x['accuracy'] for x in m):.1%}", f"**{mean(x['macro_f1'] for x in m):.3f}** ({low_high(m)})",
                     f"{mean(x['normal_or_defective']['missed_share'] for x in m):.1%}", f"{mean(x['normal_or_defective']['false_alarm_share'] for x in m):.1%}",
                     f"{cells[name, 1]['median_ms']:.1f} ms"])
    return table(["Mean of three seeds", "Parameters", "Accuracy", "Macro F1 (lowest to highest seed)", "Patterns called \"none\"", "\"none\" called a pattern", "One wafer on the CPU"], rows)


def metrics_table(data: dict) -> str:
    keys = ("macro_f1", "accuracy", "weighted_f1", "balanced_accuracy")
    majority = data["test"]["models"]["majority"]["metrics"]
    rows = [["Always \"none\"", *(f"{majority[k]:.3f}" for k in keys)]]
    rows += [[label, *(spread([m[k] for m in tested(data, name)]) for k in keys)] for name, label in NAMES.items()]
    return table(["Mean of three seeds (lowest to highest)", "Macro F1", "Accuracy", "Weighted F1", "Balanced accuracy"], rows)


def near_copies_table(data: dict) -> str:
    """The addition to the protocol: the same predictions, without the wafers that have a near-copy in training or validation."""
    rows = [["Always \"none\"", *(f"{data['test']['models']['majority'][k]['macro_f1']:.3f}" for k in ("metrics", "without_near_copies"))]]
    rows += [[label, *(spread([m["macro_f1"] for m in tested(data, name, k)]) for k in ("metrics", "without_near_copies"))] for name, label in NAMES.items()]
    for name in data["test"]["comparisons"]:
        first, second = name.split(" against ")
        found = [data["test"][k][name] for k in ("comparisons", "comparisons_without_near_copies")]
        rows.append([f"{NAMES[second]} minus {NAMES[first]} (95% interval)", *(f"{c['difference']:+.3f} ({c['interval_95'][0]:+.3f} to {c['interval_95'][1]:+.3f}), {verdict(c, first, second)}" for c in found)])
    t = data["test"]
    return table(["Macro F1, mean of three seeds (lowest to highest)", f"All {t['wafers']:,} test wafers", f"Without the {t['near_copies']:,} near-copies"], rows)


def groups_table(data: dict) -> str:
    """Macro F1 in the two groups of lots that the dataset's authors labeled. Calculated after the test; the protocol did not plan it."""
    group = {r["lot"]: r["authors_group"] for r in data["lots"]}
    where, answers = np.array([group[r["lot"]] for r in data["answers"]]), {k: np.array([int(r[k]) for r in data["answers"]]) for k in data["answers"][0] if k != "lot"}
    parts = {name: where == name for name in ("Training", "Test")}

    def cell(name, mine):
        return spread([metrics.evaluate(answers["label"][mine], answers[f"{name}, seed {seed}"][mine])["macro_f1"] for seed in SEEDS])

    rows = [["Share of \"none\"", *(f"{(answers['label'][mine] == NONE).mean():.0%}" for mine in parts.values())]]
    rows += [[label, *(cell(name, mine) for mine in parts.values())] for name, label in NAMES.items()]
    return table(["Macro F1, mean of three seeds (lowest to highest)", *(f'Group "{name}", {mine.sum():,} test wafers' for name, mine in parts.items())], rows)


def classes_table(data: dict) -> str:
    rows = [[c, f"{tested(data, 'cnn')[0]['per_class'][c]['wafers']:,}", *(f"{mean(m['per_class'][c]['f1'] for m in tested(data, n)):.3f}" for n in NAMES)] for c in CLASSES]
    return table(["F1, mean of three seeds", "Test wafers", *NAMES.values()], rows)


def precision_recall_table(data: dict) -> str:
    rows = [[c, *(f"{mean(m['per_class'][c][k] for m in tested(data, n)):.3f}" for n in NAMES for k in ("precision", "recall"))] for c in CLASSES]
    return table(["Mean of three seeds", *(f"{k} {label}" for label in NAMES.values() for k in ("Precision", "Recall"))], rows)


def dataset_table(data: dict) -> str:
    d = data["dataset"]
    parts = [d["parts"][p]["classes"] for p in ("train", "validation", "test")]
    rows = [[c, f"{d['classes'][c]:,}", f"{d['classes'][c] / d['labeled']:.2%}", *(f"{p[c]:,}" for p in parts)] for c in CLASSES]
    rows.append(["**All**", f"**{d['labeled']:,}**", "", *(f"**{sum(p.values()):,}**" for p in parts)])
    rows.append(["Lots", f"{d['lots']['with_a_labeled_wafer']:,}", "", *(f"{d['parts'][p]['lots']:,}" for p in ("train", "validation", "test"))])
    return table(["Class", "Labeled wafers", "Share", "Training", "Validation", "Test"], rows)


def resizing_table(data: dict) -> str:
    return table(["Class", "Wafers larger than 64 dies on one side", "Defective dies lost, all wafers", "Defective dies lost, only the larger wafers"], [
        [c, f"{v['wafers_larger_than_the_image']:.1%}", f"{v['defective_dies_lost']:.1%}", f"{v['defective_dies_lost_by_larger_wafers']:.1%}"] for c, v in data["dataset"]["lost_by_resizing"].items()])


def search_table(data: dict) -> str:
    rows = []
    for name in ("cnn", "vit-8"):
        found = [data["runs"][Settings(name, rate, SEEDS[0]).folder]["best_macro_f1"] for rate in LEARNING_RATES]
        rows.append([NAMES[name], *(f"**{f:.4f}**" if rate == data["test"]["learning_rates"][name] else f"{f:.4f}" for rate, f in zip(LEARNING_RATES, found))])
    edge = [NAMES[name] for name in ("cnn", "vit-8") if data["test"]["learning_rates"][name] in (LEARNING_RATES[0], LEARNING_RATES[-1])]
    note = f"\n\nThe best learning rate of {' and '.join(edge)} is at the edge of the range. As the rules say, the range was not extended, so a better value may lie outside." if edge else ""
    return table(["Validation macro F1, seed 0", *(f"Learning rate {rate:g}" for rate in LEARNING_RATES)], rows) + note


def runs_table(data: dict) -> str:
    rows = []
    for name, label in NAMES.items():
        for seed, r, m in zip(SEEDS, final_runs(data, name), tested(data, name)):
            rows.append([label, f"{seed}{' (published)' if seed == published_seed(data, name) else ''}", str(r["best_epoch"]), f"{r['best_macro_f1']:.4f}", f"{m['macro_f1']:.4f}", f"{r['seconds'] / 60:.0f} min"])
    return table(["Model", "Seed", "Best epoch of 20", "Validation macro F1", "Test macro F1", "Training time, while the Mac was in use"], rows)


def verdict(comparison: dict, first: str, second: str) -> str:
    return {"second is better": f"{NAMES[second]} is better", "second is worse": f"{NAMES[first]} is better"}.get(comparison["verdict"], comparison["verdict"])


def comparisons_table(data: dict) -> str:
    rows = []
    for name, c in data["test"]["comparisons"].items():
        first, second = name.split(" against ")
        rows.append([f"{NAMES[second]} minus {NAMES[first]}", f"{c['difference']:+.4f}", f"{c['interval_95'][0]:+.4f} to {c['interval_95'][1]:+.4f}", f"**{verdict(c, first, second)}**"])
    return table(["Difference in macro F1", "Measured", "95% interval", "By the rule"], rows)


def recall_table(data: dict) -> str:
    """Recall differences per class. Nine intervals at once: a single one that misses 0 is only a hint."""
    c = data["test"]["comparisons"]
    rows = [[name, *(f"{100 * x['recall'][name]['difference']:+.1f} ({100 * x['recall'][name]['interval_95'][0]:+.1f} to {100 * x['recall'][name]['interval_95'][1]:+.1f})" for x in c.values())] for name in CLASSES]
    return table(["Recall difference in points (95% interval)", *(f"{NAMES[k.split(' against ')[1]]} minus {NAMES[k.split(' against ')[0]]}" for k in c)], rows)


def local_table(data: dict) -> str:
    """The localized patterns that docs/protocol.md names, with an interval for each model."""
    a, b = (data["test"]["comparisons"][k]["recall"] for k in ("cnn against vit-8", "vit-8 against vit-4"))

    def cell(value, interval):
        return f"{value:.3f} ({interval[0]:.3f} to {interval[1]:.3f})"

    return table(["Recall, mean of three seeds (95% interval)", *NAMES.values()], [
        [c, cell(a[c]["first"], a[c]["first_interval_95"]), cell(a[c]["second"], a[c]["second_interval_95"]), cell(b[c]["second"], b[c]["second_interval_95"])] for c in LOCAL])


def missed_table(data: dict) -> str:
    rows = [[c, f"{tested(data, 'cnn')[0]['per_class'][c]['wafers']:,}", *(f"{mean(m['normal_or_defective']['missed_by_class'][c] for m in tested(data, n)):.0f} "
             f"({mean(m['normal_or_defective']['missed_by_class'][c] / m['per_class'][c]['wafers'] for m in tested(data, n)):.1%})" for n in NAMES)] for c in DEFECTS]
    total = [mean(m["normal_or_defective"]["missed"] for m in tested(data, n)) for n in NAMES]
    share = [mean(m["normal_or_defective"]["missed_share"] for m in tested(data, n)) for n in NAMES]
    rows.append(["**All patterns**", f"{tested(data, 'cnn')[0]['normal_or_defective']['defective']:,}", *(f"**{t:.0f} ({s:.1%})**" for t, s in zip(total, share))])
    return table(["Classified as \"none\", mean of three seeds", "Test wafers", *NAMES.values()], rows)


def confusions_table(data: dict, count: int = 6) -> str:
    """The most frequent confusions between two defect classes, both directions together, mean of the seeds."""
    found = {n: np.mean([m["confusion"] for m in tested(data, n)], axis=0) for n in NAMES}
    pairs = {(a, b): [found[n][a, b] + found[n][b, a] for n in NAMES] for a in range(NONE) for b in range(a + 1, NONE)}
    top = sorted(pairs, key=lambda p: -sum(pairs[p]))[:count]
    return table(["Confused with each other, wafers, mean of three seeds", *NAMES.values()], [[f"{CLASSES[a]} and {CLASSES[b]}", *(f"{x:.0f}" for x in pairs[a, b])] for a, b in top])


def patch_table(data: dict) -> str:
    cells, rows = stats.cells(data["latency"]), {}
    for name in ("vit-8", "vit-4"):
        model = models.build(name)
        cost, m = stats.multiplications(model), tested(data, name)
        rows[name] = [
            str(model.config.num_patches), f"{sum(cost.values()) / 1e6:.0f} million", f"{cost['attention between tokens'] / sum(cost.values()):.0%}", f"{models.count_parameters(model):,}",
            f"{cells[name, 1]['median_ms']:.1f} ms", f"{cells[name, 32]['median_ms']:.0f} ms", spread([x["macro_f1"] for x in m]), *(f"{mean(x['per_class'][c]['recall'] for x in m):.3f}" for c in LOCAL),
        ]
    names = ["Patches", "Multiplications per wafer (calculated)", "Share of attention between tokens (calculated)", "Parameters", "CPU time, 1 wafer (measured)",
             "CPU time, 32 wafers (measured)", "Test macro F1, mean of three seeds (lowest to highest)", *(f"Recall {c}, mean of three seeds" for c in LOCAL)]
    return table(["", "Patch size 8", "Patch size 4"], [[n, a, b] for n, a, b in zip(names, rows["vit-8"], rows["vit-4"])])


def latency_table(data: dict) -> str:
    cells, size = stats.cells(data["latency"]), data["latency_environment"]["files"]
    rows = [[label, f"{size[n] / 1e6:.2f} MB", f"{sum(stats.multiplications(models.build(n)).values()) / 1e6:.0f} million",
             *(f"{cells[n, b]['median_ms']:.2f} ({cells[n, b]['p25_ms']:.2f} to {cells[n, b]['p75_ms']:.2f}), {cells[n, b]['p95_ms']:.2f}" for b in (1, 32))] for n, label in NAMES.items()]
    return table(["Model", "Weights file", "Multiplications per wafer (calculated)", "1 wafer, ms: median (middle half), 95th percentile", "32 wafers, ms"], rows)


def ratios_table(data: dict) -> str:
    rows = []
    for slow, fast in (("vit-8", "cnn"), ("vit-4", "vit-8"), ("vit-4", "cnn")):
        found = stats.compare(data["latency"], slow, fast, data["latency_environment"]["rounds"]).values()
        words = {"no clear difference": "no clear difference", **{v: f"{NAMES[fast]} is {v}" for v in ("faster", "slower")}}
        rows.append([f"{NAMES[slow]} / {NAMES[fast]}", *(f"{r['ratio']:.2f} ({r['lowest']:.2f} to {r['highest']:.2f}), {words[r['verdict']]}" for r in found)])
    return table([f"Time ratio, median of {data['latency_environment']['rounds']} rounds (lowest to highest)", "1 wafer", "32 wafers"], rows)


def rejected_table(data: dict) -> str:
    rows = []
    for n, label in NAMES.items():
        mine = [r for r in data["latency"] if r["model"] == n]
        rows.append([label, str(sum(r["accepted"] for r in mine)), str(sum(not r["accepted"] for r in mine)), "; ".join(sorted({p for r in mine for p in r["problems"]})) or "none"])
    return table(["Model", "Measurements used", "Rejected and repeated", "Reasons"], rows)


def parity_table(data: dict) -> str:
    p = data["parity"]["largest_absolute_difference"]
    kinds = ("patch size 8, float64", "patch size 4, float64", "patch size 8, float32", "patch size 4, float32")
    rows = []
    for label, stages in (("Embedding", ["embedding"]), ("Any encoder block", [f"block {i}" for i in range(4)]), ("[CLS] after the last LayerNorm", ["norm"]), ("Logits", ["logits"]), ("Gradients", ["gradients"])):
        rows.append([label, *(f"{max(p[k][s] for s in stages):.1e}" for k in kinds)])
    return table(["Largest difference from torchvision", *kinds], rows)


TABLES = {
    "overview": overview_table, "metrics": metrics_table, "near_copies": near_copies_table, "groups": groups_table, "local": local_table, "classes": classes_table, "precision_recall": precision_recall_table, "dataset": dataset_table,
    "resizing": resizing_table, "search": search_table, "runs": runs_table, "comparisons": comparisons_table, "recall": recall_table, "missed": missed_table,
    "confusions": confusions_table, "patch": patch_table, "latency": latency_table, "ratios": ratios_table, "rejected": rejected_table, "parity": parity_table,
}


def fill_tables(text: str, data: dict) -> str:
    """Replace what stands between ``<!-- name -->`` and ``<!-- end -->``."""
    def replace(match):
        if match[1] not in TABLES:
            raise ValueError(f"unknown table {match[1]!r}")
        return f"<!-- {match[1]} -->\n{TABLES[match[1]](data)}\n<!-- end -->"

    return re.sub(r"<!-- (?!end -->)(\w+) -->\n.*?<!-- end -->", replace, text, flags=re.S)


# --- Figures --------------------------------------------------------------------------------


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _style(ax, *, grid="y"):
    ax.grid(True, axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)


def _save(fig, title, note, path):
    fig.suptitle(title, fontsize=11.5, color=INK, x=0.01, ha="left")
    fig.supxlabel(note, fontsize=7.5, color=MUTED, x=0.01, ha="left")
    fig.savefig(path, dpi=160)


def draw(data: dict, out: Path) -> list[str]:
    plt = _pyplot()

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.4), layout="constrained", facecolor="white", sharey=True)
    for ax, (name, label) in zip(axes, NAMES.items()):
        _style(ax)
        for seed, r, line in zip(SEEDS, final_runs(data, name), ("-", "--", ":")):
            y = [e["validation"]["macro_f1"] for e in r["epochs"]]
            ax.plot(range(1, len(y) + 1), y, line, color=COLOURS[name], linewidth=1.8, label=f"Seed {seed}")
            ax.plot(r["best_epoch"], r["best_macro_f1"], MARKERS[name], color=COLOURS[name], markersize=6, markeredgecolor="white")
        ax.set_title(label, fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("Epoch", fontsize=8.5, color=MUTED)
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    axes[0].set_ylabel("Validation macro F1", fontsize=8.5, color=MUTED)
    _save(fig, "Learning curves", "Markers: the epoch that is kept. Validation wafers come from lots that are not in training.", out / "curves.png")

    fig, ax = plt.subplots(figsize=(8.8, 4.6), layout="constrained", facecolor="white")
    _style(ax, grid="x")
    for i, (name, label) in enumerate(NAMES.items()):
        for row, c in enumerate(CLASSES):
            f1, at = [m["per_class"][c]["f1"] for m in tested(data, name)], row + (i - 1) * 0.24
            ax.plot([min(f1), max(f1)], [at, at], color=COLOURS[name], linewidth=1.6, solid_capstyle="round")
            ax.plot(mean(f1), at, MARKERS[name], color=COLOURS[name], markersize=6.5, markeredgecolor="white", label=label if row == 0 else None)
    wafers = tested(data, "cnn")[0]["per_class"]
    ax.set_yticks(range(len(CLASSES)), [f"{c}  ({wafers[c]['wafers']:,})" for c in CLASSES])
    ax.set_ylim(len(CLASSES) - 0.5, -0.5)
    ax.set_xlabel("F1 on the test part", fontsize=8.5, color=MUTED)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper right", ncols=3, frameon=False, fontsize=9, labelcolor=INK)
    _save(fig, "F1 by class", "Marker: mean of three seeds; line: lowest to highest. In brackets: number of test wafers.", out / "classes.png")

    for name, label in NAMES.items():
        seed = published_seed(data, name)
        m = np.array(tested(data, name)[seed]["confusion"])
        share = m / m.sum(1, keepdims=True)
        fig, ax = plt.subplots(figsize=(6.2, 5.6), layout="constrained", facecolor="white")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                shade = (plt.cm.Blues if i == j else plt.cm.Oranges)(0.04 + 0.6 * share[i, j] ** 0.5) if m[i, j] else "#fafafa"
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, color=shade))
                if m[i, j]:
                    ax.text(j, i, f"{m[i, j]:,}", ha="center", va="center", fontsize=8, color=INK, fontweight="bold" if i == j else None)
        ax.set_xlim(-0.5, len(CLASSES) - 0.5)
        ax.set_ylim(len(CLASSES) - 0.5, -0.5)
        ax.set_aspect("equal")
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=40, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Predicted", fontsize=8.5, color=MUTED)
        ax.set_ylabel("True class", fontsize=8.5, color=MUTED)
        _save(fig, f"{label}: test wafers by true and predicted class", f"Seed {seed}, chosen by validation; macro F1 {tested(data, name)[seed]['macro_f1']:.3f}. Blue: right, orange: wrong.\nThe darker, the larger the share of the true class, on the same scale for both colours.", out / f"confusion-{name}.png")
    plt.close("all")
    return ["curves.png", "classes.png", *(f"confusion-{name}.png" for name in NAMES)]


def draw_examples(folder: Path, out: Path) -> None:
    """One training wafer of each class. Needs the dataset."""
    from matplotlib.colors import ListedColormap

    from wafer_vit.prepare import load_part

    plt, part = _pyplot(), load_part(folder, "train")
    with np.load(folder / "wafers.npz", allow_pickle=False) as f:
        share = f["defective"] / np.maximum(f["dies"], 1)
    fig, axes = plt.subplots(1, 9, figsize=(11.6, 1.95), layout="constrained", facecolor="white")
    for i, (ax, name) in enumerate(zip(axes, CLASSES)):
        mine = np.flatnonzero(part.labels == i)
        order = mine[np.argsort(share[part.rows[mine]], kind="stable")]
        ax.imshow(part.maps[order[len(order) // 2]], cmap=ListedColormap(["#ffffff", "#cfdcec", "#c2410c"]), vmin=0, vmax=2, interpolation="nearest")
        ax.set_title(name, fontsize=9, color=INK)
        ax.set_axis_off()
    _save(fig, "The nine classes", "WM-811K training wafers as the models see them: for each class the one with the median share of defective dies (orange). Data: MIR-WM811K, Copyright 2015 Jyh-Shing Roger Jang.", out / "examples.png")
    plt.close("all")


def source_hashes(results: Path = RESULTS) -> dict[str, str]:
    files = ["test.json", *sorted(f"runs/{p.name}" for p in (results / "runs").glob("*.json"))]
    return {f: hashlib.sha256((results / f).read_bytes()).hexdigest() for f in files}


def figure_hashes(folder: Path, names) -> dict[str, str]:
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names}


def write_latency_csv(data: dict, path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "batch", "p25_ms", "median_ms", "p75_ms", "p95_ms", "n"])
        writer.writerows([m, b, *(round(v, 4) for v in c.values())] for (m, b), c in sorted(stats.cells(data["latency"]).items()))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    own = args.results.resolve() != RESULTS
    if args.collect:
        from wafer_vit.wm811k import data_folder

        collect(data_folder(), args.results, args.results / "weights" if own else WEIGHTS)
        draw_examples(data_folder(), args.results)
        return
    data = load(args.results)
    if own:
        note = f"Not measured here, but taken from the published results: {', '.join(data['published'])}.\n\n" if data["published"] else ""
        (args.results / "tables.md").write_text(note + "\n".join(f"## {n}\n\n{make(data)}\n" for n, make in TABLES.items()), encoding="utf-8")
    else:
        for name in PAGES:
            page = ROOT / name
            text = page.read_text(encoding="utf-8")
            expected = fill_tables(text, data)
            if args.check and text != expected:
                raise SystemExit(f"{name} does not match the raw results; run: python -m benchmarks.report")
            page.write_text(expected, encoding="utf-8")
    if args.check:
        return
    if "latency.jsonl" not in data["published"]:
        write_latency_csv(data, args.results / "latency.csv")
    if not {"test.json", "runs"} & set(data["published"]):
        names = draw(data, args.results) + ["examples.png"] * (args.results / "examples.png").exists()
        record = {"figures": figure_hashes(args.results, names), "drawn_from": source_hashes(args.results)}
        (args.results / "figures.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
