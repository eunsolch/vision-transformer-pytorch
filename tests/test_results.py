"""The published results are complete, follow the rules, agree with the pages that quote them, and are anonymous."""
import csv
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks import latency, report, stats
from benchmarks.conditions import Conditions, no_rule_for, problems
from wafer_vit import metrics, models, near_copies
from wafer_vit.labels import CLASSES, NONE
from wafer_vit.preprocess import to_channels, to_square_image
from wafer_vit.train import LEARNING_RATES, SEEDS, Settings, choose_learning_rate

ROOT = Path(__file__).resolve().parents[1]
RESULTS, WEIGHTS = ROOT / "docs/results", ROOT / "weights"
PRIVATE = re.compile(r"/Users/|/home/|/private/|[\w.+-]+@[\w-]+\.\w{2,}|\b[\w-]+\.(local|lan)\b")
ALLOWED = {"roger.jang@gmail.com"}  # part of the dataset's copyright notice, which has to be repeated


@pytest.fixture(scope="module")
def data():
    return report.load()


@pytest.fixture(scope="module")
def answers():
    with (RESULTS / "test_predictions.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    numbers = {name: np.array([int(r[name]) for r in rows]) for name in rows[0] if name != "lot"}
    return {**numbers, "lot": np.array([r["lot"] for r in rows])}


# --- The rules ------------------------------------------------------------------------------


def test_the_rules_are_the_ones_from_before_the_training():
    assert hashlib.sha256((ROOT / "docs/protocol.md").read_bytes()).hexdigest() == "c64bc00592dc501e6345f6f01ebda0c734d580092c7627c7b42f35b6ffe81544"


def test_the_learning_rates_were_chosen_by_validation(data):
    chosen = data["test"]["learning_rates"]
    for name in ("cnn", "vit-8"):
        assert chosen[name] == choose_learning_rate([data["runs"][Settings(name, rate, 0).folder] for rate in LEARNING_RATES])
    assert chosen["vit-4"] == chosen["vit-8"]
    expected = {Settings(n, r, 0).folder for n in ("cnn", "vit-8") for r in LEARNING_RATES} | {Settings(n, chosen[n], s).folder for n in models.NAMES for s in SEEDS}
    assert set(data["runs"]) == expected


def test_all_runs_used_the_same_settings_and_wafers(data):
    different = {"model", "learning_rate", "seed"}
    assert len({json.dumps({k: v for k, v in r["settings"].items() if k not in different}) for r in data["runs"].values()}) == 1
    for r in data["runs"].values():
        assert r["training_wafers"] == data["dataset"]["parts"]["train"]["wafers"] and r["validation_wafers"] == data["dataset"]["parts"]["validation"]["wafers"]
        f1 = [e["validation"]["macro_f1"] for e in r["epochs"]]
        assert len(f1) == 20 and r["best_macro_f1"] == max(f1) and r["best_epoch"] == 1 + f1.index(max(f1)) and "local changes" not in r["commit"]


def test_the_test_part_was_opened_once(data):
    assert len(data["test"]["starts"]) == 1 and "local changes" not in data["test"]["commit"]


def test_the_latency_rules_were_followed(data):
    facts, rows = data["latency_environment"], data["latency"]
    assert facts["conditions_checked"] and (facts["threads"], facts["warmup"], facts["samples"], facts["rounds"]) == (4, 10, 20, 6)
    assert not [s for s in facts["starts"] if "local changes" in s["commit"]]
    assert {k: c["n"] for k, c in stats.cells(rows).items()} == {(n, b): 120 for n in models.NAMES for b in (1, 32)}
    for r in rows:
        now = Conditions(**r["conditions"])
        assert r["problems"] == ([no_rule_for(now)] if no_rule_for(now) else problems(now)) and r["accepted"] == (not r["problems"])
        assert r["before"] == {"mains": True, "low_power": False, "thermal": 0}
    for number in range(6):
        order = {r["position"]: r["model"] for r in rows if r["round"] == number}
        assert tuple(order[i] for i in range(3)) == latency.ORDERS[number]
    assert (facts["environment"]["processor"], facts["environment"]["memory_gb"]) == ("Apple M2", 8)
    assert facts["files"] == {name: (WEIGHTS / f"{name}.safetensors").stat().st_size for name in models.NAMES}


# --- The numbers ----------------------------------------------------------------------------


def test_the_predictions_belong_to_the_published_split(data, answers):
    with (RESULTS / "lots.csv").open(encoding="utf-8") as f:
        part = {r["lot"]: r["part"] for r in csv.DictReader(f)}
    assert len(part) == data["dataset"]["lots"]["with_a_labeled_wafer"]
    assert set(answers["lot"]) == {lot for lot, name in part.items() if name == "test"}
    assert dict(zip(CLASSES, np.bincount(answers["label"]).tolist())) == data["dataset"]["parts"]["test"]["classes"]
    with (RESULTS / near_copies.FILE).open(encoding="utf-8") as f:
        copies = list(csv.DictReader(f))
    lot, label = dict(zip(answers["row"].tolist(), answers["lot"])), dict(zip(answers["row"].tolist(), answers["label"]))
    for c in copies:
        assert lot[int(c["row"])] == c["lot"] and CLASSES[label[int(c["row"])]] == c["class"] and part[c["other_lot"]] == c["other_part"] != "test"


def test_every_metric_follows_from_the_predictions(data, answers):
    distinct = ~np.isin(answers["row"], near_copies.rows(RESULTS))
    assert data["test"]["wafers"] == len(distinct) and data["test"]["near_copies"] == (~distinct).sum() == len(near_copies.rows(RESULTS))
    for name, m in data["test"]["models"].items():
        found = np.full(len(distinct), NONE) if name == "majority" else answers[name]
        assert m["metrics"] == metrics.evaluate(answers["label"], found)
        assert m["without_near_copies"] == metrics.evaluate(answers["label"][distinct], found[distinct])


@pytest.mark.parametrize("key, everything", [("comparisons", True), ("comparisons_without_near_copies", False)])
def test_every_interval_follows_from_the_predictions(data, answers, key, everything):
    chosen = np.ones(len(answers["row"]), bool) if everything else ~np.isin(answers["row"], near_copies.rows(RESULTS))
    for name, published in data["test"][key].items():
        groups = ([answers[f"{model}, seed {s}"][chosen] for s in SEEDS] for model in name.split(" against "))
        found = metrics.compare(answers["label"][chosen], *groups, answers["lot"][chosen])
        assert found["verdict"] == published["verdict"] and found["difference"] == pytest.approx(published["difference"])
        assert found["interval_95"] == pytest.approx(published["interval_95"], abs=2e-6)
        assert (found["first"], found["second"]) == pytest.approx((published["first"], published["second"]))
        assert set(found["recall"]) == set(published["recall"]) == set(CLASSES)
        for label, values in published["recall"].items():
            assert set(found["recall"][label]) == set(values)
            for key, value in values.items():
                assert found["recall"][label][key] == pytest.approx(value, abs=2e-6), f"{name}, {label}, {key}"


def test_the_published_weights_were_chosen_by_validation(data):
    for name in models.NAMES:
        run = report.final_runs(data, name)[report.published_seed(data, name)]
        facts = models.facts(WEIGHTS / f"{name}.safetensors")
        assert facts == {"settings": run["settings"], "epoch": run["best_epoch"], "validation_macro_f1": run["best_macro_f1"]}
        assert run["best_macro_f1"] == max(r["best_macro_f1"] for r in report.final_runs(data, name))
        for seed, r in zip(SEEDS, report.final_runs(data, name)):
            tested = data["test"]["models"][f"{name}, seed {seed}"]
            assert (tested["epoch"], tested["validation_macro_f1"]) == (r["best_epoch"], r["best_macro_f1"])


def test_the_figures_were_drawn_from_these_results():
    record = json.loads((RESULTS / "figures.json").read_text(encoding="utf-8"))
    assert record["drawn_from"] == report.source_hashes() and record["figures"] == report.figure_hashes(RESULTS, record["figures"])
    assert set(record["figures"]) == {p.name for p in RESULTS.glob("*.png")} and len(record["figures"]) == 6


def test_the_table_of_latencies_follows_from_the_samples(data, tmp_path):
    report.write_latency_csv(data, tmp_path / "latency.csv")
    assert (tmp_path / "latency.csv").read_bytes() == (RESULTS / "latency.csv").read_bytes()


def test_the_list_of_lots_agrees_with_the_counts(data):
    lots, parts = data["lots"], data["dataset"]["parts"]
    count = {name: sum(r["part"] == name for r in lots) for name in ("train", "validation", "test", "removed")}
    assert (count["validation"], count["test"], count["removed"], count["train"] - parts["train"]["lots"]) == (parts["validation"]["lots"], parts["test"]["lots"], 6, 9)
    assert {r["authors_group"] for r in lots} == {"Training", "Test"}


# --- The pages ------------------------------------------------------------------------------

PAGES = {
    "README.md": {"overview", "dataset", "parity", "patch", "latency", "ratios"},
    "docs/results/README.md": set(report.TABLES) - {"overview", "dataset", "parity", "patch", "latency", "ratios"},
}


@pytest.mark.parametrize("page", PAGES)
def test_tables_in_the_documentation_match_the_raw_results(data, page):
    text = (ROOT / page).read_text(encoding="utf-8")
    blocks = re.findall(r"<!-- (\w+) -->\n(.*?)<!-- end -->", text, flags=re.S)
    assert {name for name, _ in blocks} == PAGES[page] and all(body.startswith("| ") for _, body in blocks)
    assert report.fill_tables(text, data) == text


# --- The numbers in the text ----------------------------------------------------------------


def numbers_in_the_text(data) -> dict[str, list[str]]:
    """Sentences of the pages, written with the numbers that follow from the raw results."""
    models_, comparisons = {n: report.tested(data, n) for n in models.NAMES}, data["test"]["comparisons"]
    without = {n: report.tested(data, n, "without_near_copies") for n in models.NAMES}

    def average(name, *path, of=models_):
        values = []
        for m in of[name]:
            for key in path:
                m = m[key]
            values.append(m)
        return report.mean(values)

    def f1(name, label):
        return average(name, "per_class", label, "f1")

    def recall(name, label):
        return average(name, "per_class", label, "recall")

    macro, clean = {n: average(n, "macro_f1") for n in models_}, {n: average(n, "macro_f1", of=without) for n in models_}
    rest = {n: report.mean(f1(n, c) for c in CLASSES if c != "Scratch") for n in models_}
    gap, small = comparisons["cnn against vit-8"], comparisons["vit-8 against vit-4"]
    share = (f1("cnn", "Scratch") - f1("vit-8", "Scratch")) / len(CLASSES) / (macro["cnn"] - macro["vit-8"])
    to_none = {n: report.mean(m["confusion"][CLASSES.index("Scratch")][NONE] / sum(m["confusion"][CLASSES.index("Scratch")]) for m in models_[n]) for n in models_}
    binary = {n: {k: average(n, "normal_or_defective", k) for k in ("missed", "false_alarms")} for n in models_}
    one = data["test"]["models"]["cnn, seed 0"]["metrics"]["normal_or_defective"]
    lost = [macro[n] - clean[n] for n in models_]
    parity = data["parity"]["largest_absolute_difference"]
    blocks = [v for k, p in parity.items() if "float32" in k for name, v in p.items() if name.startswith("block")]
    start, facts = data["test"]["starts"][0]["time"], data["dataset"]
    lost_dies = {c: v["defective_dies_lost"] for c, v in facts["lost_by_resizing"].items()}
    others = sorted(v for c, v in lost_dies.items() if c not in ("Scratch", "Edge-Ring"))

    failing, larger = facts["median_share_of_defective_dies"], {c: v["defective_dies_lost_by_larger_wafers"] for c, v in facts["lost_by_resizing"].items()}
    losses = {n: [[r["epochs"][-1][k] for r in report.final_runs(data, n)] for k in ("train_loss", "validation_loss")] for n in models.NAMES}
    group = {r["lot"]: r["authors_group"] for r in data["lots"]}
    level = {(n, g): in_group(data, group, n, g) for n in models.NAMES for g in ("Training", "Test")}
    ratio = {(a, b): stats.compare(data["latency"], a, b, 6) for a, b in (("vit-8", "cnn"), ("vit-4", "vit-8"), ("vit-4", "cnn"))}
    cost = {n: sum(stats.multiplications(models.build(n)).values()) for n in models.NAMES}
    scratch, center = small["recall"]["Scratch"], small["recall"]["Center"]
    seeds = {n: [m["per_class"]["Scratch"]["recall"] for m in models_[n]] for n in models_}
    clean_unlabeled = (facts["wafers_without_a_defective_die"]["all"] - facts["wafers_without_a_defective_die"]["labeled"]) / facts["unlabeled"]

    published = np.array(models_["vit-8"][report.published_seed(data, "vit-8")]["confusion"])
    mistakes = np.array(models_["cnn"][report.published_seed(data, "cnn")]["confusion"])

    # What the sentences say without a number
    np.fill_diagonal(mistakes, 0)
    three = [CLASSES.index(c) for c in ("Edge-Loc", "Loc", "none")]
    assert mistakes[np.ix_(three, three)].sum() > 0.5 * mistakes.sum()
    assert [c for c in CLASSES if f1("cnn", c) < f1("vit-8", c)] == ["Random"]
    f1_range = {c: max(f1(n, c) for n in models_) - min(f1(n, c) for n in models_) for c in CLASSES}
    assert {c for c in CLASSES if f1_range[c] < 0.04} == {"Center", "Edge-Ring", "Near-full", "Random", "none"}
    assert gap["verdict"] == small["verdict"] == "second is worse"
    assert [c["verdict"] for c in data["test"]["comparisons_without_near_copies"].values()] == ["second is worse", "no clear difference"]
    for wafers in (models_, without):
        above = [s for s, m in zip(SEEDS, wafers["vit-4"]) if m["macro_f1"] > max(x["macro_f1"] for x in wafers["vit-8"])]
        assert above == [report.published_seed(data, "vit-4")]
    assert max(seeds["vit-4"]) > min(seeds["vit-8"])  # the seeds overlap
    for c in ("Edge-Loc", "Loc"):
        assert abs(recall("vit-8", c) - recall("vit-4", c)) < 0.001 and average("vit-4", "per_class", c, "precision") < average("vit-8", "per_class", c, "precision")
    for k, p in parity.items():
        if "float32" in k:
            assert max(p[s] for s in ("embedding", "norm", "logits", "gradients")) < data["parity"]["limits"]["float32"] < max(blocks)
    assert round(lost_dies["Scratch"], 2) == round(lost_dies["Edge-Ring"], 2) and 0.75 < facts["unlabeled"] / facts["wafers"] < 0.8
    assert all(0.5 < larger[c] < 0.6 for c in ("Scratch", "Edge-Ring")) and facts["lots"]["largest"] == 25  # "about half", "up to 25 wafers"
    assert facts["wafers_without_a_defective_die"]["labeled"] == 1 and facts["parts"]["test"]["wafers"] == data["test"]["wafers"]
    assert facts["test_wafers_with_a_map_size_from_training"] > 0.99  # "almost all"
    numbers = {part: [int(r["lot"].removeprefix("lot")) for r in data["lots"] if r["part"] == part] for part in ("train", "validation", "test")}
    assert max(min(v) for v in numbers.values()) < 10 and min(max(v) for v in numbers.values()) > max(max(v) for v in numbers.values()) - 10  # mixed over the whole range
    assert max(models.count_parameters(models.build(n)) for n in ("vit-8", "vit-4")) < 500_000
    assert all(min(level[a, g]) > max(level["vit-8", g]) for a in ("cnn",) for g in ("Training", "Test"))  # the CNN leads in both groups
    assert level["cnn", "Test"][0] < in_group(data, group, "cnn", "Test", like="Training")[0] < 0.85 < min(level["cnn", "Training"])  # the share of "none" explains only a part
    verdicts = {k: [v[b]["verdict"] for b in (1, 32)] for k, v in ratio.items()}
    assert verdicts == {("vit-8", "cnn"): ["faster", "slower"], ("vit-4", "vit-8"): ["faster", "faster"], ("vit-4", "cnn"): ["faster", "faster"]}
    assert all(r["accepted"] and r["conditions"]["mains"] and r["conditions"]["thermal"] == 0 for r in data["latency"])
    assert len(data["test"]["starts"]) == 1 and start.startswith("2026-12-24T05:32")

    def times(slow, fast, batch):
        return f"{ratio[slow, fast][batch]['ratio']:.2f}"

    def between(values):
        return f"({min(values):.2f} to {max(values):.2f})"

    return {
        "README.md": [
            f"The numbers come from {data['test']['wafers']:,} test wafers in {data['test']['lots']:,} production lots",
            f"is right for {data['test']['models']['majority']['metrics']['accuracy']:.0%} of the wafers",
            f"the CNN's macro F1 is {-gap['difference']:.3f} higher (95% interval {-gap['interval_95'][1]:.3f} to {-gap['interval_95'][0]:.3f})",
            f"The CNN finds {recall('cnn', 'Scratch'):.0%} of them, ViT-8 only {recall('vit-8', 'Scratch'):.0%}.",
            f"causes {share:.0%} of the gap, but the CNN also leads without it, with {rest['cnn']:.3f} against {rest['vit-8']:.3f}",
            f"smaller patches cost {-small['difference']:.3f} ({-small['interval_95'][1]:.3f} to {-small['interval_95'][0]:.3f})",
            f"ViT-4 also needs {times('vit-4', 'vit-8', 1)} times as long for one wafer.",
            f"For 32 wafers at once, ViT-8 is {1 / ratio['vit-8', 'cnn'][32]['ratio']:.1f} times as fast as the CNN.",
            f"**{macro['cnn']:.3f} is not a promise for any new lot.** In one of the two groups of lots in this dataset the CNN reaches {report.mean(level['cnn', 'Training']):.2f}, "
            f"in the other {report.mean(level['cnn', 'Test']):.2f}",
            f"WM-811K has {facts['wafers']:,} wafers, and almost four out of five were never labeled.",
            f"{facts['labeled']:,} labeled<br/>wafer maps", f"The other {facts['unlabeled']:,} are not treated as normal ones.",
            *(f"{part}<br/>{facts['parts'][part.lower()]['wafers']:,} wafers" for part in ("Validation", "Test")), f"Training<br/>{facts['parts']['train']['wafers']:,} wafers",
            f"{facts['repeated_maps']['labeled, rotated or mirrored']['wafers_with_a_twin']:,} labeled wafers have an identical twin, counting rotated and mirrored maps",
            f"{data['test']['near_copies']} of the {one['defective']:,} test wafers with a pattern have such a near-copy",
            f"among them {copies_of_center(data):.0%} of the class Center",
            f"On a typical wafer of this class, about {failing['none']:.0%} of the dies fail",
            f"{data['dataset']['parts']['test']['classes']['none'] / data['test']['wafers']:.0%} of the test wafers are \"none\"",
            f"\"none\" is limited to {facts['parts']['train']['classes']['none']:,} wafers",
            f"This limit leaves out {facts['removed']['normal_wafers_above_the_limit']:,} labeled wafers, and identical maps another {sum(facts['removed']['same_map_in_another_part'].values()):,}.",
            f"Of {published[7].sum()} scratches, {published[7, 7]} are recognized and {published[7, NONE]} are called none.",
            f"with PyTorch {data['latency_environment']['environment']['packages']['torch']} on the CPU and {data['latency_environment']['threads']} threads",
            f"Maps have {facts['map_sizes']['different']} different sizes.",
            f"{facts['map_sizes']['labeled_wafers_larger_than_the_image']:,} labeled wafers have more than 64 dies on one side and lose some of them.",
            f"that is {lost_dies['Scratch']:.0%} of the defective dies of these two classes, and {100 * others[0]:.0f} to {others[-1]:.0%} in the others.",
            f"the limit was set to {data['parity']['limits']['float32']:.0e}.".replace("e-0", "e-"),
            f"they differ by up to {max(blocks):.1e}.".replace("e-0", "e-"),
            f"These values are as large as {max(p['largest value in any block'] for k, p in parity.items() if 'float32' in k):.0f},",
            f"within {max(p['logits'] for k, p in parity.items() if 'GPU' in k):.1e} for the logits".replace("e-0", "e-"),
            f"by far for Scratch, with {f1('cnn', 'Scratch'):.2f} against about {(f1('vit-8', 'Scratch') + f1('vit-4', 'Scratch')) / 2:.1f}.",
            *(f"The exception is Random, with {f1('cnn', 'Random'):.3f} against {f1(n, 'Random'):.3f} for both Vision Transformers." for n in ("vit-8", "vit-4")),
            f"ViT-8 calls {to_none['vit-8']:.0%} of the scratches \"none\", and only {average('vit-8', 'per_class', 'Scratch', 'precision'):.0%} of its Scratch answers are right. "
            f"For the CNN it is {average('cnn', 'per_class', 'Scratch', 'precision'):.0%}.",
            f"Even the CNN reaches only {f1('cnn', 'Loc'):.3f} and {f1('cnn', 'Edge-Loc'):.3f}.",
            f"of the {one['defective']:,} test wafers with a pattern, the CNN calls {binary['cnn']['missed']:.0f} \"none\", and ViT-8 {binary['vit-8']['missed']:.0f}.",
            f"Of the {one['normal']:,} others, the CNN reports a pattern for {binary['cnn']['false_alarms']:.0f}, and ViT-8 for {binary['vit-8']['false_alarms']:,.0f}.",
            f"all scores are {min(lost):.3f} to {max(lost):.3f} lower",
            f"its loss is about as high on the training wafers {between(losses['vit-8'][0])} as in validation {between(losses['vit-8'][1])}.",
            f"The CNN reaches {between(losses['cnn'][0] + losses['cnn'][1])[1:-1]} on both.",
            f"ViT-4 finds {recall('vit-4', 'Scratch'):.0%} of the scratches and ViT-8 {recall('vit-8', 'Scratch'):.0%}, a difference of {-100 * scratch['difference']:.0f} points "
            f"({-100 * scratch['interval_95'][1]:.0f} to {-100 * scratch['interval_95'][0]:.0f})",
            f"For Center it is {100 * center['difference']:.1f} points higher ({100 * center['interval_95'][0]:.1f} to {100 * center['interval_95'][1]:.1f}).",
            f"ViT-8 needs {times('vit-8', 'cnn', 1)} times and ViT-4 {times('vit-4', 'cnn', 1)} times as long.",
            f"ViT-8 needs only {times('vit-8', 'cnn', 32)} times as long as the CNN, and ViT-4 {times('vit-4', 'cnn', 32)} times.",
            f"ViT-4 needs {cost['vit-4'] / cost['vit-8']:.1f} times as many as ViT-8, but {times('vit-4', 'vit-8', 1)} times as long for one wafer and {times('vit-4', 'vit-8', 32)} times for 32.",
            f"The CNN reaches {report.mean(level['cnn', 'Training']):.2f} on test wafers from the first and {report.mean(level['cnn', 'Test']):.2f} on those from the second, "
            f"ViT-8 {report.mean(level['vit-8', 'Training']):.2f} and {report.mean(level['vit-8', 'Test']):.2f}.",
            f"Only one of them has no defective die, against {clean_unlabeled:.0%} of the unlabeled ones.",
            f"although {facts['identical_labeled_maps_with_different_labels']} maps occur more than once with different labels.",
        ],
        "docs/results/README.md": [
            f"{data['test']['wafers']:,} wafers from {data['test']['lots']:,} lots.", f"{data['test']['near_copies']} test wafers have a nearly identical map",
            "the classes are " + ", ".join(f"{i} {c}" for i, c in enumerate(CLASSES)),
        ],
    }


def in_group(data, group, name, wanted, like=None) -> list[float]:
    """Macro F1 of the three seeds on test wafers of one group. With ``like``, the classes are weighted as in that other group."""
    label, where = np.array([int(r["label"]) for r in data["answers"]]), np.array([group[r["lot"]] for r in data["answers"]])
    found = []
    for seed in SEEDS:
        m = np.zeros((len(CLASSES), len(CLASSES)))
        np.add.at(m, (label[where == wanted], np.array([int(r[f"{name}, seed {seed}"]) for r in data["answers"]])[where == wanted]), 1)
        if like:
            m *= (np.bincount(label[where == like]) / m.sum(1))[:, None]
        found.append(float(np.mean(2 * np.diag(m) / (m.sum(0) + m.sum(1)))))
    return found


def copies_of_center(data) -> float:
    with (RESULTS / near_copies.FILE).open(encoding="utf-8") as f:
        return sum(r["class"] == "Center" for r in csv.DictReader(f)) / data["dataset"]["parts"]["test"]["classes"]["Center"]


@pytest.mark.parametrize("page", PAGES)
def test_numbers_in_the_text_follow_from_the_raw_results(data, page):
    text = (ROOT / page).read_text(encoding="utf-8")
    missing = [s for s in numbers_in_the_text(data)[page] if s not in text]
    assert not missing


def test_every_model_can_be_wrong_about_a_perfectly_clean_wafer():
    """A limit named in the README. These maps are made up."""
    wrong = {name: 0 for name in models.NAMES}
    for size in (25, 39, 52, 64):
        y, x = np.mgrid[-1 : 1 : size * 1j, -1 : 1 : size * 1j]
        image = torch.from_numpy(to_square_image(np.where(np.hypot(x, y) > 1, 0, 1).astype(np.uint8), 64))[None]
        for name in models.NAMES:
            with torch.inference_mode():
                wrong[name] += int(models.load(WEIGHTS / f"{name}.safetensors")(to_channels(image)).argmax()) != NONE
    assert all(wrong.values())


def test_the_table_of_near_copies_agrees_with_the_list(data):
    with (RESULTS / near_copies.FILE).open(encoding="utf-8") as f:
        found = [r["class"] for r in csv.DictReader(f)]
    text = (ROOT / "docs/protocol_addition.md").read_text(encoding="utf-8")
    wafers = data["dataset"]["parts"]["test"]["classes"]
    for name in CLASSES[:NONE]:
        assert f"| {name} | {wafers[name]:,} | {found.count(name)} ({found.count(name) / wafers[name]:.0%}) |" in text
    assert "none" not in found and f"**{len(found)} of the {sum(wafers.values()) - wafers['none']:,} test wafers with a defect**" in text


def tracked():
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True)
    if listed.returncode or not listed.stdout:
        pytest.skip("not a Git repository")
    return [ROOT / name for name in listed.stdout.splitlines() if (ROOT / name).exists()]


def test_no_page_has_a_broken_link():
    for page in (p for p in tracked() if p.suffix == ".md"):
        text = page.read_text(encoding="utf-8")
        for link in re.findall(r"\]\((?!https?://|mailto:)([^)\s]+)\)", text):
            path, _, anchor = link.partition("#")
            target = (page.parent / path).resolve() if path else page
            assert target.exists(), f"{page.name}: {link}"
            if anchor:
                titles = [re.sub(r"[^\w\- ]", "", t.lower()).strip().replace(" ", "-") for t in re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)]
                assert anchor in titles, f"{page.name}: {link}"


def test_nothing_private_is_published():
    for path in tracked():
        if path.suffix in {".png", ".safetensors"} or path == Path(__file__):
            continue
        found = {m[0] for m in PRIVATE.finditer(path.read_text(encoding="utf-8"))} - ALLOWED
        assert not found, f"{path.name}: {found}"


def test_no_page_is_unfinished():
    for path in tracked():
        if path.suffix == ".md":
            assert "@@" not in path.read_text(encoding="utf-8"), path.name
