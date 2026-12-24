"""The way from finished runs to tables and figures, on made-up wafers. No number here says anything about real ones."""
import json
import re
import shutil

import numpy as np
import pytest
from safetensors import safe_open

pytest.importorskip("h5py", reason='needs the "data" extra')
pytest.importorskip("matplotlib", reason='needs the "report" extra')

from benchmarks import latency, report  # noqa: E402
from wafer_vit import evaluate, metrics, models, near_copies, prepare, train  # noqa: E402
from wafer_vit.labels import CLASSES  # noqa: E402


@pytest.fixture(scope="module")
def results(project, tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    prepare.publish(project, out)
    shutil.copyfile(report.RESULTS / "parity.json", out / "parity.json")
    near_copies.write(project, out)
    evaluate.evaluate(project, out, train.chosen_learning_rates(project / "runs"), device="cpu", repeats=50)
    report.collect(project, out, out / "weights")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(latency, "ORDERS", latency.ORDERS[:1])
        latency.run(out, out / "weights", check=False, rest=0)
    report.draw_examples(project, out)
    report.main(["--results", str(out)])
    return out


def cells(text, first):
    """The cells of the table row that starts with ``first``."""
    row, = (line for line in text.splitlines() if line.startswith(f"| {first} |"))
    return [c.strip() for c in row.strip("|").split("|")][1:]


def test_every_table_is_written_from_the_raw_results(results):
    data, text = report.load(results), (results / "tables.md").read_text()
    assert [name for name in re.findall(r"^## (\w+)$", text, re.M)] == list(report.TABLES)
    vit = [data["test"]["models"][f"vit-8, seed {s}"]["metrics"] for s in train.SEEDS]
    row = cells(report.TABLES["overview"](data), "ViT-8")
    assert row[0] == "473,289" and row[2].startswith(f"**{np.mean([m['macro_f1'] for m in vit]):.3f}** (")
    assert cells(report.TABLES["classes"](data), "Center")[2] == f"{np.mean([m['per_class']['Center']['f1'] for m in vit]):.3f}"
    assert len(report.TABLES["runs"](data).splitlines()) == 2 + 9 and report.TABLES["runs"](data).count("(published)") == 3


def test_figures_belong_to_the_results_they_were_drawn_from(results):
    record = json.loads((results / "figures.json").read_text())
    assert record["drawn_from"] == report.source_hashes(results)
    assert record["figures"] == report.figure_hashes(results, record["figures"]) and "examples.png" in record["figures"]
    assert all((results / name).stat().st_size > 10_000 for name in record["figures"])


def test_the_two_groups_of_the_authors_are_counted_from_the_published_files(results):
    data, text = report.load(results), report.TABLES["groups"](report.load(results))
    group = {r["lot"]: r["authors_group"] for r in data["lots"]}
    assert set(group.values()) == {"Training", "Test"}
    mine = [r for r in data["answers"] if group[r["lot"]] == "Test"]
    found = [metrics.evaluate(np.array([int(r["label"]) for r in mine]), np.array([int(r[f"cnn, seed {s}"]) for r in mine]))["macro_f1"] for s in train.SEEDS]
    assert cells(text, "CNN")[1] == report.spread(found) and f'Group "Test", {len(mine):,} test wafers' in text


def test_the_published_weights_are_chosen_by_validation(results):
    data = report.load(results)
    for name in models.NAMES:
        runs = report.final_runs(data, name)
        best = max(r["best_macro_f1"] for r in runs)
        assert runs[report.published_seed(data, name)]["best_macro_f1"] == best
        with safe_open(results / "weights" / f"{name}.safetensors", framework="pt") as f:
            assert json.loads(f.metadata()["validation_macro_f1"]) == best and f.metadata()["model"] == name


def test_only_marked_places_of_a_page_are_replaced(results):
    data = report.load(results)
    page = "Before\n<!-- search -->\nold\n<!-- end -->\nAfter <!-- a remark -->"
    filled = report.fill_tables(page, data)
    assert filled.startswith("Before\n<!-- search -->\n| Validation") and filled.endswith("<!-- end -->\nAfter <!-- a remark -->")
    assert report.fill_tables(filled, data) == filled
    with pytest.raises(ValueError, match="unknown table 'serach'"):
        report.fill_tables(page.replace("search", "serach"), data)


def test_every_class_has_an_example_and_a_row(results):
    data = report.load(results)
    assert all(cells(report.TABLES["local"](data), c) for c in report.LOCAL)
    for name in ("classes", "precision_recall", "dataset", "resizing", "recall"):
        text = report.TABLES[name](data)
        assert all(cells(text, c) for c in CLASSES), name


def test_a_learning_rate_at_the_edge_of_the_range_is_named(results):
    """docs/protocol.md promises to say it."""
    data = report.load(results)
    for rates, expected in (({"cnn": 3e-3, "vit-8": 1e-3}, "rate of CNN is at the edge"), ({"cnn": 1e-3, "vit-8": 3e-4}, "rate of ViT-8 is at the edge"), ({"cnn": 1e-3, "vit-8": 1e-3}, None)):
        text = report.TABLES["search"]({**data, "test": {**data["test"], "learning_rates": rates}})
        assert expected in text if expected else "edge" not in text


def test_own_latency_results_need_nothing_else(results, tmp_path, monkeypatch):
    monkeypatch.setattr(report, "RESULTS", results)
    for name in ("latency.jsonl", "latency_environment.json"):
        shutil.copyfile(results / name, tmp_path / name)
    report.main(["--results", str(tmp_path)])
    text = (tmp_path / "tables.md").read_text()
    assert text.startswith("Not measured here, but taken from the published results: dataset.json, lots.csv, parity.json, test.json, test_predictions.csv, runs.") and "## latency" in text
    assert not (tmp_path / "figures.json").exists() and (tmp_path / "latency.csv").exists()
