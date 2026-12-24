"""The latency tool and its statistics. Speed itself is never tested."""
import json

import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from benchmarks import conditions, latency, stats
from wafer_vit import models


def row(model, number, batch, value, accepted=True):
    return {"model": model, "round": number, "batch": batch, "accepted": accepted, "samples_ms": [value, value + 1, value + 2]}


def test_every_order_occurs_once_and_neighbouring_rounds_start_differently():
    assert len({tuple(o) for o in latency.ORDERS}) == 6 and all(set(o) == set(models.NAMES) for o in latency.ORDERS)
    assert all(a[0] != b[0] for a, b in zip(latency.ORDERS, latency.ORDERS[1:]))


def test_rejected_measurements_are_never_used():
    rows = [row("cnn", 0, 1, 10), row("cnn", 1, 1, 20), row("cnn", 1, 1, 900, accepted=False)]
    assert stats.cells(rows)["cnn", 1] == {"p25_ms": 11.25, "median_ms": 16.0, "p75_ms": 20.75, "p95_ms": 21.75, "n": 6}


def test_faster_needs_every_round():
    rows = [row("cnn", r, 1, v) for r, v in enumerate((9, 9, 9))] + [row("vit-8", r, 1, v) for r, v in enumerate((19, 19, 19))]
    assert stats.compare(rows, "vit-8", "cnn", 3)[1]["verdict"] == "faster" and stats.compare(rows, "cnn", "vit-8", 3)[1]["verdict"] == "slower"
    rows[1] = row("cnn", 1, 1, 30)
    assert stats.compare(rows, "vit-8", "cnn", 3)[1]["verdict"] == "no clear difference"
    for incomplete, rounds in ((rows[1:], 3), (rows, 6)):
        with pytest.raises(ValueError, match="rounds"):
            stats.compare(incomplete, "cnn", "vit-8", rounds)


@pytest.mark.parametrize("name", models.NAMES)
def test_the_calculated_cost_agrees_with_pytorchs_counter(name):
    model = models.build(name).eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(torch.zeros(1, 3, 64, 64))
    assert 2 * sum(stats.multiplications(model).values()) == counter.get_total_flops()  # it counts additions as well


def test_a_measurement_returns_the_asked_number_of_times():
    times, spent = latency.measure(models.build("cnn").eval(), latency.inputs(2), warmup=1, samples=3)
    assert len(times) == 3 and all(t > 0 for t in times) and len(spent) == 2
    assert torch.equal(latency.inputs(4), latency.inputs(4)) and latency.classify(models.build("cnn").eval(), latency.inputs(4)).shape == (4,)


def test_only_the_timed_part_counts_for_the_performance_cores(monkeypatch):
    """Reading the conditions takes CPU time as well. It must not enter the share."""
    clock = iter([(100, 50), (300, 250)])
    monkeypatch.setattr(latency, "cpu_times", lambda: next(clock))  # a third call would fail
    _, spent = latency.measure(models.build("cnn").eval(), latency.inputs(1), warmup=1, samples=1)
    assert spent == (200, 200) and conditions.share(spent) == 1 and conditions.share((0, 0)) is None


@pytest.fixture
def weights(tmp_path):
    for name in models.NAMES:
        models.save(models.build(name), name, tmp_path / f"{name}.safetensors")
    return tmp_path


def rows_of(out):
    return [json.loads(line) for line in (out / "latency.jsonl").read_text().splitlines()]


def test_the_whole_benchmark_runs_and_never_overwrites(weights, monkeypatch):
    monkeypatch.setattr(latency, "ORDERS", [("cnn", "vit-8")])
    out = weights / "out"
    latency.run(out, weights, check=False, rest=0)
    rows = rows_of(out)
    assert [(r["model"], r["batch"]) for r in rows] == [("cnn", 1), ("cnn", 32), ("vit-8", 1), ("vit-8", 32)] and all(len(r["samples_ms"]) == 20 for r in rows)
    facts = json.loads((out / "latency_environment.json").read_text())
    assert len(facts["starts"]) == 1 and facts["rounds"] == 1 and set(facts["files"]) == set(models.NAMES)
    with pytest.raises(FileExistsError, match="complete"):
        latency.run(out, weights, check=False, rest=0)


def test_a_stopped_benchmark_keeps_everything_and_continues(weights, monkeypatch):
    """The child of the second block writes one accepted and one rejected measurement, and dies."""
    started, out = [], weights / "out"

    def child(name, number, position, batches, *_):
        started.append((name, number, tuple(batches)))
        rows = [{**row(name, number, b, 5), "position": position} for b in batches]
        if len(started) == 2:
            return 1, [rows[0], {**rows[1], "accepted": False}], ""
        return 0, rows, ""

    monkeypatch.setattr(latency, "ORDERS", [("cnn", "vit-8"), ("vit-8", "cnn")])
    monkeypatch.setattr(latency, "start_block", child)
    with pytest.raises(SystemExit, match="vit-8 stopped without a message"):
        latency.run(out, weights, check=False, rest=0)
    assert [r["accepted"] for r in rows_of(out)] == [True, True, True, False]
    latency.run(out, weights, check=False, rest=0)
    assert started == [("cnn", 0, (1, 32)), ("vit-8", 0, (1, 32)), ("vit-8", 0, (32,)), ("vit-8", 1, (32, 1)), ("cnn", 1, (32, 1))]
    rows = rows_of(out)
    assert sum(r["accepted"] for r in rows) == 8 and sum(not r["accepted"] for r in rows) == 1
    assert len(json.loads((out / "latency_environment.json").read_text())["starts"]) == 2


def test_only_the_three_reasons_of_the_protocol_reject_a_measurement():
    good = conditions.Conditions(mains=True, low_power=False, thermal=0, performance_share=0.99)
    assert conditions.problems(good) == [] == conditions.problems(good._replace(thermal=1)) == conditions.problems(good._replace(performance_share=0.9))
    for change in ({"mains": False}, {"thermal": 2}, {"performance_share": 0.8996}):
        assert len(conditions.problems(good._replace(**change))) == 1
    assert "89.96%" in conditions.problems(good._replace(performance_share=0.8996))[0]


def test_anything_else_stops_the_benchmark(weights, monkeypatch, capsys):
    good = conditions.Conditions(mains=True, low_power=False, thermal=0, performance_share=0.99)
    assert conditions.no_rule_for(good) is None
    for change in ({"low_power": True}, {"thermal": None}, {"mains": None}):
        assert conditions.no_rule_for(good._replace(**change)).startswith("stopped")
    states = iter([good, good._replace(low_power=True)])
    monkeypatch.setattr(latency, "read_conditions", lambda _: next(states))
    with pytest.raises(SystemExit, match="low-power"):
        latency.block("cnn", 0, 0, [1], weights, check=True)
    line, = capsys.readouterr().out.splitlines()  # the measurement is written before the benchmark stops
    assert not json.loads(line)["accepted"] and len(json.loads(line)["samples_ms"]) == 20


def test_a_block_waits_until_the_mac_is_cool(monkeypatch):
    states, naps = iter([2, 1, 0]), []
    monkeypatch.setattr(latency, "read_conditions", lambda _: conditions.Conditions(True, False, next(states), 1))
    monkeypatch.setattr(latency.time, "sleep", naps.append)
    latency.wait_until_ready("cnn")
    assert len(naps) == 2
    monkeypatch.setattr(latency, "read_conditions", lambda _: conditions.Conditions(False, False, 0, 1))
    with pytest.raises(SystemExit, match="mains power"):
        latency.wait_until_ready("cnn")
    monkeypatch.setattr(latency, "read_conditions", lambda _: conditions.Conditions(True, False, 1, 1))
    with pytest.raises(SystemExit, match="did not cool down"):
        latency.wait_until_ready("cnn")
