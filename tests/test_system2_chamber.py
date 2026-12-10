"""A refused act leaves the other System 2 comparisons readable."""

import json
from importlib import import_module
from pathlib import Path

import pytest


@pytest.fixture
def chamber(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks/system2"))
    return import_module("confidence")


@pytest.mark.parametrize("final", [0, 4])
def test_incomplete_end_keeps_completed_lives(chamber, monkeypatch, final):
    cut = chamber.cut

    def refuse_return_cut(brain, which):
        twin = cut(brain, which)
        if which == "return":
            twin.retune(learning_free_steps=0)
        return twin

    monkeypatch.setattr(chamber, "cut", refuse_return_cut)
    arms = [chamber.OBSERVED, chamber.AREA, chamber.ALONE]
    runs = chamber.lives(100, arms, lessons=0, count=12, final=final, capacity=8)
    observed, area, alone = runs[:3]
    assert [run["arm"] for run in runs[:3]] == arms
    assert all(len(chamber.told(run["rows"])) == 12 for run in (observed, area, alone))
    for run in (observed, area):
        assert "return cut" not in run["ends"]
        if final:
            refusal = run["refusals"]["return cut"]
            assert refusal["operation"] == "act" and not refusal["qualified"]
            assert len(chamber.told(run["ends"]["end"])) == final
        else:
            assert not run["ends"] and not run.get("refusals")
    bars = chamber.gates([runs])
    assert "S2b:" in bars and "S2b: 0 of 1 (1 unavailable)" not in bars
    assert "S3, return cut: 0 of 1 (1 unavailable)" in bars
    assert "the area, one way" in chamber.summary([runs])


def test_merge_rejects_conflicting_evidence(chamber, tmp_path, capsys):
    run = {"founder": 100, "arm": chamber.OBSERVED, "seconds": 2.0, "rows": []}
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    first.write_text(json.dumps([[run]]))
    second.write_text(json.dumps([[{**run, "seconds": 3.0}]]))
    args = ["--results", str(first), str(second)]
    assert chamber.main(args) == 0
    assert "S2b: 0 of 1 (1 unavailable)" in capsys.readouterr().out

    second.write_text(json.dumps([[{**run, "refusals": {"rows": {"qualified": False}}}]]))
    with pytest.raises(SystemExit, match="2"):
        chamber.main(args)
    assert "conflicting runs" in capsys.readouterr().err
