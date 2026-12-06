"""A case prepared unattended: the steps that need no judgement, and a brief.

Asked for: the analyses run overnight, so a reader opens a case that is ready
to read. What has to hold:

* the overview, the segments (by the case's rule), the interictal and the
  ictal analyses are run, and what they measured is quoted from their own
  statements beside the folder the numbers are in;
* no step is ticked, the log says the prep ran unattended, and its chain
  holds;
* the brief names what waits for a reader: unchecked channels, unmarked
  seizures, seizures that could not be analysed, what a report waits for;
* with no sleep scored the interictal analysis waits, unless the caller asked
  for any time, and then the brief says so and the stages are kept;
* a prep with nothing changed does nothing, and a changed mark runs it again;
* one step failing is reported first and does not stop the others;
* the brief contains no directive language.
"""

from __future__ import annotations

import json

import mne
import numpy as np
import pandas as pd
import pytest

from onset_hfo.case import annotations as marks
from onset_hfo.case import bridges, segments
from onset_hfo.case.__main__ import main as case_main
from onset_hfo.case.model import Case
from onset_review import caseprep
from onset_review.caseprep import DONE, FAILED, SKIPPED, prepare_case


def _marks(rows):
    return pd.DataFrame([marks.new_mark(*row) for row in rows])


def _step(result, key):
    return next(step for step in result.steps if step.key == key)


def _runs(case, what):
    folder = case.derivatives / what
    return sorted(folder.glob("run-*")) if folder.exists() else []


@pytest.fixture(scope="module")
def night_edf(tmp_path_factory):
    from onset_hfo.synthetic import make_synthetic_recording

    raw = make_synthetic_recording(duration_s=180, seed=11, verbose=False).raw
    path = tmp_path_factory.mktemp("edf") / "night.edf"
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose="ERROR")
    return path, list(raw.ch_names)


@pytest.fixture
def case(night_edf, tmp_path, monkeypatch):
    """Three minutes, scored as N2 throughout, one contact known bad."""
    monkeypatch.setenv("ONSET_REVIEW_READS", str(tmp_path / "reads"))
    path, names = night_edf
    case = Case.create(tmp_path / "case", "P31")
    bridges.convert(path, case, channel_types={n: "seeg" for n in names}, bad=["SC6"])
    case.save_marks("01", _marks([(0, "sleep-N2", 180)]))
    return case


SF = 512.0
NAMES = [f"LA{i}" for i in range(1, 5)] + [f"LB{i}" for i in range(1, 5)]
ONSET = 50.0


@pytest.fixture(scope="module")
def seizure_edf(tmp_path_factory):
    rng = np.random.default_rng(4)
    t = np.arange(int(120 * SF)) / SF
    data = rng.normal(0, 1.0, (len(NAMES), len(t)))
    data += 4.0 * np.sin(2 * np.pi * 6.0 * t + rng.uniform(0, 6, (len(NAMES), 1)))
    early = (t >= ONSET + 1.0) & (t < ONSET + 31.0)
    data[1, early] += 6.0 * np.sin(2 * np.pi * 40.0 * t[early])
    raw = mne.io.RawArray(data * 1e-5, mne.create_info(NAMES, SF, "seeg"), verbose="ERROR")
    path = tmp_path_factory.mktemp("edf") / "seizure.edf"
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose="ERROR")
    return path


@pytest.fixture
def seizure_case(seizure_edf, tmp_path, monkeypatch):
    """One seizure with its electrographic onset marked, one with only the
    clinical onset; no sleep scored."""
    monkeypatch.setenv("ONSET_REVIEW_READS", str(tmp_path / "reads"))
    case = Case.create(tmp_path / "seizure-case", "P40")
    bridges.convert(seizure_edf, case, channel_types={n: "seeg" for n in NAMES})
    case.save_marks("01", pd.DataFrame([
        marks.new_mark(10.0, "seizure-clinical-onset"),
        marks.new_mark(ONSET, "seizure-onset")]))
    return case


# -- what it runs ---------------------------------------------------------------------------
def test_a_prep_runs_the_steps_and_quotes_the_analyses(case):
    from onset_review.caseinterictal import latest_result

    said = []
    result = prepare_case(case, progress=lambda fraction, message: said.append(fraction))

    assert [(s.key, s.status) for s in result.steps] == [
        ("overview", DONE), ("segments", DONE), ("interictal", DONE), ("ictal", SKIPPED),
        ("readiness", DONE), ("skeptic", DONE)]
    # One segment cannot be checked against itself, and the brief says so.
    assert result.held == [{"what": "Interictal", "outcome": "could not be checked",
                            "sentence": "Only one segment was analysed (3 minutes), so none "
                                        "could be left out: the finding rests on that one "
                                        "stretch."}]
    assert "## How it holds up" in (result.folder / "brief.md").read_text()
    assert "no seizure is marked" in _step(result, "ictal").detail
    assert said == sorted(said) and said[-1] == 1.0, "progress only goes forward"

    # The segments are the rule's own, saved where the Segments step saves them.
    frame, rule, _ = segments.load_segments(case)
    assert list(zip(frame["start"], frame["stop"], strict=True)) == [(0.0, 180.0)]
    assert rule == segments.SegmentRule()

    # What was measured is the analysis's own sentence, beside its folder.
    inter = latest_result(case)
    (item,) = result.measured
    assert item["what"] == "Interictal"
    assert item["statement"].startswith(inter.statement())
    assert (case.root / item["folder"]) == inter.folder
    lead = inter.leader["leader"]
    assert f"{lead} was among the channels tied for busiest in 1 of 1" in item["statement"]

    brief = (result.folder / "brief.md").read_text()
    assert inter.statement() in brief and item["folder"] in brief
    saved = json.loads((result.folder / "prep.json").read_text())
    assert saved["fingerprint"] == result.fingerprint and saved["by"] == caseprep.PREPARED_BY


def test_a_prep_ticks_no_step_and_signs_the_log(case):
    before = {key: case.step_done(key) for key in case.steps}
    result = prepare_case(case)
    reopened = Case.open(case.root)

    assert {key: reopened.step_done(key) for key in reopened.steps} == before
    for step in ("channels", "segments", "interictal", "review", "report"):
        assert not reopened.step_done(step), step
    last = reopened.log[-1]
    assert last["action"] == "prepared the case unattended"
    assert last["by"] == caseprep.PREPARED_BY and result.folder.name in last["detail"]
    assert reopened.verify_log()["ok"]


def test_the_brief_names_what_waits_for_a_reader(case):
    result = prepare_case(case)
    waiting = " ".join(result.for_reader)

    assert segments.NO_SEIZURE_MARKED in result.for_reader
    assert "Channels checked: tick Channels checked" in waiting
    assert "Detections reviewed" in waiting
    assert "De-identification checked" in waiting
    brief = (result.folder / "brief.md").read_text()
    assert brief.index("## What was run") < brief.index("## Waiting for a reader")
    for text in result.for_reader:
        assert text in brief


def test_seizures_are_analysed_and_the_unusable_ones_are_named(seizure_case):
    from onset_review.caseictal import latest_ictal

    result = prepare_case(seizure_case)

    # No sleep is scored: the interictal analysis waits, and says why.
    assert _step(result, "segments").status == SKIPPED
    assert _step(result, "interictal").status == SKIPPED
    assert any("No sleep is scored" in text for text in result.for_reader)
    assert not _runs(seizure_case, "interictal")

    assert _step(result, "ictal").status == DONE
    assert _step(result, "ictal").detail == "1 of 2 marked seizure(s) analysed"
    ictal = latest_ictal(seizure_case)
    (item,) = result.measured
    assert item["what"] == "Ictal onset" and item["statement"] == ictal.statement()
    assert any(text.startswith("Seizure sz-01 (run 01, 10 s) was not analysed")
               and "electrographic onset" in text for text in result.for_reader)


# -- sleep ----------------------------------------------------------------------------------
def test_unscored_sleep_waits_unless_any_time_was_asked_for(case):
    case.save_marks("01", _marks([(170, "artefact", 2)]))

    waiting = prepare_case(case)
    assert _step(waiting, "interictal").status == SKIPPED
    assert not _runs(case, "interictal")

    asked = prepare_case(case, any_stage_if_unscored=True)
    assert _step(asked, "interictal").status == DONE
    assert any("taken from any time" in text and "as this prep was asked to" in text
               for text in asked.for_reader)
    assert asked.rule.startswith("any stage")
    _, rule, info = segments.load_segments(case)
    assert rule.stages == () and info["stages_wanted"] == ["sleep-N2", "sleep-N3"]

    # Sleep is scored: the next prep chooses by stage again, unprompted.
    case.save_marks("01", _marks([(0, "sleep-W", 90), (90, "sleep-N3", 90)]))
    scored = prepare_case(case, any_stage_if_unscored=True)
    frame, rule, info = segments.load_segments(case)
    assert rule.stages == ("sleep-N2", "sleep-N3") and "stages_wanted" not in info
    assert list(zip(frame["start"], frame["stop"], strict=True)) == [(90.0, 180.0)]
    assert not any("taken from any time" in text for text in scored.for_reader)


# -- running it every night -------------------------------------------------------------------
def test_nothing_changed_means_nothing_is_run(case):
    first = prepare_case(case)
    assert not first.unchanged
    log, runs = len(case.log), _runs(case, "interictal")

    again = prepare_case(case)
    assert again.unchanged and again.folder == first.folder
    assert again.for_reader == first.for_reader
    assert len(Case.open(case.root).log) == log, "nothing is logged for nothing done"
    assert _runs(case, "interictal") == runs and len(_runs(case, "prep")) == 1

    # A reader ticking a step is not an input to the analysis.
    case.mark_step("channels", True, by="reader")
    assert prepare_case(case).unchanged

    # A new mark is.
    case.save_marks("01", _marks([(0, "sleep-N2", 180), (100, "artefact", 5)]))
    changed = prepare_case(case)
    assert not changed.unchanged and changed.folder != first.folder
    assert len(_runs(case, "interictal")) == len(runs) + 1

    forced = prepare_case(case, force=True)
    assert not forced.unchanged and forced.folder != changed.folder


# -- when something goes wrong ----------------------------------------------------------------
def test_one_step_failing_is_said_first_and_the_rest_still_run(seizure_case, monkeypatch):
    from onset_review import caseictal

    seizure_case.save_marks("01", pd.DataFrame([
        marks.new_mark(0.0, "sleep-N2", 45.0),
        marks.new_mark(ONSET, "seizure-onset")]))

    def broken(*args, **kwargs):
        raise OSError("the recording's data file is not on this disk")

    monkeypatch.setattr(caseictal, "run_ictal", broken)
    result = prepare_case(seizure_case,
                          rule=segments.SegmentRule(min_from_seizure_s=0.0, min_segment_s=30.0))

    assert _step(result, "ictal").status == FAILED
    assert "not on this disk" in _step(result, "ictal").detail
    assert _step(result, "readiness").status == DONE, "the steps after it still ran"
    assert result.for_reader[0].startswith("Ictal onset analysis could not be run")
    brief = (result.folder / "brief.md").read_text()
    assert brief.index("## Could not be run") < brief.index("## What was run")

    # A prep that failed is not one to return as "nothing changed".
    monkeypatch.undo()
    assert not prepare_case(seizure_case, rule=segments.SegmentRule(
        min_from_seizure_s=0.0, min_segment_s=30.0)).unchanged


def test_an_empty_case_says_so(tmp_path):
    case = Case.create(tmp_path / "case", "P01")
    result = prepare_case(case)
    assert _step(result, "import").status == SKIPPED
    assert result.for_reader[0].startswith("The case holds no recording")
    assert not result.measured


# -- new files --------------------------------------------------------------------------------
def test_new_files_are_converted_once(night_edf, seizure_edf, tmp_path, monkeypatch):
    monkeypatch.setenv("ONSET_REVIEW_READS", str(tmp_path / "reads"))
    case = Case.create(tmp_path / "case", "P50")
    path, _ = night_edf

    refused = prepare_case(case, files=[path])
    assert _step(refused, "import").status == FAILED
    assert "mains" in _step(refused, "import").detail and not case.recordings

    first = prepare_case(case, files=[path], all_as="seeg", mains=50.0)
    assert _step(first, "import").status == DONE
    assert "night.edf as run 01" in _step(first, "import").detail
    assert len(case.recordings) == 1

    # The same file again is held already, and nothing else changed.
    again = prepare_case(case, files=[path], all_as="seeg", mains=50.0)
    assert again.unchanged and len(case.recordings) == 1

    # A second night arrives: converted, and the case is prepared again.
    second = prepare_case(case, files=[path, seizure_edf], all_as="seeg", mains=50.0)
    detail = _step(second, "import").detail
    assert not second.unchanged and len(case.recordings) == 2
    assert "seizure.edf as run 02" in detail and "in the case already: night.edf" in detail


# -- wording ----------------------------------------------------------------------------------
def test_the_brief_has_no_directive_language(case, seizure_case):
    for prepared in (prepare_case(case), prepare_case(seizure_case)):
        text = (prepared.folder / "brief.md").read_text().lower()
        text += json.dumps(prepared.to_json()).lower()
        for banned in ("recommend", "should be resected", "should be removed", "resect",
                       "treatment", "ablate", "suggest", "diagnos"):
            assert banned not in text, f"a brief must never contain {banned!r}"
        assert "nothing here is a clinical judgement" in text


# -- from the terminal ------------------------------------------------------------------------
def test_the_terminal_prepares_a_case(case, capsys):
    assert case_main(["prep", str(case.root)]) == 0
    out = capsys.readouterr().out
    assert "brief written to" in out and "Interictal analysis" in out
    assert "thing(s) waiting for a reader" in out

    assert case_main(["prep", str(case.root)]) == 0
    assert "nothing has changed since the prep of" in capsys.readouterr().out

    assert case_main(["prep", str(case.root), "--files", "x.edf"]) == 2
