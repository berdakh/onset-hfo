"""The findings of a case: drafted from the results, the reader's once edited.

Asked for: a report paragraph the reader does not have to copy off the screen,
with every line traceable. What has to hold:

* every drafted line is the analysis's own sentence, a count read off the
  case, or a caveat the analysis attached, each with the file it came from;
  the same results give the same draft;
* a line left as drafted keeps its source, a line the reader changes or adds
  is recorded and printed as theirs, with no source claimed;
* the findings are in the report, line by line with whose each is, and in
  the fingerprint, so a sign-off covers them and a change supersedes it;
* a case with no findings has the report and the fingerprint it had before;
* a quoted line the results no longer give is listed as stale and marked in
  the report;
* the reader's own lines are searched by the de-identification check, and
  redacted with the rest;
* saving is logged under a name, and the draft holds no directive language.
"""

from __future__ import annotations

import json
import os

import mne
import numpy as np
import pandas as pd
import pytest

from onset_hfo.case import annotations as marks
from onset_hfo.case import bridges, deid
from onset_hfo.case.model import Case
from onset_review import casedraft, casereport

SF = 512.0
NAMES = [f"LA{i}" for i in range(1, 5)] + [f"LB{i}" for i in range(1, 5)]
ONSETS = (50.0, 130.0)


@pytest.fixture(scope="module")
def seizures_edf(tmp_path_factory):
    rng = np.random.default_rng(4)
    t = np.arange(int(200 * SF)) / SF
    data = rng.normal(0, 1.0, (len(NAMES), len(t)))
    data += 4.0 * np.sin(2 * np.pi * 6.0 * t + rng.uniform(0, 6, (len(NAMES), 1)))
    for onset in ONSETS:
        early = (t >= onset + 1.0) & (t < onset + 31.0)
        data[1, early] += 6.0 * np.sin(2 * np.pi * 40.0 * t[early])
    raw = mne.io.RawArray(data * 1e-5, mne.create_info(NAMES, SF, "seeg"), verbose="ERROR")
    path = tmp_path_factory.mktemp("edf") / "stay.edf"
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose="ERROR")
    return path


@pytest.fixture
def case(seizures_edf, tmp_path, monkeypatch):
    """Two seizures marked, the ictal analysis run, ready for a report."""
    from onset_review.caseictal import run_ictal

    monkeypatch.setenv("ONSET_REVIEW_READS", str(tmp_path / "reads"))
    monkeypatch.setenv("ONSET_ATLAS_DIR", str(tmp_path / "no-atlas"))
    case = Case.create(tmp_path / "case", "P61")
    bridges.convert(seizures_edf, case, channel_types={n: "seeg" for n in NAMES})
    case.save_marks("01", pd.DataFrame([
        marks.new_mark(ONSETS[0], "seizure-onset"), marks.new_mark(ONSETS[1], "seizure-onset")]))
    case.mark_step("channels", True, by="dr test")
    run_ictal(case)
    case.record("checked de-identification", "0 finding(s); 0 name(s) looked for")
    return case


def _text(lines):
    return "\n".join(entry["text"] for entry in lines)


def test_every_drafted_line_is_quoted_and_has_its_source(case):
    from onset_review.caseictal import latest_ictal

    lines = casedraft.draft(case)
    texts = [entry["text"] for entry in lines]
    ictal = latest_ictal(case)

    assert texts[0] == "1 recording(s), 3 minutes in all, were analysed."
    assert "No interictal analysis has been run." in texts
    quoted = next(entry for entry in lines if entry["text"].startswith("Ictal onset: "))
    assert quoted["text"] == "Ictal onset: " + " ".join(ictal.statement().split())
    assert quoted["source"] == f"derivatives/onset/ictal/{ictal.folder.name}/combined.tsv"
    assert (case.root / quoted["source"]).exists(), "the source is a file that is there"
    assert (case.root / quoted["source"]).parent == ictal.folder
    checked = next(entry for entry in lines if entry["text"].startswith("Ictal onset, checked: "))
    assert "With each of the 2 seizures left out in turn" in checked["text"]
    assert (case.root / checked["source"]).name == "per_seizure.tsv"
    assert (case.root / checked["source"]).exists()
    assert all(entry["source"] for entry in lines), "no drafted line is without a source"
    assert casedraft.draft(case) == lines, "the same results give the same draft"

    # A marked zone and a review tick are read off the case, and change the draft.
    assert "The detections behind these figures have not been reviewed by a reader." in texts
    case.set_zone(["LA1", "LA2"], by="dr test")
    case.mark_step("review", True, by="dr test")
    after = [entry["text"] for entry in casedraft.draft(case)]
    assert "Onset zone as marked by dr test: LA1, LA2." in after
    assert not any("have not been reviewed" in text for text in after)


def test_a_line_left_alone_keeps_its_source_and_a_changed_one_is_the_readers(case):
    drafted = casedraft.draft(case)
    with pytest.raises(ValueError, match="name"):
        casedraft.save(case, _text(drafted), "  ")

    edited = [entry["text"] for entry in drafted]
    edited[0] = "One three-minute recording from the second night was analysed."
    edited.append("The fast activity on LA2 began before the clinical onset in both seizures.")
    record = casedraft.save(case, "\n".join(edited) + "\n\n   \n", "dr reader")

    by_text = {entry["text"]: entry for entry in record["lines"]}
    assert len(record["lines"]) == len(drafted) + 1, "blank lines are not lines"
    assert by_text[edited[0]]["source"] == "" and by_text[edited[0]]["by"] == "dr reader"
    assert by_text[edited[-1]]["source"] == "" and by_text[edited[-1]]["by"] == "dr reader"
    for entry in drafted[1:]:
        assert by_text[entry["text"]]["source"] == entry["source"]
        assert by_text[entry["text"]]["by"] == casedraft.DRAFTED
    assert casedraft.load(case) == record
    last = case.log[-1]
    assert last["action"] == "saved the findings" and last["by"] == "dr reader"
    assert f"{len(drafted) - 1} quoted from the results, 2 in the reader's own words" \
        in last["detail"]

    # A second reader saving keeps the first reader's lines as the first reader's.
    again = casedraft.save(case, "\n".join(edited + ["Agreed."]), "dr second")
    whose = {entry["text"]: entry["by"] for entry in again["lines"]}
    assert whose[edited[0]] == "dr reader" and whose["Agreed."] == "dr second"

    casedraft.save(case, "", "dr reader")
    assert casedraft.load(case)["lines"] == [] and not casedraft.findings_path(case).exists()
    assert case.log[-1]["action"] == "removed the findings"


def test_the_findings_are_in_the_report_and_in_what_is_signed(case):
    bare = casereport.fingerprint(case)
    first = casereport.produce(case, "dr test")
    assert "<h2>Findings</h2>" not in first.html.read_text(), "none saved, none printed"

    drafted = casedraft.draft(case)
    own = "Both seizures began on the same contact pair."
    casedraft.save(case, _text(drafted) + "\n" + own, "dr reader")
    assert casereport.fingerprint(case) != bare, "the findings are content"
    casereport.sign_off(case, "dr reader", "neurophysiologist")
    report = casereport.produce(case, "dr reader")
    text = report.html.read_text()

    assert report.signed
    assert text.index("<h2>Summary</h2>") < text.index("<h2>Findings</h2>") \
        < text.index("<h2>Recordings</h2>")
    assert text.index(casereport.EVIDENCE_HEADING) < text.index("<h2>Findings</h2>")
    ictal_line = next(e for e in drafted if e["text"].startswith("Ictal onset: "))
    assert f"[quoted from {ictal_line['source']}]" in text
    assert f"{own} <span class='small'>[written by dr reader]</span>" in text
    assert casereport._esc(casedraft.FINDINGS_NOTE) in text and "superseded" not in text

    # Changing the findings supersedes the sign-off, like any other content.
    casedraft.save(case, _text(drafted), "dr reader")
    assert not casereport.signoff_status(case)[0]["current"]
    assert not casereport.produce(case, "dr reader").signed


def test_a_quoted_line_the_results_no_longer_give_is_marked(case):
    drafted = casedraft.draft(case)
    casedraft.save(case, _text(drafted), "dr reader")
    assert casedraft.stale(case) == []

    case.mark_step("review", True, by="dr reader")      # the draft would differ now
    old = casedraft.stale(case)
    assert old == ["The detections behind these figures have not been reviewed by a reader."]
    text = casereport.produce(case, "dr reader").html.read_text()
    assert "1 quoted line(s) below are from results that have since changed" in text
    assert text.count("<b>superseded</b>") == 1

    # Saving the text as it stands keeps the old line's source, so it stays marked;
    # drafting again clears it.
    casedraft.save(case, _text(drafted), "dr reader")
    assert casedraft.stale(case) == old
    casedraft.save(case, _text(casedraft.draft(case)), "dr reader")
    assert casedraft.stale(case) == []


def test_the_readers_lines_are_searched_and_redacted(case):
    drafted = casedraft.draft(case)
    casedraft.save(case, _text(drafted) + "\nJohn Smith, MRN 12345678, seen 2024-03-02.",
                   "dr reader")
    found = [f for f in deid.check_case(case, names=["Smith", "John"])
             if "findings line" in f.where]
    assert found and found[0].file == "derivatives/onset/findings.json"
    ready = dict((what, met) for what, met, _why in casereport.readiness(case))
    assert not ready["De-identification checked"], "a report is not produced over it"

    deid.redact(case, deid.check_case(case, names=["Smith", "John"]), names=["Smith", "John"])
    saved = json.loads(casedraft.findings_path(case).read_text())
    last = saved["lines"][-1]["text"].lower()
    assert "smith" not in last and "12345678" not in last and "2024" not in last
    assert [e["text"] for e in saved["lines"][:-1]] == [e["text"] for e in drafted], \
        "quoted lines are not touched"
    assert not [f for f in deid.check_case(case, names=["Smith", "John"])
                if "findings line" in f.where]


def test_the_draft_has_no_directive_language(case):
    case.set_zone(["LA1", "LA2"], by="dr test")
    text = _text(casedraft.draft(case)).lower()
    for banned in ("recommend", "should be resected", "should be removed", "resect",
                   "treatment", "ablate", "suggest", "diagnos"):
        assert banned not in text, banned


# -- the window --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qapp():
    widgets = pytest.importorskip("qtpy.QtWidgets", reason="the review extra is not installed")
    pytest.importorskip("mne_qt_browser", reason="the review extra is not installed")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    yield widgets.QApplication.instance() or widgets.QApplication([])


def test_the_report_step_drafts_edits_and_saves_the_findings(qapp, case):
    from onset_review.casewindow import CaseWindow

    window = CaseWindow(case, reader="dr test")
    try:
        assert window.show_step("report")
        page = window.report_page
        assert "No findings saved" in page.findings_status.text()
        lines = page.draft_findings()
        assert page.findings_text.toPlainText() == _text(lines)
        assert "not saved yet" in page.findings_status.text()
        page.refresh()
        assert page.findings_text.toPlainText() == _text(lines), "a refresh keeps unsaved text"
        assert casedraft.load(case)["lines"] == [], "drafting saves nothing"

        page.findings_text.setPlainText(_text(lines) + "\nSeen with the video.")
        record = page.save_findings()
        assert record["lines"][-1] == {**record["lines"][-1], "text": "Seen with the video.",
                                       "source": "", "by": "dr test"}
        assert f"Saved: {len(lines)} line(s) quoted from the results, 1 in your own words." \
            in page.findings_status.text()
        result = page.produce()
        assert "[written by dr test]" in result.html.read_text()
    finally:
        window.close()


def test_the_terminal_prints_the_draft_and_saves_it_when_asked(case, capsys):
    from onset_hfo.case.__main__ import main

    assert main(["draft", str(case.root)]) == 0
    out = capsys.readouterr().out
    lines = casedraft.draft(case)
    for entry in lines:
        assert f"{entry['text']}\n    [{entry['source']}]" in out
    assert casedraft.load(case)["lines"] == [], "printing saves nothing"
    assert main(["draft", str(case.root), "--save-as", "dr reader"]) == 0
    assert [e["text"] for e in casedraft.load(case)["lines"]] == [e["text"] for e in lines]


def test_the_checks_are_in_the_report_and_the_terminal_and_write_nothing(case, capsys):
    from onset_hfo.case.__main__ import main
    from onset_review import caseskeptic

    before = casereport.fingerprint(case)
    files = sorted(str(p) for p in case.root.rglob("*") if p.is_file())
    found = caseskeptic.checks(case)
    assert [(c.what, c.key) for c in found] == [("Ictal onset", "seizures")]
    assert (case.root / found[0].source).exists()
    assert casereport.fingerprint(case) == before
    assert sorted(str(p) for p in case.root.rglob("*") if p.is_file()) == files, \
        "a check writes nothing"

    text = casereport.produce(case, "dr test").html.read_text()
    assert text.index("<h2>Summary</h2>") < text.index("<h2>How the findings hold up</h2>") \
        < text.index("<h2>Recordings</h2>")
    assert casereport._esc(found[0].sentence) in text
    assert casereport._esc(caseskeptic.NOTE) in text

    assert main(["check", str(case.root)]) == 0
    out = capsys.readouterr().out
    assert f"Ictal onset, {found[0].outcome}: {found[0].sentence}" in out
    assert caseskeptic.NOTE in out
