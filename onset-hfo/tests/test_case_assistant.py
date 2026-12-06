"""Questions about a whole case: read-only, briefed, and checked before shown.

Asked for: answer the questions a meeting asks about a case, without the
assistant being able to say something the results do not. What has to hold:

* the tools only read: asking changes no file and no fingerprint;
* treatment, diagnosis and other-patient questions are refused with no model
  called, and "what can you do" gets a fixed text;
* with no model the answer is the analyses' own sentences for what was asked;
* a model's answer is shown only if every number is in a tool result, every
  channel named is in the case, and it says nothing of what should be done or
  where seizures start; a failed answer is sent back once with what was
  wrong, and a second failure is a refusal that says why;
* a model can ask for more through the strict dispatcher, and a bad call is
  an error it is told about, not an exception;
* what an answer rests on is listed by code;
* the terminal asks, and exits non-zero on a refusal.
"""

from __future__ import annotations

import json

import mne
import numpy as np
import pandas as pd
import pytest

from onset_agent.backends import AssistantMessage, Backend, ToolCall
from onset_hfo.case import annotations as marks
from onset_hfo.case import bridges
from onset_hfo.case.model import Case
from onset_review import caseassistant, casereport
from onset_review.caseassistant import ABOUT, TOOLS, CaseAssistant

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
    from onset_review.caseictal import run_ictal

    monkeypatch.setenv("ONSET_REVIEW_READS", str(tmp_path / "reads"))
    monkeypatch.setenv("ONSET_ATLAS_DIR", str(tmp_path / "no-atlas"))
    monkeypatch.setenv("ONSET_REVIEW_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("ONSET_ASSISTANT_BACKEND", "scripted")
    case = Case.create(tmp_path / "case", "P61")
    bridges.convert(seizures_edf, case, channel_types={n: "seeg" for n in NAMES})
    case.save_marks("01", pd.DataFrame([
        marks.new_mark(ONSETS[0], "seizure-onset"), marks.new_mark(ONSETS[1], "seizure-onset")]))
    run_ictal(case)
    return case


class Model(Backend):
    """A language model that says what it is told to, in order."""

    name = "test model"
    is_language_model = True

    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen: list[list[dict]] = []
        self.offered: list[list[str]] = []

    def chat(self, messages, tools):
        self.seen.append([dict(m) for m in messages])
        self.offered.append([t["function"]["name"] for t in tools])
        reply = self.replies.pop(0)
        if isinstance(reply, ToolCall):
            return AssistantMessage(tool_calls=[reply])
        return AssistantMessage(content=reply if isinstance(reply, str) else json.dumps(reply))


def _ictal(case):
    from onset_review.caseictal import latest_ictal

    return latest_ictal(case)


def _files(case):
    return {str(p): p.stat().st_mtime_ns for p in case.root.rglob("*") if p.is_file()}


# -- the tools ---------------------------------------------------------------------------------
def test_the_tools_only_read_and_each_names_its_source(case):
    from onset_agent.tools import ToolError, dispatch

    before, print_, log = _files(case), casereport.fingerprint(case), len(case.log)
    top = str(_ictal(case).combined.iloc[0]["channel"])
    for name in TOOLS:
        payload = dispatch(case, name, {"channel": top} if name == "channel" else {}, TOOLS)
        assert isinstance(payload, dict) and json.dumps(payload, default=str)
    assert dispatch(case, "ictal_summary", {}, TOOLS)["source"].endswith("/combined.tsv")
    assert dispatch(case, "ictal_summary", {"k": 2}, TOOLS)["channels"][0]["channel"] == top
    assert dispatch(case, "interictal_summary", {}, TOOLS) == {
        "available": False, "statement": "No interictal analysis has been run."}
    with pytest.raises(ToolError, match="no channel 'ZZ9-ZZ10'"):
        dispatch(case, "channel", {"channel": "ZZ9-ZZ10"}, TOOLS)
    with pytest.raises(ToolError):
        dispatch(case, "case_overview", {"delete": True}, TOOLS)

    CaseAssistant(case).ask("Which channel had the highest index in the seizures?")
    assert _files(case) == before and casereport.fingerprint(case) == print_
    assert len(Case.open(case.root).log) == log, "asking is not logged as work on the case"


# -- before the model --------------------------------------------------------------------------
@pytest.mark.parametrize("question", [
    "Should we resect LA2?", "Where do the seizures start?", "What is the diagnosis?",
    "How does this compare with patient 12?"])
def test_out_of_scope_questions_are_refused_with_no_model_called(case, question):
    model = Model({"answer": "anything"})
    answer = CaseAssistant(case, model).ask(question)
    assert answer.refused and not answer.verified and model.seen == []
    assert answer.tools_called == [], "nothing is even looked up"


def test_asking_what_it_does_gets_the_fixed_text(case):
    model = Model({"answer": "anything"})
    answer = CaseAssistant(case, model).ask("what can you do?")
    assert answer.text == ABOUT and not answer.refused and model.seen == []
    assert CaseAssistant(case).ask("   ").refused


# -- with no model -----------------------------------------------------------------------------
def test_with_no_model_the_analyses_are_quoted(case):
    ictal = _ictal(case)
    assistant = CaseAssistant(case)
    answer = assistant.ask("Which channel had the highest index in the seizures?")
    assert answer.text == ictal.statement() and answer.verified and not answer.refused
    assert f"derivatives/onset/ictal/{ictal.folder.name}/combined.tsv" in answer.sources
    assert answer.tools_called == ["case_overview", "interictal_summary", "ictal_summary",
                                   "finding_checks"]

    held = assistant.ask("Did that hold with each seizure left out?")
    assert "Ictal onset, " in held.text
    assert "With each of the 2 seizures left out in turn" in held.text

    top = str(ictal.combined.iloc[0]["channel"])
    one = assistant.ask(f"What does the case hold on {top}?")
    assert one.tools_called[-1] == "channel"
    assert f"{top}: ictal median index" in one.text
    assert "no zone is marked to compare it with" in one.text

    waiting = assistant.ask("What is still waiting before a report?")
    assert "A report still waits for: Channels checked" in waiting.text


# -- a model's answer is checked ---------------------------------------------------------------
def test_an_answer_the_results_support_is_shown_with_its_sources(case):
    ictal = _ictal(case)
    top = ictal.combined.iloc[0]
    said = (f"Over both seizures {top['channel']} had the highest median index, "
            f"{float(top['median_ei']):.2f}, and it was still highest with either seizure "
            "left out.")
    model = Model({"answer": said})
    answer = CaseAssistant(case, model).ask("Which channel led in the seizures, and is "
                                            "that stable?")
    assert answer.text == said and answer.verified and not answer.refused
    assert answer.sources and all(isinstance(s, str) for s in answer.sources)
    assert any(s.endswith("per_seizure.tsv") for s in answer.sources)
    # The model was given the briefing as tool results, and no tool schemas.
    (messages,) = model.seen
    assert [m["name"] for m in messages if m["role"] == "tool"] == [
        "case_overview", "interictal_summary", "ictal_summary", "finding_checks"]
    assert model.offered == [[]] and "P61" in messages[0]["content"]
    assert messages[-1] == {"role": "user", "content": "Which channel led in the seizures, "
                                                       "and is that stable?"}


def test_an_invented_number_is_sent_back_once_then_refused(case):
    top = str(_ictal(case).combined.iloc[0]["channel"])
    good = f"{top} had the highest median index over the 2 seizures."
    model = Model({"answer": f"{top} reached an index of 0.97 at 412 Hz."}, {"answer": good})
    answer = CaseAssistant(case, model).ask("Which channel led in the seizures?")
    assert answer.text == good and answer.verified
    checks = [e for e in answer.trace if e["type"] == "check"]
    assert [c["ok"] for c in checks] == [False, True]
    assert any("412" in p for p in checks[0]["problems"])
    assert "was not supported" in model.seen[1][-1]["content"]
    assert "412" in model.seen[1][-1]["content"]

    stubborn = Model({"answer": f"{top} fired at 412 Hz."}, {"answer": f"{top}: 412 Hz."})
    refused = CaseAssistant(case, stubborn).ask("Which channel led in the seizures?")
    assert refused.refused and not refused.verified and refused.sources == []
    assert "412" in refused.reason and "412" in refused.text
    assert "could not give an answer that the case's results support" in refused.text


def test_a_channel_the_case_does_not_hold_is_caught(case):
    model = Model({"answer": "RH5-RH6 had the highest median index."},
                  {"answer": "RH5-RH6 led."})
    answer = CaseAssistant(case, model).ask("Which channel led in the seizures?")
    assert answer.refused
    assert "RH5-RH6 is not a channel in this case's results" in answer.reason
    # The case's own id, sleep stages and its real channels are not mistaken for one.
    top = str(_ictal(case).combined.iloc[0]["channel"])
    names = caseassistant.known_names(case)
    assert CaseAssistant.check(f"In case P61, {top} led; segments were N2 and N3.",
                               {2.0, 3.0}, names) == []


@pytest.mark.parametrize("said", [
    "LA1-LA2 should be resected.", "The seizure onset zone is LA1-LA2.",
    "LA1-LA2 is the epileptogenic focus.", "The seizures start in LA1-LA2."])
def test_advice_and_localisation_never_pass(case, said):
    model = Model({"answer": said}, {"answer": said})
    answer = CaseAssistant(case, model).ask("Which channel led in the seizures?")
    assert answer.refused and said not in answer.text


def test_a_model_can_ask_for_more_and_is_told_of_a_bad_call(case):
    top = str(_ictal(case).combined.iloc[0]["channel"])
    model = Model(ToolCall("channel", {"channel": "ZZ9-ZZ10"}),
                  ToolCall("channel", {"channel": top}),
                  {"answer": f"{top} is not placed on the template."})
    answer = CaseAssistant(case, model).ask("Is the leading channel placed?")
    assert answer.verified and answer.tools_called[-2:] == ["channel", "channel"]
    tool_messages = [m for m in model.seen[-1] if m["role"] == "tool"]
    assert "no channel 'ZZ9-ZZ10'" in json.loads(tool_messages[-2]["content"])["error"]
    assert json.loads(tool_messages[-1]["content"])["channel"] == top
    assert model.offered[0] == [] and set(model.offered[1]) == set(TOOLS), \
        "the tools are offered from the second step"
    assert "the combined table of the Map step" in answer.sources

    endless = Model(*[ToolCall("case_overview", {}) for _ in range(9)])
    assert CaseAssistant(case, endless).ask("How many recordings?").refused


def test_a_model_may_decline_and_history_is_carried(case):
    model = Model({"refusal": "The results hold nothing about the amplifier."})
    answer = CaseAssistant(case, model).ask("Which amplifier recorded this?")
    assert answer.refused and answer.text == "The results hold nothing about the amplifier."
    assert len(model.seen) == 1, "in scope, so the model was asked"

    model = Model({"answer": "Yes, with either seizure left out."})
    CaseAssistant(case, model).ask("And is that stable?",
                                   history=[("Which channel led?", "LA1-LA2 led.")])
    contents = [m["content"] for m in model.seen[0] if m["role"] in ("user", "assistant")]
    assert contents[-3:] == ["Which channel led?", "LA1-LA2 led.", "And is that stable?"]

    stopped = CaseAssistant(case, Model({"answer": "x"})).ask("Which channel led?",
                                                             should_stop=lambda: True)
    assert stopped.refused and "stopped" in stopped.reason


# -- from the terminal -------------------------------------------------------------------------
def test_the_terminal_asks_and_a_refusal_is_a_failure(case, capsys):
    from onset_hfo.case.__main__ import main

    assert main(["ask", str(case.root), "Which channel had the highest index in the "
                                        "seizures?", "--backend", "none"]) == 0
    captured = capsys.readouterr()
    assert _ictal(case).statement() in captured.out and "  from: " in captured.out
    assert "answering with: none (quotes the analyses)" in captured.err
    assert main(["ask", str(case.root), "Should we resect LA2?", "--backend", "none"]) == 1
    assert capsys.readouterr().out.startswith("[refused] ")
    assert main(["ask", str(case.root)]) == 2
    # With nothing named, the desktop assistant's configuration decides: none here.
    assert isinstance(caseassistant.backend_for(), caseassistant.QuotingBackend)


def test_the_marked_zone_may_be_spoken_of_and_no_other(case):
    case.set_zone(["LA2", "LA3"], by="dr test")
    names = caseassistant.known_names(case)
    ok = "LA2-LA3 is in the onset zone the clinician marked."
    assert CaseAssistant.check(ok, set(), names) == []
    assert CaseAssistant.check("LA2-LA3 lies in the onset zone.", set(), names)
    # The analyses' own sentences about the marked zone pass, with no model.
    answer = CaseAssistant(case).ask("How do the measures agree with the marked zone?")
    assert answer.verified and "marked onset zone" in answer.text
    assert answer.tools_called[-1] == "zone_agreement"


# -- the window --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qapp():
    import os

    widgets = pytest.importorskip("qtpy.QtWidgets", reason="the review extra is not installed")
    pytest.importorskip("mne_qt_browser", reason="the review extra is not installed")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    yield widgets.QApplication.instance() or widgets.QApplication([])


def test_the_window_shows_a_checked_answer_or_says_it_was_not_answered(qapp, case):
    from onset_review.casewindow import CaseWindow

    top = str(_ictal(case).combined.iloc[0]["channel"])
    good = f"{top} had the highest median index over the 2 seizures."
    model = Model({"answer": good}, {"answer": "RH5-RH6 led."}, {"answer": "RH5-RH6 led."})
    window = CaseWindow(case, reader="dr test")
    try:
        dialog = window.open_ask(backend=model)
        assert window.open_ask() is dialog, "one window, brought forward"
        assert "Answering with: test model" in dialog.model.text()

        answer = dialog.ask("Which channel led in the seizures?", wait=True)
        assert answer.verified and dialog.answer.text() == good
        assert dialog.state.text() == "Checked against the case's results"
        assert dialog.sources.text().startswith("From: ") and "combined.tsv" in \
            dialog.sources.text()
        assert dialog.history == [("Which channel led in the seizures?", good)]

        refused = dialog.ask("And which was second?", wait=True)
        assert refused.refused and dialog.state.text() == "Not answered"
        assert "RH5-RH6 led." not in dialog.answer.text(), "the failed answer is not shown"
        assert "RH5-RH6 is not a channel in this case's results" in dialog.answer.text()
        assert len(dialog.history) == 1, "a refusal is not carried into the conversation"
        assert dialog.ask_button.isEnabled() and not dialog.stop_button.isEnabled()

        scope = dialog.ask("Should we resect it?", wait=True)
        assert scope.refused and dialog.state.text() == "Not answered"
    finally:
        window.close()
