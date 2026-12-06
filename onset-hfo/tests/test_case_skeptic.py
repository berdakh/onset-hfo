"""How a case's findings hold up with part of the data left out.

Asked for: before a finding is repeated, say whether it depends on one
segment, one recording or one seizure. What has to hold:

* leaving a segment out is pooling the others with the pooling the analysis
  used, so with nothing left out the check gives the analysis's own leader;
* each segment, each recording and each seizure is left out in turn, the two
  halves in time are compared, and one segment's share of the leader's events
  is counted; every sentence is counts, with what changed named;
* where there is nothing to leave out the check says what the finding rests
  on, and is not reported as having held;
* nothing is written and no result changes;
* the checks appear in the report, the draft and the terminal, each with the
  file they were computed from;
* no check sentence holds directive language.
"""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from onset_hfo.case.pooling import pool
from onset_hfo.ictal import combine
from onset_review import caseskeptic
from onset_review.caseskeptic import FAILED, HELD, NOT_POSSIBLE


def _interictal(segments):
    """[(segment, run, {channel: events})] at 300 s a segment -> a result."""
    rows = []
    for index, (segment, run, counts) in enumerate(segments):
        tied = max(counts, key=counts.get)
        for channel, n in counts.items():
            rows.append({"segment": segment, "run": run, "start": 300.0 * index,
                         "stop": 300.0 * (index + 1), "channel": channel, "n_events": n,
                         "seconds": 300.0, "tied": channel == tied})
    per_segment = pd.DataFrame(rows)
    table, leader = pool(caseskeptic._measured(per_segment))
    return SimpleNamespace(table=table, leader=leader, per_segment=per_segment,
                           minutes=5.0 * len(segments), n_segments=len(segments))


def _ictal(seizures):
    """{seizure: {channel: index}} -> a result."""
    frames = {name: pd.DataFrame([{"channel": c, "ei": v, "detected": v > 0, "change_s": 1.0}
                                  for c, v in values.items()])
              for name, values in seizures.items()}
    per = pd.concat([frame.assign(seizure=name) for name, frame in frames.items()],
                    ignore_index=True)
    return SimpleNamespace(combined=combine(frames), per_seizure=per, n_analysed=len(frames))


def _by_key(found):
    return {check.key: check for check in found}


def test_a_finding_every_segment_agrees_on_holds():
    steady = {"A1-A2": 60, "B1-B2": 20, "C1-C2": 5}
    result = _interictal([(f"seg-0{i}", "01" if i < 3 else "02", steady) for i in range(1, 5)])
    assert result.leader["leader"] == "A1-A2"
    found = _by_key(caseskeptic.interictal_checks(result, "x/per_segment.tsv"))

    assert [found[k].outcome for k in ("segments", "recordings", "halves", "share")] == \
        [HELD] * 4
    assert found["segments"].sentence == (
        "With each of the 4 segments left out in turn, A1-A2 was still the busiest channel "
        "in 4 of 4.")
    assert found["recordings"].sentence == (
        "With each of the 2 recordings left out in turn, A1-A2 was still the busiest channel "
        "in 2 of 2.")
    assert found["halves"].sentence == (
        "In the first 2 segment(s) in time the busiest channel was A1-A2, and in the last 2 "
        "A1-A2.")
    assert found["share"].sentence == \
        "60 of A1-A2's 240 events are from one segment (seg-01) of the 4."
    assert all(check.source == "x/per_segment.tsv" and check.what == "Interictal"
               for check in found.values())
    assert [row["without"] for row in found["segments"].rows] == \
        ["seg-01", "seg-02", "seg-03", "seg-04"]


def test_a_finding_one_segment_carries_does_not_hold_and_names_it():
    quiet = {"A1-A2": 4, "B1-B2": 20, "C1-C2": 5}
    burst = {"A1-A2": 200, "B1-B2": 20, "C1-C2": 5}
    result = _interictal([("seg-01", "01", quiet), ("seg-02", "01", burst),
                          ("seg-03", "02", quiet), ("seg-04", "02", quiet)])
    assert result.leader["leader"] == "A1-A2", "pooled, the burst makes it the busiest"
    found = _by_key(caseskeptic.interictal_checks(result))

    assert found["segments"].outcome == FAILED
    assert found["segments"].sentence == (
        "With each of the 4 segments left out in turn, A1-A2 was still the busiest channel "
        "in 3 of 4. It was not without seg-02 (B1-B2 led).")
    assert found["recordings"].outcome == FAILED
    assert "It was not without run 01 (B1-B2 led)." in found["recordings"].sentence
    assert found["halves"].outcome == FAILED
    assert found["halves"].sentence.endswith("was A1-A2, and in the last 2 B1-B2.")
    assert found["share"].outcome == FAILED
    assert found["share"].sentence == \
        "200 of A1-A2's 212 events are from one segment (seg-02) of the 4."


def test_with_nothing_left_out_the_check_is_the_analysis():
    result = _interictal([("seg-01", "01", {"A1-A2": 9, "B1-B2": 30}),
                          ("seg-02", "01", {"A1-A2": 40, "B1-B2": 12}),
                          ("seg-03", "01", {"A1-A2": 11, "B1-B2": 13})])
    measured = caseskeptic._measured(result.per_segment)
    table, leader = pool(measured)
    pd.testing.assert_frame_equal(table, result.table)
    assert caseskeptic._leader(measured) == leader["leader"] == result.leader["leader"]
    # In time order whatever order the file is in.
    shuffled = result.per_segment.sample(frac=1.0, random_state=1)
    assert [m["segment"] for m in caseskeptic._measured(shuffled)] == \
        ["seg-01", "seg-02", "seg-03"]


def test_one_segment_or_one_recording_is_said_not_passed():
    one = _interictal([("seg-01", "01", {"A1-A2": 60, "B1-B2": 20})])
    (check,) = caseskeptic.interictal_checks(one)
    assert check.outcome == NOT_POSSIBLE and check.sentence == (
        "Only one segment was analysed (5 minutes), so none could be left out: the finding "
        "rests on that one stretch.")

    same_run = _interictal([(f"seg-0{i}", "01", {"A1-A2": 60, "B1-B2": 20}) for i in (1, 2)])
    found = _by_key(caseskeptic.interictal_checks(same_run))
    assert found["recordings"].outcome == NOT_POSSIBLE
    assert "one recording" in found["recordings"].sentence

    unranked = SimpleNamespace(leader={"available": False}, per_segment=one.per_segment,
                               minutes=5.0)
    assert caseskeptic.interictal_checks(unranked) == []
    assert caseskeptic.interictal_checks(None) == []


def test_each_seizure_is_left_out_in_turn():
    steady = _ictal({"sz-01": {"LA1": 0.9, "LA2": 0.2}, "sz-02": {"LA1": 0.8, "LA2": 0.3},
                     "sz-03": {"LA1": 0.7, "LA2": 0.1}})
    (check,) = caseskeptic.ictal_checks(steady, "y/per_seizure.tsv")
    assert check.outcome == HELD and check.source == "y/per_seizure.tsv"
    assert check.sentence == ("With each of the 3 seizures left out in turn, LA1 still had "
                              "the highest median index in 3 of 3.")

    # Three seizures, the median decided by one of them.
    swing = _ictal({"sz-01": {"LA1": 0.9, "LA2": 0.1}, "sz-02": {"LA1": 0.6, "LA2": 0.5},
                    "sz-03": {"LA1": 0.1, "LA2": 0.8}})
    assert swing.combined.iloc[0]["channel"] == "LA1"
    (check,) = caseskeptic.ictal_checks(swing)
    assert check.outcome == FAILED
    assert check.sentence == ("With each of the 3 seizures left out in turn, LA1 still had "
                              "the highest median index in 2 of 3. It did not without sz-01 "
                              "(LA2 highest).")

    # A tie at the top is not another channel taking the lead: `combine`
    # orders ties by name, and LA1 comes before LA2 in the alphabet only.
    # Without sz-02 both channels have a median of 0.9.
    (check,) = caseskeptic.ictal_checks(_ictal(
        {"sz-01": {"LA1": 1.0, "LA2": 1.0}, "sz-02": {"LA1": 0.5, "LA2": 1.0},
         "sz-03": {"LA1": 0.8, "LA2": 0.8}}))
    assert check.outcome == HELD and check.sentence == (
        "With each of the 3 seizures left out in turn, LA2 still had the highest median "
        "index in 3 of 3. In 1 of those it was level with another channel (LA1).")

    (single,) = caseskeptic.ictal_checks(_ictal({"sz-01": {"LA1": 0.9, "LA2": 0.2}}))
    assert single.outcome == NOT_POSSIBLE and "rests on that one seizure" in single.sentence
    flat = _ictal({"sz-01": {"LA1": 0.0}, "sz-02": {"LA1": 0.0}})
    assert caseskeptic.ictal_checks(flat) == [], "no rise, nothing to check"


def test_no_sentence_holds_directive_language():
    quiet, burst = {"A1-A2": 4, "B1-B2": 20}, {"A1-A2": 200, "B1-B2": 20}
    found = caseskeptic.interictal_checks(_interictal(
        [("seg-01", "01", quiet), ("seg-02", "01", burst), ("seg-03", "02", quiet)]))
    found += caseskeptic.ictal_checks(_ictal({"a": {"LA1": 0.9, "LA2": 0.1},
                                              "b": {"LA1": 0.1, "LA2": 0.8}}))
    text = " ".join(check.sentence for check in found).lower() + caseskeptic.NOTE.lower()
    for banned in ("recommend", "should", "resect", "treatment", "ablate", "suggest",
                   "diagnos", "reliable", "likely", "onset zone"):
        assert banned not in text, banned
    assert "stable, not shown to be right" in caseskeptic.NOTE
