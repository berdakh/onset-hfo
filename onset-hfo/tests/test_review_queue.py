"""The review queue: which events to judge next, and when more cannot matter.

Asked for: a reader should not have to judge four hundred events to learn
which channel has the most real ones. What has to hold:

* a channel's confirmed count is bounded by what is confirmed (floor) and
  what is confirmed plus unjudged (ceiling), and nothing else is assumed;
* a channel could still lead when its ceiling reaches the highest floor among
  the others; the question is settled when one channel's floor is above every
  other ceiling, or the channels that could lead are judged in full and level;
* it is settled at the first verdict that makes it certain and not before,
  and no later verdict can unsettle it -- checked against every completion;
* unsure is judged and not confirmed; nothing confirmed is never a lead;
* the order puts the channels that could lead first, highest ceiling first,
  keeps the channel being read first while it could still lead, and leaves
  the rest in the ranking's order;
* the sentence states counts and makes no prediction.
"""

from __future__ import annotations

import itertools

import pandas as pd
import pytest

from onset_review.reviewqueue import channel_order, standing


def _list(spec):
    """{channel: (total, confirmed, rejected, unsure)} -> (frame, verdict_of)."""
    rows, verdicts = [], {}
    for channel, (total, confirmed, rejected, unsure) in spec.items():
        for i in range(total):
            key = f"{channel}|{i}"
            rows.append((channel, key))
            if i < confirmed:
                verdicts[key] = "agree"
            elif i < confirmed + rejected:
                verdicts[key] = "disagree"
            elif i < confirmed + rejected + unsure:
                verdicts[key] = "unsure"
    frame = pd.DataFrame(rows, columns=["channel", "key"])
    return frame, lambda key: verdicts.get(key, "")


def _standing(spec):
    frame, verdict_of = _list(spec)
    return standing(frame, verdict_of, ranking=list(spec))


def test_a_channel_is_bounded_by_what_is_confirmed_and_what_is_left():
    state = _standing({"A": (50, 6, 3, 2), "B": (30, 0, 0, 0)})
    a, b = state.channels
    assert (a.total, a.confirmed, a.rejected, a.unsure, a.left) == (50, 6, 3, 2, 39)
    assert (a.floor, a.ceiling) == (6, 45), "unsure is judged, and not confirmed"
    assert (b.floor, b.ceiling) == (0, 30)
    assert state.left == 69


def test_nothing_judged_is_not_settled_and_says_so():
    state = _standing({"A": (50, 0, 0, 0), "B": (30, 0, 0, 0), "C": (5, 0, 0, 0)})
    assert not state.settled and state.leaders == ()
    assert [c.channel for c in state.contenders] == ["A", "B", "C"]
    assert state.sentence() == "No event is confirmed yet: 85 unjudged event(s) on 3 channel(s)."


def test_a_channel_that_cannot_reach_the_floor_is_out():
    state = _standing({"A": (50, 6, 0, 0), "B": (30, 0, 0, 0), "C": (5, 0, 0, 0)})
    assert [c.channel for c in state.contenders] == ["A", "B"]
    assert state.left_to_settle == 74 and not state.settled
    assert state.sentence() == (
        "2 channels could still have the most confirmed events (A, B), with 74 unjudged "
        "event(s) on them. The other 5 unjudged event(s) cannot change which leads.")


def test_it_settles_at_the_first_verdict_that_makes_it_certain():
    level = _standing({"A": (50, 30, 0, 0), "B": (30, 0, 0, 0)})
    assert not level.settled, "30 confirmed against a channel that could reach 30 is not a lead"
    state = _standing({"A": (50, 31, 0, 0), "B": (30, 0, 0, 0), "C": (5, 0, 0, 0)})
    assert state.settled and state.leaders == ("A",)
    assert state.sentence() == (
        "Settled: A has the most confirmed events (31 confirmed; no other channel can "
        "reach more than 30); the 54 unjudged event(s) cannot change that.")


def test_rejections_can_settle_it_for_another_channel():
    state = _standing({"A": (50, 4, 44, 0), "B": (30, 7, 0, 0)})
    assert [(c.channel, c.ceiling) for c in state.channels] == [("A", 6), ("B", 30)]
    assert state.settled and state.leaders == ("B",)


def test_channels_judged_in_full_and_level_are_settled_level():
    state = _standing({"A": (50, 10, 40, 0), "B": (30, 10, 20, 0), "C": (5, 0, 0, 0)})
    assert state.settled and state.leaders == ("A", "B")
    assert state.sentence() == (
        "Settled level: A, B each have 10 confirmed events, and every event on them is "
        "judged. The 5 unjudged event(s) elsewhere cannot change that.")


def test_nothing_confirmed_is_never_a_lead():
    done = _standing({"A": (4, 0, 4, 0), "B": (3, 0, 2, 1)})
    assert not done.settled and done.contenders == []
    assert done.sentence() == "Every event in the list is judged and none is confirmed."
    one_left = _standing({"A": (2, 0, 2, 0), "B": (3, 0, 0, 0)})
    assert not one_left.settled, "B could yet have none confirmed, which is not a lead"
    assert _standing({}).sentence() == "No event in the list."


@pytest.mark.parametrize("spec", [
    {"A": (4, 3, 0, 0), "B": (2, 0, 0, 0), "C": (3, 1, 1, 0)},
    {"A": (3, 1, 0, 0), "B": (3, 1, 0, 0), "C": (2, 0, 0, 0)},
    {"A": (4, 0, 3, 0), "B": (3, 2, 0, 0), "C": (1, 0, 0, 1)},
    {"A": (3, 0, 0, 0), "B": (3, 0, 0, 0)},
    {"A": (5, 2, 2, 0), "B": (2, 2, 0, 0), "C": (2, 0, 0, 0)},
])
def test_settled_is_exactly_when_no_completion_changes_the_leader(spec):
    """The claim itself, by brute force: give every unjudged event every
    possible verdict and see which channels end with the most confirmed."""
    frame, verdict_of = _list(spec)
    state = standing(frame, verdict_of, ranking=list(spec))
    unjudged = [key for key in frame["key"] if not verdict_of(key)]
    channel_of = dict(zip(frame["key"], frame["channel"], strict=True))
    outcomes, can_lead = set(), set()
    for choice in itertools.product(("agree", "disagree"), repeat=len(unjudged)):
        counts = {c.channel: c.confirmed for c in state.channels}
        for key, verdict in zip(unjudged, choice, strict=True):
            counts[channel_of[key]] += verdict == "agree"
        best = max(counts.values())
        leaders = frozenset(name for name, n in counts.items() if n == best and best > 0)
        outcomes.add(leaders)
        can_lead |= leaders
    assert {c.channel for c in state.contenders} == can_lead, \
        "the contenders are exactly the channels some completion leaves leading"
    one_answer = len(outcomes) == 1 and outcomes != {frozenset()}
    assert state.settled == one_answer
    if state.settled:
        assert set(state.leaders) == next(iter(outcomes))


def test_the_order_reads_what_could_lead_first():
    state = _standing({"A": (50, 10, 21, 0), "B": (30, 2, 0, 0), "C": (5, 0, 0, 0),
                       "D": (40, 0, 0, 0)})
    # Ceilings: A 29, B 30, C 5, D 40; the floor to reach is 10.
    assert channel_order(state) == ["D", "B", "A", "C"]
    assert channel_order(state, current="A") == ["A", "D", "B", "C"], \
        "the channel being read stays first while it could still lead"
    assert channel_order(state, current="C") == ["D", "B", "A", "C"], \
        "a channel that cannot lead is not kept first"
    full = _standing({"A": (3, 3, 0, 0), "B": (9, 0, 0, 0)})
    assert channel_order(full, current="A") == ["B", "A"], \
        "nor one with nothing left to judge"


def test_channels_the_ranking_does_not_name_follow_by_name():
    frame, verdict_of = _list({"Z": (1, 0, 0, 0), "B": (1, 0, 0, 0), "A": (1, 0, 0, 0)})
    state = standing(frame, verdict_of, ranking=["B"])
    assert [c.channel for c in state.channels] == ["B", "A", "Z"]
    assert standing(None, verdict_of).channels == []


def test_the_sentence_states_counts_and_predicts_nothing():
    for spec in ({"A": (50, 6, 0, 0), "B": (30, 0, 0, 0)}, {"A": (50, 31, 0, 0), "B": (30, 0, 0, 0)},
                 {"A": (5, 2, 3, 0), "B": (4, 2, 2, 0)}, {"A": (2, 0, 0, 0)}):
        text = _standing(spec).sentence().lower()
        for banned in ("likely", "probab", "expect", "estimate", "predict", "recommend",
                       "should", "resect", "onset zone", "epileptogenic"):
            assert banned not in text, banned
