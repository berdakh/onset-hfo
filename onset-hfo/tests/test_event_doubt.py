"""Least certain first: an order fitted to the reader's own verdicts.

Asked for: put the events a reader's verdicts leave least certain at the top.
What has to hold:

* nothing is fitted before there are enough verdicts of both kinds, and the
  sentence says how many there are;
* the fit is checked on blocks of the judged events **in time order**, and is
  used only when it matches the reader more often than one verdict for all
  would; otherwise the order stays by time and the sentence gives both counts;
* when it is used, the unjudged events nearest the reader's own boundary come
  first, the judged ones after, in time;
* unsure verdicts are left out of the fit and are not offered again;
* it is deterministic, writes no verdict, and its sentence carries no figure
  for an event.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from onset_review import eventdoubt
from onset_review.eventdoubt import MIN_EACH, fit, order_keys


def _table(n=240, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "t_local": np.sort(rng.uniform(0, 600, n)),
        "channel": rng.choice(["A1-A2", "B1-B2", "C1-C2"], n),
        "kind": rng.choice(["ripple", "fast ripple"], n, p=[0.8, 0.2]),
        "duration_ms": rng.gamma(4.0, 8.0, n),
        "amplitude_uv": rng.gamma(3.0, 12.0, n),
        "frequency_hz": rng.uniform(80, 400, n),
        "prominence_db": rng.normal(10.0, 4.0, n),
        "n_peaks": rng.integers(4, 12, n),
        "with_spike": rng.random(n) < 0.2,
        "key": [f"k{i}" for i in range(n)],
    })


def _by_prominence(table, judged, cut=10.0):
    """A reader who calls an event real when it stands out of the background,
    having judged the first `judged` events in time."""
    verdicts = {key: ("agree" if db > cut else "disagree")
                for key, db in zip(table["key"][:judged], table["prominence_db"][:judged],
                                   strict=True)}
    return lambda key: verdicts.get(key, "")


def test_nothing_is_fitted_before_there_are_verdicts_of_both_kinds():
    table = _table()
    none = fit(table, lambda key: "")
    assert not none.enough and not none.usable and none.doubt == {}
    assert none.sentence() == (
        "Least certain first needs at least 8 events judged real and 8 judged not real in "
        "this recording (so far 0 and 0); until then the order is by time.")

    one_kind = fit(table, lambda key: "agree" if key in {f"k{i}" for i in range(40)} else "")
    assert (one_kind.n_real, one_kind.n_not_real) == (40, 0) and not one_kind.usable
    assert "(so far 40 and 0)" in one_kind.sentence()
    assert order_keys(table, lambda key: "", none) == list(table["key"]), "by time"
    assert fit(None, lambda key: "").sentence().startswith("Least certain first needs")
    assert order_keys(table.iloc[:0], lambda key: "", none) == []


def test_a_rule_the_measurements_can_see_is_found_and_the_boundary_comes_first():
    table = _table()
    verdict_of = _by_prominence(table, judged=80)
    state = fit(table, verdict_of)

    assert state.n_real >= MIN_EACH and state.n_not_real >= MIN_EACH
    assert state.checked == 80 and state.matched > state.baseline and state.usable
    assert state.matched >= 70, "a rule on one measurement is nearly always matched"
    assert set(state.doubt) == set(table["key"][80:]), "only unjudged events are scored"
    assert all(0.0 <= d <= 1.0 for d in state.doubt.values())

    keys = order_keys(table, verdict_of, state)
    assert sorted(keys) == sorted(table["key"]) and keys[160:] == list(table["key"][:80])
    distance = dict(zip(table["key"], (table["prominence_db"] - 10.0).abs(), strict=True))
    first, last = keys[:20], keys[140:160]
    assert np.mean([distance[k] for k in first]) < 1.0 < np.mean([distance[k] for k in last]), \
        "the events nearest the reader's own boundary are the least certain"
    assert f"({state.n_real} real, {state.n_not_real} not real)" in state.sentence()
    assert f"matched {state.matched} of 80" in state.sentence()


def test_verdicts_the_measurements_cannot_see_are_not_ordered_by():
    table = _table()
    rng = np.random.default_rng(5)
    coin = {key: rng.choice(["agree", "disagree"]) for key in table["key"][:100]}
    state = fit(table, lambda key: coin.get(key, ""))
    assert state.enough and state.checked == 100
    assert state.matched <= state.baseline and not state.usable and state.doubt == {}
    assert state.sentence() == (
        f"Your verdicts so far ({state.n_real} real, {state.n_not_real} not real) are not "
        f"matched by the events' measurements any better than one verdict for all: held "
        f"out in turn, {state.matched} of 100 against {state.baseline}. The order is by time.")
    assert order_keys(table, lambda key: coin.get(key, ""), state) == list(table["key"])


def test_the_check_holds_out_blocks_of_time_never_a_shuffle(monkeypatch):
    table = _table()
    held = []
    solve = eventdoubt._solve

    def watch(x, y):
        held.append(len(y))
        return solve(x, y)

    monkeypatch.setattr(eventdoubt, "_solve", watch)
    seen = []
    split = np.array_split
    monkeypatch.setattr(np, "array_split", lambda a, n: seen.append(list(a)) or split(a, n))
    fit(table, _by_prominence(table, judged=80))
    assert seen == [list(range(80))], "the judged events, in time order, cut into blocks"
    assert held == [64, 64, 64, 64, 64, 80], "five fits on the other four blocks, then all"


def test_unsure_is_left_out_of_the_fit_and_not_offered_again():
    table = _table()
    base = _by_prominence(table, judged=80)
    unsure = set(table["key"][80:100])

    def verdict_of(key):
        return "unsure" if key in unsure else base(key)

    state, plain = fit(table, verdict_of), fit(table, base)
    assert (state.n_real, state.n_not_real, state.checked) == \
        (plain.n_real, plain.n_not_real, plain.checked)
    assert not unsure & set(state.doubt)
    keys = order_keys(table, verdict_of, state)
    assert set(keys[:140]) == set(table["key"][100:]), "unjudged first"
    assert keys[140:] == list(table["key"][:100]), "then the judged, unsure among them, in time"


def test_it_is_deterministic_and_writes_no_verdict():
    table = _table()
    verdicts = {key: ("agree" if db > 10 else "disagree")
                for key, db in zip(table["key"][:80], table["prominence_db"][:80], strict=True)}
    before = dict(verdicts)
    one = fit(table, lambda key: verdicts.get(key, ""))
    two = fit(table.sample(frac=1.0, random_state=3), lambda key: verdicts.get(key, ""))
    assert one.doubt == two.doubt and one.matched == two.matched, "whatever order it is given"
    assert verdicts == before
    assert order_keys(table, lambda key: verdicts.get(key, ""), one) == \
        order_keys(table, lambda key: verdicts.get(key, ""), two)


def test_the_sentences_carry_no_figure_for_an_event_and_no_advice():
    table = _table()
    rng = np.random.default_rng(5)
    coin = {key: rng.choice(["agree", "disagree"]) for key in table["key"][:100]}
    for state in (fit(table, lambda key: ""), fit(table, _by_prominence(table, 80)),
                  fit(table, lambda key: coin.get(key, ""))):
        text = state.sentence().lower()
        for banned in ("%", "probab", "likely", "confiden", "predict", "recommend", "should",
                       "resect", "onset zone"):
            assert banned not in text, banned
