"""Which events a reader's own verdicts leave least certain.

A reader who has judged sixty events has, without meaning to, described what
they call real: longer, or more cycles, or standing further out of the
background. This module fits that description to the measurements the events
list already shows, and uses it for one thing: to put the events it cannot
call either way at the top of the list. Those are the events where the
reader's eye is doing work the measurements cannot, and where a second
reader is worth most.

Everything about it is shaped by what it must not become.

**It orders; it does not judge.** No verdict is ever written from it, no
event is hidden or marked by it, and the confirmed counts, the ranking and
the report are computed without it. Take the module away and every number
the application reports is unchanged.

**No probability is shown beside an event.** A reader shown "82 % real"
before deciding is no longer giving their own opinion, and the record of a
person's opinion is the whole point of `onset_review.adjudication`. The only
thing that reaches the screen is the order and one sentence about how well
the fit matches the reader's own past verdicts.

**It learns from this reader on this recording, and nothing else.** There is
no shipped model and nothing carried between patients: what one clinician
calls a ripple on one implant is not assumed of another. The cost is that it
needs verdicts of both kinds before it says anything (`MIN_EACH`).

**It is checked before it is believed, and it says the result.** The judged
events are split into blocks **by time** -- never at random, because the same
oscillation is often detected twice and near-copies on both sides of a split
flatter any model (`onset_hfo.eventml`). Each block is called by a fit on the
others. If that does not match the reader more often than calling every
event the commoner verdict would, the fit is not used and the list stays in
time order; either way the sentence gives both counts.

**Unsure is left out of the fit**, not counted as a half: it is the reader
declining to say, and the events most like it are exactly what the order is
looking for.

The fit is a ridge-penalised logistic regression on standardised
measurements, solved by Newton's method in a few lines of NumPy: small enough
to be deterministic and to read, and with nothing to install.

Qt-free; `panels.EventsPanel` and `reviewmode` are what show it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["MIN_EACH", "FOLDS", "FEATURES", "Doubt", "fit", "order_keys"]

#: Verdicts of each kind (real, not real) needed before anything is fitted.
MIN_EACH = 8
#: Blocks of time the judged events are split into for the check.
FOLDS = 5
#: Ridge penalty on the standardised coefficients.
PENALTY = 1.0

#: The measurements used, all of them columns of the events list.
FEATURES = ("duration_ms", "amplitude_uv", "frequency_hz", "prominence_db", "n_peaks",
            "with_spike", "fast_ripple", "spike")

REAL, NOT_REAL = "agree", "disagree"


@dataclass
class Doubt:
    """What the fit found, and whether it is fit to order by."""

    n_real: int = 0
    n_not_real: int = 0
    #: Held-out events called the way the reader called them, and how many
    #: were held out; `baseline` is what calling every one the commoner
    #: verdict would have matched.
    matched: int = 0
    checked: int = 0
    baseline: int = 0
    #: key -> how far from certain, 0 (the fit is sure either way) to 1.
    doubt: dict = field(default_factory=dict)

    @property
    def enough(self) -> bool:
        return self.n_real >= MIN_EACH and self.n_not_real >= MIN_EACH

    @property
    def usable(self) -> bool:
        """Enough verdicts, and the check beat the commoner verdict."""
        return self.enough and self.checked > 0 and self.matched > self.baseline

    def sentence(self) -> str:
        """How the order was arrived at, in counts."""
        if not self.enough:
            return (f"Least certain first needs at least {MIN_EACH} events judged real and "
                    f"{MIN_EACH} judged not real in this recording (so far {self.n_real} "
                    f"and {self.n_not_real}); until then the order is by time.")
        counts = f"{self.n_real} real, {self.n_not_real} not real"
        if not self.usable:
            return (f"Your verdicts so far ({counts}) are not matched by the events' "
                    f"measurements any better than one verdict for all: held out in turn, "
                    f"{self.matched} of {self.checked} against {self.baseline}. The order "
                    "is by time.")
        return (f"Least certain first, going by your own verdicts in this recording "
                f"({counts}). Held out in turn, the measurements matched {self.matched} of "
                f"{self.checked} of them; one verdict for all would match {self.baseline}.")


def _matrix(table) -> np.ndarray:
    """The events' measurements as columns, the skewed ones on a log scale."""
    kind = table["kind"].astype(str)
    columns = [
        np.log1p(table["duration_ms"].to_numpy(float).clip(min=0)),
        np.log1p(table["amplitude_uv"].to_numpy(float).clip(min=0)),
        np.log1p(table["frequency_hz"].to_numpy(float).clip(min=0)),
        table["prominence_db"].to_numpy(float),
        table["n_peaks"].to_numpy(float),
        table["with_spike"].to_numpy(float),
        (kind == "fast ripple").to_numpy(float),
        (kind == "spike").to_numpy(float),
    ]
    x = np.nan_to_num(np.column_stack(columns), nan=0.0, posinf=0.0, neginf=0.0)
    spread = x.std(axis=0)
    return (x - x.mean(axis=0)) / np.where(spread > 0, spread, 1.0)


def _solve(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ridge logistic regression by Newton's method, the two verdicts weighted
    equally whatever their numbers. Returns the intercept and coefficients."""
    design = np.column_stack([np.ones(len(x)), x])
    weight = np.where(y == 1, 0.5 / max(y.sum(), 1), 0.5 / max((1 - y).sum(), 1)) * len(y)
    penalty = PENALTY * np.eye(design.shape[1])
    penalty[0, 0] = 0.0                       # the intercept is not shrunk
    beta = np.zeros(design.shape[1])
    for _ in range(50):
        p = 1.0 / (1.0 + np.exp(-np.clip(design @ beta, -30, 30)))
        gradient = design.T @ (weight * (p - y)) + penalty @ beta
        curve = (design * (weight * p * (1 - p))[:, None]).T @ design + penalty
        step = np.linalg.solve(curve + 1e-9 * np.eye(len(beta)), gradient)
        beta = beta - step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def _probability(beta: np.ndarray, x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(beta[0] + x @ beta[1:], -30, 30)))


def fit(table, verdict_of) -> Doubt:
    """Fit the reader's verdicts on `table` (the events list's frame: every
    accepted event of the recording) and score the unjudged ones.

    `verdict_of(key)` is the reader's verdict, "" for none.
    """
    out = Doubt()
    if table is None or not len(table):
        return out
    table = table.sort_values("t_local", kind="stable").reset_index(drop=True)
    keys = [str(key) for key in table["key"]]
    verdicts = [verdict_of(key) for key in keys]
    label = np.array([1.0 if v == REAL else 0.0 if v == NOT_REAL else np.nan
                      for v in verdicts])
    judged = np.flatnonzero(~np.isnan(label))
    out.n_real = int(np.nansum(label == 1))
    out.n_not_real = int(np.nansum(label == 0))
    if not out.enough:
        return out
    x = _matrix(table)
    y = label[judged]

    # The check: blocks of the judged events in time order, each called by a
    # fit on the others. A block whose others hold one verdict only is not
    # called, and not counted.
    held = []
    for block in np.array_split(np.arange(len(judged)), FOLDS):
        rest = np.setdiff1d(np.arange(len(judged)), block)
        if not len(block) or len(set(y[rest])) < 2:
            continue
        beta = _solve(x[judged[rest]], y[rest])
        called = _probability(beta, x[judged[block]]) >= 0.5
        out.matched += int((called == (y[block] == 1)).sum())
        out.checked += len(block)
        held.extend(y[block])
    out.baseline = int(max(sum(held), len(held) - sum(held)))
    if not out.usable:
        return out

    beta = _solve(x[judged], y)
    p = _probability(beta, x)
    for index, key in enumerate(keys):
        if not verdicts[index]:
            out.doubt[key] = float(1.0 - abs(2.0 * p[index] - 1.0))
    return out


def order_keys(table, verdict_of, state: Doubt) -> list:
    """The keys of `table` in reading order: the unjudged events, least
    certain first, then the judged ones in time. In time throughout when the
    fit is not usable."""
    if table is None or not len(table):
        return []
    table = table.sort_values("t_local", kind="stable")
    keys = [str(key) for key in table["key"]]
    if not state.usable:
        return keys
    unjudged = [key for key in keys if not verdict_of(key)]
    judged = [key for key in keys if verdict_of(key)]
    # Stable, so events equally uncertain stay in time order.
    unjudged.sort(key=lambda key: -round(state.doubt.get(key, 0.0), 6))
    return unjudged + judged
