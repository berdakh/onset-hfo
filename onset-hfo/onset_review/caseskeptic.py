"""How a case's findings hold up when part of the data is taken away.

"AD1-AD2 is the busiest at 12/min" is one number from all of the data. A
reader about to repeat it in a meeting needs to know something else: would
it still be true without the one segment that happened to be noisy, without
the second night, without the third seizure? This module asks those
questions of results that already exist, and answers in counts.

**Nothing is detected again.** The interictal run kept each segment's events
and clean seconds per channel (`per_segment.tsv`), and the ictal run each
seizure's index per channel (`per_seizure.tsv`). Leaving a segment out is
pooling the others with the function that pooled them all
(`onset_hfo.case.pooling.pool`); leaving a seizure out is combining the
others with the function that combined them all (`onset_hfo.ictal.combine`).
So a check takes milliseconds, changes no file, and cannot disagree with the
analysis about how a rate or an index is computed.

**The checks.**

* *Each segment left out in turn*: was the busiest channel still the busiest,
  and if not, which was, and without which segment.
* *Each recording left out in turn*, when there is more than one.
* *The two halves in time*: the busiest channel in the first half of the
  segments and in the second.
* *One segment's share*: how many of the busiest channel's events come from
  the single segment that gave it most. It "did not hold" when that is more
  than half of them and more than twice an even share; the sentence gives
  the counts, so a reader can set a different bar.
* *Each seizure left out in turn*: was the channel with the highest median
  index still the highest.

**What a check that holds does not show.** These ask whether the finding
depends on one piece of *this* data. They say nothing about a different
threshold or detector (that needs detecting again:
`onset_review.sensitivity`), nothing about tissue no electrode reached, and
nothing about outcome. A finding that survives every check here is stable,
which is not the same as right.

**Where there is nothing to leave out, it says so.** One segment, or one
seizure, cannot be checked against itself; the sentence then names what the
finding rests on, which is itself what a reader needs to hear.

No file is written: the checks are recomputed from the results whenever they
are shown, so they are never out of date and add nothing to what a sign-off
covers. Qt-free.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

__all__ = ["Check", "interictal_checks", "ictal_checks", "checks", "HELD", "FAILED",
           "NOT_POSSIBLE", "NOTE"]

HELD, FAILED, NOT_POSSIBLE = "held", "did not hold", "could not be checked"

#: Printed wherever the checks are shown.
NOTE = ("These checks leave out part of this case's data and compute the finding again. "
        "They do not try another threshold or detector, and a finding that holds is "
        "stable, not shown to be right.")


@dataclass
class Check:
    """One question asked of a finding."""

    key: str
    what: str            # "Interictal" or "Ictal onset"
    outcome: str         # HELD, FAILED or NOT_POSSIBLE
    sentence: str
    source: str = ""     # the file the check was computed from
    #: One row per thing left out: {"without", "leader", "same"}.
    rows: list = field(default_factory=list)


def _measured(per_segment: pd.DataFrame) -> list[dict]:
    """`per_segment.tsv` back into what `pool` takes, in time order."""
    out = []
    frame = per_segment.sort_values(["run", "start"], kind="stable")
    for segment, part in frame.groupby("segment", sort=False):
        out.append({"segment": str(segment), "run": str(part["run"].iloc[0]),
                    "start": float(part["start"].iloc[0]),
                    "counts": dict(zip(part["channel"], part["n_events"].astype(int),
                                       strict=True)),
                    "seconds": dict(zip(part["channel"], part["seconds"].astype(float),
                                        strict=True)),
                    "tied": list(part.loc[part["tied"].astype(bool), "channel"])})
    return out


def _leader(measured: list[dict]) -> str:
    from onset_hfo.case.pooling import pool

    if not measured:
        return ""
    _table, leader = pool(measured)
    return str(leader.get("leader") or "") if leader.get("available") else ""


def _left_out(groups: dict, lead: str, what: str, key: str, noun: str,
              source: str) -> Check:
    """`groups`: label -> the segments that remain when it is left out."""
    rows = []
    for label, rest in groups.items():
        now = _leader(rest)
        rows.append({"without": label, "leader": now, "same": now == lead})
    same = sum(row["same"] for row in rows)
    text = (f"With each of the {len(rows)} {noun}s left out in turn, {lead} was still the "
            f"busiest channel in {same} of {len(rows)}.")
    changed = [row for row in rows if not row["same"]]
    if changed:
        text += " It was not without " + "; ".join(
            f"{row['without']} ({row['leader'] or 'no channel could be ranked'} led)"
            for row in changed[:6]) + ("; …" if len(changed) > 6 else "") + "."
    return Check(key, what, HELD if not changed else FAILED, text, source, rows)


def interictal_checks(result, source: str = "") -> list[Check]:
    """The checks on an interictal result (`caseinterictal.InterictalResult`)."""
    what = "Interictal"
    if result is None or not result.leader.get("available"):
        return []
    lead = str(result.leader["leader"])
    measured = _measured(result.per_segment)
    out: list[Check] = []

    if len(measured) < 2:
        out.append(Check("segments", what, NOT_POSSIBLE,
                         f"Only one segment was analysed ({result.minutes:.0f} minutes), so "
                         "none could be left out: the finding rests on that one stretch.",
                         source))
        return out

    out.append(_left_out({m["segment"]: [o for o in measured if o is not m]
                          for m in measured}, lead, what, "segments", "segment", source))

    runs = list(dict.fromkeys(m["run"] for m in measured))
    if len(runs) > 1:
        out.append(_left_out({f"run {run}": [m for m in measured if m["run"] != run]
                              for run in runs}, lead, what, "recordings", "recording",
                             source))
    else:
        out.append(Check("recordings", what, NOT_POSSIBLE,
                         "Every segment is from one recording, so the finding could not be "
                         "checked against another.", source))

    half = len(measured) // 2
    first, second = _leader(measured[:half]), _leader(measured[half:])
    agree = first == lead and second == lead
    out.append(Check(
        "halves", what, HELD if agree else FAILED,
        (f"In the first {half} segment(s) in time the busiest channel was "
         f"{first or 'none that could be ranked'}, and in the last {len(measured) - half} "
         f"{second or 'none that could be ranked'}."), source,
        [{"without": "the last half", "leader": first, "same": first == lead},
         {"without": "the first half", "leader": second, "same": second == lead}]))

    counts = {m["segment"]: int(m["counts"].get(lead, 0)) for m in measured}
    total = sum(counts.values())
    if total:
        most = max(counts, key=counts.get)
        # A share above what an even spread would give by this much is one
        # segment carrying the finding.
        even = 1.0 / len(measured)
        heavy = counts[most] / total > max(0.5, 2 * even)
        out.append(Check(
            "share", what, FAILED if heavy else HELD,
            f"{counts[most]} of {lead}'s {total} events are from one segment ({most}) of "
            f"the {len(measured)}.", source))
    return out


def ictal_checks(result, source: str = "") -> list[Check]:
    """The checks on an ictal result (`caseictal.IctalResult`)."""
    from onset_hfo.ictal import combine

    what = "Ictal onset"
    if result is None or result.combined.empty or not result.n_analysed:
        return []
    top = result.combined.iloc[0]
    if float(top["median_ei"]) <= 0:
        return []
    lead = str(top["channel"])
    per = result.per_seizure
    seizures = {str(name): part.drop(columns="seizure").reset_index(drop=True)
                for name, part in per.groupby(per["seizure"].astype(str), sort=False)}
    if len(seizures) < 2:
        return [Check("seizures", what, NOT_POSSIBLE,
                      "Only one seizure was analysed, so none could be left out: the "
                      "finding rests on that one seizure.", source)]
    rows = []
    for name in seizures:
        rest = combine({k: v for k, v in seizures.items() if k != name})
        best = float(rest["median_ei"].max()) if len(rest) else 0.0
        # Every channel level at the highest median: `combine` orders ties by
        # name, and a tie broken by the alphabet is not another channel
        # taking the lead.
        level = [str(c) for c in rest.loc[rest["median_ei"] == best, "channel"]] \
            if best > 0 else []
        now = lead if lead in level else (level[0] if level else "")
        rows.append({"without": name, "leader": now, "same": now == lead,
                     "level_with": [c for c in level if c != now]})
    same = sum(row["same"] for row in rows)
    text = (f"With each of the {len(rows)} seizures left out in turn, {lead} still had the "
            f"highest median index in {same} of {len(rows)}.")
    shared = [row for row in rows if row["same"] and row["level_with"]]
    if shared:
        text += (f" In {len(shared)} of those it was level with another channel "
                 f"({', '.join(dict.fromkeys(c for row in shared for c in row['level_with']))}).")
    changed = [row for row in rows if not row["same"]]
    if changed:
        text += " It did not without " + "; ".join(
            f"{row['without']} ({row['leader'] or 'no channel rose'} highest)"
            for row in changed[:6]) + ("; …" if len(changed) > 6 else "") + "."
    return [Check("seizures", what, HELD if not changed else FAILED, text, source, rows)]


def checks(case) -> list[Check]:
    """Every check on the case's latest results, interictal first."""
    from pathlib import Path

    from onset_review.caseictal import latest_ictal
    from onset_review.caseinterictal import latest_result

    def relative(folder, name: str) -> str:
        try:
            return str((Path(folder) / name).relative_to(case.root))
        except ValueError:
            return str(Path(folder) / name)

    inter, ictal = latest_result(case), latest_ictal(case)
    out: list[Check] = []
    if inter is not None:
        out += interictal_checks(inter, relative(inter.folder, "per_segment.tsv"))
    if ictal is not None:
        out += ictal_checks(ictal, relative(ictal.folder, "per_seizure.tsv"))
    return out
