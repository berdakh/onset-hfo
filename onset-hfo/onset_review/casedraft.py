"""The reader's findings for a case: drafted from the results, theirs once edited.

A case's report (`casereport`) states what each analysis measured. What it
has never held is the paragraph a clinician actually reads first: a few lines,
in the reader's name, saying what was recorded, what was found and what
limits it. Writing that by hand means copying channel names and rates off
one screen into another, which is where a report and its results come to
disagree.

This module drafts that paragraph and keeps track of whose each line is.

**Every drafted line is quoted, not composed.** A line is the analysis's own
sentence (`InterictalResult.statement`, `IctalResult.statement`,
`casemap.statement`), a count read off the case, a caveat the analysis
itself attached, or what a check of the finding found (`caseskeptic`) --
each with the file it came from. Nothing is computed
here, no model writes anything, and a draft made twice from the same results
is the same text.

**A line the reader changes is the reader's.** The findings are edited as
plain lines. A line still identical to a drafted one keeps its source; any
other is recorded as written by whoever saved it, and the report prints it
under their name with no source claimed for it. That is the whole of the
bookkeeping: the software vouches for what it quoted and for nothing else.

**A quoted line is checked against the results every time it is shown.**
When an analysis is run again, a line quoted from the old one may no longer
be what the results say. `stale` lists every quoted line the results do not
give now; the Report step shows them, the report prints a warning above the
findings, and it stays that way until the reader drafts again or rewrites
the line as their own.

**The findings are part of what is signed.** Their text is in the report's
fingerprint (`casereport._inputs`), so a sign-off covers them and a change
to them supersedes it, like a change to any result.

Qt-free; the Report step of the case window is what edits them.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

__all__ = ["draft", "load", "save", "lines_of", "stale", "findings_path", "DRAFTED",
           "FINDINGS_NOTE"]

#: Whose a line is when it is still as drafted.
DRAFTED = "drafted from the results"

#: Printed with the findings in the report.
FINDINGS_NOTE = ("Lines marked with a source are quoted from the analysis named; the rest "
                 "are the reader's own words, and the software has not checked them.")


def findings_path(case) -> Path:
    return Path(case.derivatives) / "findings.json"


def _relative(case, path) -> str:
    try:
        return str(Path(path).relative_to(case.root))
    except ValueError:
        return str(path)


def draft(case) -> list[dict]:
    """The findings as drafted now: one ``{"text", "source"}`` per line.

    Lines appear only for what exists: a case with no ictal analysis has no
    ictal line, and says so in one line of its own.
    """
    from onset_hfo.case.segments import load_segments, seizure_caveat
    from onset_review.caseictal import latest_ictal
    from onset_review.caseinterictal import latest_result
    from onset_review.casemap import agreement, combined_table, statement

    lines: list[dict] = []

    def add(text: str, source: str) -> None:
        text = " ".join(str(text).split())
        if text:
            lines.append({"text": text, "source": source})

    recordings = case.recordings
    if recordings:
        hours = sum(float(r.duration_s) for r in recordings) / 3600.0
        length = f"{hours:.1f} hours" if hours >= 1 else f"{hours * 60:.0f} minutes"
        add(f"{len(recordings)} recording(s), {length} in all, were analysed.", "case.json")
    else:
        add("The case holds no recording.", "case.json")

    inter, ictal = latest_result(case), latest_ictal(case)
    if inter is not None:
        folder = _relative(case, inter.folder)
        _, rule, info = load_segments(case)
        if rule is not None:
            add(f"Interictal segments: {rule.describe()}.",
                _relative(case, Path(case.derivatives) / "segments.json"))
        add(f"Interictal: {inter.statement()}", f"{folder}/pooled.tsv")
        add(seizure_caveat(info), _relative(case, Path(case.derivatives) / "segments.json"))
    else:
        add("No interictal analysis has been run.", "case.json")
    if ictal is not None:
        add(f"Ictal onset: {ictal.statement()}",
            f"{_relative(case, ictal.folder)}/combined.tsv")
    else:
        add("No ictal onset analysis has been run.", "case.json")

    # How each finding holds up with part of the data left out
    # (`caseskeptic`): counts, recomputed from the results' own tables.
    from onset_review.caseskeptic import checks

    for check in checks(case):
        add(f"{check.what}, checked: {check.sentence}", check.source)

    table = combined_table(case)
    if len(table):
        found = agreement(table, ictal.consistent() if ictal else [])
        add(statement(table, found), "the combined table of the Map step")
    zone = case.zone("soz")
    if zone:
        add(f"Onset zone as marked by {case.zones['soz'].get('by') or 'the clinician'}: "
            f"{', '.join(zone)}.", "case.json")

    if not case.step_done("review") and (inter is not None or ictal is not None):
        add("The detections behind these figures have not been reviewed by a reader.",
            "case.json")
    return lines


def load(case) -> dict:
    """The saved findings, or an empty record: ``{"lines", "saved_by", "saved_at"}``."""
    path = findings_path(case)
    if not path.exists():
        return {"lines": [], "saved_by": "", "saved_at": ""}
    data = json.loads(path.read_text())
    data.setdefault("lines", [])
    return data


def lines_of(text: str) -> list[str]:
    """The non-empty lines of the editor's text, whitespace collapsed."""
    return [" ".join(line.split()) for line in str(text or "").splitlines() if line.strip()]


def save(case, text: str, by: str, drafted: list[dict] | None = None) -> dict:
    """Save `text` as the case's findings.

    A line identical to one of `drafted` (the draft the reader started from;
    by default the lines the saved findings already hold a source for, plus
    the draft as it would be made now) keeps that line's source. Every other
    line is `by`'s. Logged; an empty text removes the findings.
    """
    if not str(by or "").strip():
        raise ValueError("findings are saved under a reader's name")
    before = load(case)
    known = {entry["text"]: entry for entry in before["lines"] if entry.get("source")}
    for entry in (draft(case) if drafted is None else drafted):
        known[entry["text"]] = {**entry, "by": DRAFTED}
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    lines = []
    for line in lines_of(text):
        kept = known.get(line)
        if kept is not None:
            lines.append({"text": line, "source": kept["source"], "by": DRAFTED})
        else:
            old = next((e for e in before["lines"] if e["text"] == line), None)
            lines.append({"text": line, "source": "",
                          "by": (old or {}).get("by") or by,
                          "at": (old or {}).get("at") or now})
    path = findings_path(case)
    if not lines:
        if path.exists():
            path.unlink()
            case.record("removed the findings", "", by)
        return load(case)
    quoted = [entry for entry in lines if entry["source"]]
    record = {"schema": 1, "lines": lines, "saved_by": by, "saved_at": now}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1) + "\n")
    own = len(lines) - len(quoted)
    case.record("saved the findings",
                f"{len(lines)} line(s): {len(quoted)} quoted from the results, "
                f"{own} in the reader's own words", by)
    return record


def stale(case, record: dict | None = None) -> list[str]:
    """The quoted lines that the results no longer give: an analysis was run
    again, or a zone, a tick or a setting changed, since they were drafted."""
    record = load(case) if record is None else record
    quoted = [entry["text"] for entry in record["lines"] if entry.get("source")]
    if not quoted:
        return []
    now = {entry["text"] for entry in draft(case)}
    return [text for text in quoted if text not in now]
