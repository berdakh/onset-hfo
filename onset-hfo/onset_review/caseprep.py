"""Prepare a case with nobody at the window, and say what is left for a reader.

A case (`onset_hfo.case`) is worked through in steps, and until now every one
of them needed a person pressing a button: draw the overview, choose the
segments, run the interictal analysis, run the ictal one. None of those four
involves a judgement -- each is a rule the reader already set, applied to
recordings the reader already converted -- and together they are most of an
hour of waiting. This module runs them in order, unattended, so that the
reader opens a case that is already analysed and starts at the part only a
reader can do.

**What it will not do is as much the point as what it does.**

*It ticks no step.* A step's tick (`Case.mark_step`) is a person saying they
looked. The analysis here is run and logged, and the Channels, Annotate and
Review steps stay exactly as the reader left them. A report is no closer to
being producible after a prep than before it (`casereport.readiness`), and
the brief lists what still stands in its way.

*It changes no rule.* Segments are chosen by the rule the case already has
(or the default one), by the same function the Segments step calls. When no
sleep is scored that rule finds nothing, and the prep stops the interictal
analysis there and says so, rather than quietly analysing wakefulness under a
heading that says sleep. A caller who wants "any time until sleep is scored"
asks for it by name (`any_stage_if_unscored`), the brief says it was asked
for, and the stages the rule wanted are kept so the next prep goes back to
them once sleep is marked.

*It writes no sentence of its own about the patient.* What was measured is
quoted from the analyses' own statements (`InterictalResult.statement`,
`IctalResult.statement`), each beside the folder its numbers are in. The
brief adds what was run, what could not be, and what is waiting -- and
nothing that reads as advice about the patient.

*One step failing does not take the rest with it.* A recording that cannot
be read fails its own step, with the error, and the steps that do not depend
on it still run. The brief leads with what failed.

Run twice on a case nothing has touched, it does the work once: the inputs
(recordings, channel tables, marks, analysis settings, rule) are checksummed,
and a prep whose inputs match the last complete one returns that one. That is
what makes it safe to schedule every night for the length of a monitoring
stay, and it is more than tidiness: a new analysis folder changes what a
report rests on (`casereport.fingerprint`), which voids the sign-offs made
against the old one. So a prep makes one only when an input to the analysis
changed, and a reader ticking a step is not such an input. The brief is
therefore of the moment it was written; `casereport.readiness` is the live
answer::

    python -m onset_hfo.case prep /data/cases/P017

Qt-free, like the analyses it drives.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from onset_hfo.case import overview
from onset_hfo.case import segments as segments_module
from onset_hfo.case.model import new_run_folder
from onset_hfo.config import PIPELINE_VERSION

__all__ = ["prepare_case", "latest_prep", "PrepStep", "PrepResult", "PREPARED_BY",
           "DONE", "SKIPPED", "FAILED"]

#: Who the case's log names for what a prep did, so an entry made by a person
#: at the window and one made unattended can be told apart at a glance.
PREPARED_BY = "case prep (unattended)"

DONE, SKIPPED, FAILED = "done", "skipped", "failed"

#: More than this share of contacts under `overview.FLAT_UV` and a block
#: counts as flat -- the Segments step's own threshold, so a prep and the
#: window choose the same segments from the same recordings.
FLAT_SHARE = 0.5


@dataclass
class PrepStep:
    """One thing the prep tried: what, how it ended, and the detail."""

    key: str
    title: str
    status: str
    detail: str = ""

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class PrepResult:
    """What a prep did. `folder` holds `brief.md` and `prep.json`."""

    case_id: str
    when: str
    folder: Path
    steps: list = field(default_factory=list)
    #: What was measured, in the analyses' own words: {what, statement, folder}.
    measured: list = field(default_factory=list)
    #: How each finding holds up with part of the data left out
    #: (`caseskeptic`): {what, outcome, sentence}.
    held: list = field(default_factory=list)
    #: What only a reader can settle, one sentence each.
    for_reader: list = field(default_factory=list)
    rule: str = ""
    fingerprint: str = ""
    #: True when nothing had changed since this prep and it was returned as is.
    unchanged: bool = False

    @property
    def failed(self) -> list:
        return [step for step in self.steps if step.status == FAILED]

    def to_json(self) -> dict:
        return {"schema": 1, "case": self.case_id, "when": self.when,
                "version": PIPELINE_VERSION, "by": PREPARED_BY,
                "steps": [step.to_json() for step in self.steps],
                "measured": list(self.measured), "held": list(self.held),
                "for_reader": list(self.for_reader),
                "rule": self.rule, "fingerprint": self.fingerprint}

    def brief(self) -> str:
        """The brief as Markdown: failures, what ran, what it measured, what waits."""
        lines = [f"# Case prep — {self.case_id} — {self.when}", "",
                 f"Run unattended by onset-hfo {PIPELINE_VERSION}. It ran the analyses "
                 "the case's own settings describe and ticked no step. Every figure "
                 "below is quoted from the analysis that measured it, in the folder "
                 "named beside it. Nothing here is a clinical judgement.", ""]
        if self.failed:
            lines += ["## Could not be run", ""]
            lines += [f"- **{step.title}**: {step.detail}" for step in self.failed]
            lines.append("")
        lines += ["## What was run", "", "| step | outcome | detail |", "|---|---|---|"]
        lines += [f"| {step.title} | {step.status} | {_cell(step.detail)} |"
                  for step in self.steps]
        lines.append("")
        if self.measured:
            lines += ["## What it measured", ""]
            for item in self.measured:
                lines += [f"**{item['what']}** (`{item['folder']}`)", "", item["statement"], ""]
        if self.held:
            from onset_review.caseskeptic import NOTE

            lines += ["## How it holds up", ""]
            lines += [f"- **{item['what']}, {item['outcome']}:** {item['sentence']}"
                      for item in self.held]
            lines += ["", NOTE, ""]
        lines += ["## Waiting for a reader", ""]
        lines += [f"- {text}" for text in self.for_reader] or \
            ["- Nothing the prep can see. The detections are still unreviewed until "
             "a reader says otherwise."]
        lines.append("")
        if self.rule:
            lines += ["## The segment rule", "", self.rule, ""]
        return "\n".join(lines)


def _cell(text: str) -> str:
    return str(text).replace("|", "/").replace("\n", " ")


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _fingerprint(case, rule, any_stage_if_unscored: bool, with_ictal: bool) -> str:
    """One checksum of everything a prep's outcome depends on."""
    items: dict = {
        "version": PIPELINE_VERSION,
        "recordings": [(r.session, r.run, r.source_sha256) for r in case.recordings],
        "analysis": case.analysis, "rule": asdict(rule),
        "any_stage_if_unscored": bool(any_stage_if_unscored), "with_ictal": bool(with_ictal)}
    for rec in case.recordings:
        where = case.where(rec)
        for suffix in ("channels.tsv", "events.tsv"):
            path = where.path(suffix)
            items[f"{where.stem}_{suffix}"] = _sha(path) if path.exists() else ""
    blob = json.dumps(items, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


def _base_rule(case, rule):
    """The rule to choose by: the caller's, else the case's saved one (with the
    stages it wanted, if an earlier prep had to set them aside), else the
    default."""
    if rule is not None:
        return rule
    _, saved, info = segments_module.load_segments(case)
    if saved is None:
        return segments_module.SegmentRule()
    wanted = info.get("stages_wanted")
    if wanted:
        saved = dataclasses.replace(saved, stages=tuple(wanted))
    return saved


def _hours(seconds: float) -> str:
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def prepare_case(case, files=(), all_as: str = "", mains: float | None = None, bad=(),
                 rule=None, any_stage_if_unscored: bool = False, with_ictal: bool = True,
                 force: bool = False, progress=None, should_stop=None) -> PrepResult:
    """Run every step of `case` that needs no judgement, and write the brief.

    `files` are clinical files to convert first; they need `all_as` ("seeg" or
    "ecog") and `mains` (50 or 60), the two things a file cannot be trusted to
    say, exactly as ``python -m onset_hfo.case convert`` does. A file the case
    holds already is skipped by its checksum.

    `rule` overrides the case's segment rule. `any_stage_if_unscored` takes
    segments from any time when no sleep is scored (and says so); without it
    the interictal analysis waits for sleep to be marked. `force` runs even
    when nothing has changed since the last prep.

    `progress(fraction, message)` and `should_stop()` are passed down to the
    long steps. A stop raises `InterruptedError`, as it does in each of them.
    """
    say = progress or (lambda fraction, message: None)
    steps: list[PrepStep] = []
    reader: list[str] = []
    measured: list[dict] = []

    def attempt(key: str, title: str, work):
        """Run one step. `work()` returns (status, detail); an error is a
        failed step with its message, and the prep goes on."""
        try:
            status, detail = work()
        except InterruptedError:
            raise
        except Exception as error:      # noqa: BLE001 - one step failing must not stop the rest
            status, detail = FAILED, f"{type(error).__name__}: {error}"[:400]
        steps.append(PrepStep(key, title, status, detail))
        return status

    # -- 1. new files ---------------------------------------------------------------
    if files:
        say(0.02, "Converting new files")
        attempt("import", "Convert new files",
                lambda: _convert(case, files, all_as, mains, bad, should_stop))

    base = _base_rule(case, rule)
    mark = _fingerprint(case, base, any_stage_if_unscored, with_ictal)
    if not force:
        last = latest_prep(case)
        # Only when every file offered was in the case already: a file that
        # failed to convert has to reach a brief, not be hidden behind the
        # last one.
        if last is not None and last.fingerprint == mark and not last.failed \
                and all(step.status == SKIPPED for step in steps):
            last.unchanged = True
            return last

    if not case.recordings:
        steps.append(PrepStep("import", "Recordings", SKIPPED,
                              "the case holds no recording: convert one first"))
        reader.append("The case holds no recording. Convert the clinical files into it.")

    # -- 2. the overview, which is where flat stretches come from -----------------
    flat: dict[str, list] = {}

    def draw_overview():
        seconds = 0.0
        for index, rec in enumerate(case.recordings):
            say(0.05 + 0.15 * index / max(len(case.recordings), 1),
                f"Overview of run {rec.run}")
            frame = overview.cached_envelope(case, rec, should_stop=should_stop)
            block = float(frame.attrs.get("block_s", 30.0))
            spans = [(float(t), float(t) + block)
                     for t in frame.loc[frame["flat_share"] > FLAT_SHARE, "t"]]
            flat[rec.run] = spans
            seconds += block * len(spans)
        total = sum(float(r.duration_s) for r in case.recordings)
        return DONE, (f"{_hours(total)} in {len(case.recordings)} recording(s); "
                      f"{_hours(seconds)} mostly flat")

    if case.recordings:
        attempt("overview", "Overview", draw_overview)

    # -- 3. segments, by the case's rule -------------------------------------------
    chosen = {"frame": None, "rule": base, "info": {}}

    def choose_segments():
        recordings = [{"run": rec.run, "duration": rec.duration_s, "marks": case.marks(rec),
                       "flat": flat.get(rec.run, [])} for rec in case.recordings]
        used = base
        frame, info = segments_module.choose(recordings, used)
        if not len(frame) and info.get("no_sleep_scored") and any_stage_if_unscored:
            used = dataclasses.replace(base, stages=())
            frame, info = segments_module.choose(recordings, used)
            # Kept with the choice, so the next prep returns to these stages
            # once somebody has scored sleep.
            info["stages_wanted"] = list(base.stages)
            reader.append(
                "No sleep is scored, so the segments were taken from any time of the "
                "recordings, as this prep was asked to. Interictal rates differ between "
                "sleep and wakefulness; score sleep on the Annotate step and the next "
                "prep will choose by stage again.")
        chosen.update(frame=frame, rule=used, info=info)
        if not len(frame):
            reader.append(segments_module.describe_choice(frame, info, used))
            return SKIPPED, "no stretch of the recordings qualifies under the rule"
        segments_module.save_segments(case, frame, used, info)
        caveat = segments_module.seizure_caveat(info)
        if caveat:
            reader.append(caveat)
        return DONE, (f"{len(frame)} segment(s), {frame['duration'].sum() / 60:.0f} min, "
                      f"of {info['available_s'] / 60:.0f} min that qualified")

    if case.recordings:
        say(0.22, "Choosing segments")
        attempt("segments", "Segments", choose_segments)

    # -- 4. interictal --------------------------------------------------------------
    def interictal():
        from onset_review.caseinterictal import run_interictal

        frame = chosen["frame"]
        if frame is None or not len(frame):
            return SKIPPED, "no segment to analyse"
        result = run_interictal(
            case, frame, should_stop=should_stop,
            progress=lambda fraction: say(0.25 + 0.45 * fraction, "Interictal analysis"))
        statement = result.statement()
        lead = result.leader.get("leader") if result.leader.get("available") else None
        if lead:
            row = result.table.loc[result.table["channel"] == lead]
            if len(row):
                statement += (f" Segment by segment, {lead} was among the channels tied "
                              f"for busiest in {int(row['segments_tied'].iloc[0])} of "
                              f"{int(row['segments_analysed'].iloc[0])}.")
        measured.append({"what": "Interictal", "statement": statement,
                         "folder": _relative(case, result.folder)})
        return DONE, f"{result.n_segments} segment(s), {result.minutes:.0f} min pooled"

    if case.recordings:
        attempt("interictal", "Interictal analysis", interictal)

    # -- 5. ictal --------------------------------------------------------------------
    def ictal():
        from onset_review.caseictal import run_ictal, seizures_of

        seizures = seizures_of(case)
        for row in seizures.loc[~seizures["usable"].astype(bool)].itertuples() \
                if len(seizures) else ():
            reader.append(f"Seizure {row.seizure} (run {row.run}, {row.onset:g} s) was "
                          f"not analysed: {row.note}.")
        usable = int(seizures["usable"].astype(bool).sum()) if len(seizures) else 0
        if not usable:
            return SKIPPED, ("no seizure is marked" if not len(seizures) else
                             "no marked seizure can be analysed")
        result = run_ictal(
            case, seizures, should_stop=should_stop,
            progress=lambda fraction: say(0.72 + 0.23 * fraction, "Ictal onset analysis"))
        status = result.seizures
        for row in status.loc[status["status"] != "ok"].itertuples() \
                if "status" in status else ():
            if bool(getattr(row, "usable", True)):
                reader.append(f"Seizure {row.seizure} could not be analysed: {row.status}.")
        measured.append({"what": "Ictal onset", "statement": result.statement(),
                         "folder": _relative(case, result.folder)})
        return DONE, f"{result.n_analysed} of {len(seizures)} marked seizure(s) analysed"

    if case.recordings and with_ictal:
        attempt("ictal", "Ictal onset analysis", ictal)
    elif case.recordings:
        steps.append(PrepStep("ictal", "Ictal onset analysis", SKIPPED, "not asked for"))

    # -- 6. what stands between this case and a report ------------------------------
    def standing():
        from onset_review.casereport import readiness

        unmet = [(what, why) for what, met, why in readiness(case) if not met]
        reader.extend(f"Before a report — {what}: {why}." for what, why in unmet)
        return DONE, (f"{len(unmet)} thing(s) a report still waits for" if unmet
                      else "nothing a report still waits for")

    say(0.96, "Checking what a report still waits for")
    attempt("readiness", "Report readiness", standing)

    # -- 6b. how the findings hold up with part of the data left out -----------------
    held: list[dict] = []

    def hold_up():
        from onset_review.caseskeptic import checks

        found = checks(case)
        held.extend({"what": c.what, "outcome": c.outcome, "sentence": c.sentence}
                    for c in found)
        return (DONE if found else SKIPPED), (
            f"{len(found)} check(s)" if found else "no finding to check")

    attempt("skeptic", "Checks of the findings", hold_up)

    for step in steps:
        if step.status == FAILED:
            reader.insert(0, f"{step.title} could not be run ({step.detail}). "
                             "Nothing that depends on it is in this brief.")

    # -- 7. the brief ----------------------------------------------------------------
    folder = new_run_folder(Path(case.derivatives) / "prep")
    result = PrepResult(case_id=case.case_id, when=time.strftime("%Y-%m-%d %H:%M"),
                        folder=folder, steps=steps, measured=measured, held=held,
                        for_reader=list(dict.fromkeys(reader)),
                        rule=chosen["rule"].describe(), fingerprint=mark)
    (folder / "brief.md").write_text(result.brief(), encoding="utf-8")
    (folder / "prep.json").write_text(json.dumps(result.to_json(), indent=1, default=str)
                                      + "\n")
    ran = sum(1 for step in steps if step.status == DONE)
    case.record("prepared the case unattended",
                f"{ran} step(s) run, {len(result.failed)} failed, "
                f"{len(result.for_reader)} thing(s) waiting for a reader; "
                f"brief in {folder.name}", PREPARED_BY)
    say(1.0, "Ready")
    return result


def _relative(case, folder) -> str:
    try:
        return str(Path(folder).relative_to(case.root))
    except ValueError:
        return str(folder)


def _convert(case, files, all_as: str, mains, bad, should_stop):
    """Convert each of `files` the case does not hold yet."""
    from onset_hfo.case import bridges
    from onset_hfo.case.__main__ import _types

    if all_as not in ("seeg", "ecog") or mains not in (50.0, 60.0, 50, 60):
        raise ValueError("converting needs the electrode kind (seeg or ecog) and the "
                         "mains frequency (50 or 60): a file cannot be trusted to say "
                         "either")
    new, held, errors = [], [], []
    for path in files:
        try:
            checksum = bridges.sha256_of(bridges.source_files(path))
            if case.has_source(checksum) is not None:
                held.append(Path(path).name)
                continue
            info = bridges.inspect(path)
            report = bridges.convert(path, case, channel_types=_types(info, all_as),
                                     bad=list(bad), line_freq=float(mains),
                                     should_stop=should_stop)
            new.append(f"{Path(path).name} as run {report.run}")
        except InterruptedError:
            raise
        except Exception as error:      # noqa: BLE001 - one bad file does not stop the rest
            errors.append(f"{Path(path).name}: {error}")
    detail = "; ".join(filter(None, [
        f"converted {', '.join(new)}" if new else "",
        f"in the case already: {', '.join(held)}" if held else "",
        f"not converted: {'; '.join(errors)}" if errors else ""]))
    if errors:
        return FAILED, detail
    return (DONE if new else SKIPPED), detail


def latest_prep(case) -> PrepResult | None:
    """The case's most recent prep, read back from its folder."""
    folder = Path(case.derivatives) / "prep"
    runs = sorted(folder.glob("run-*")) if folder.exists() else []
    for run in reversed(runs):
        try:
            data = json.loads((run / "prep.json").read_text())
        except (OSError, ValueError):
            continue
        return PrepResult(
            case_id=str(data.get("case", case.case_id)), when=str(data.get("when", "")),
            folder=run, steps=[PrepStep(**{k: step.get(k, "") for k in
                                           ("key", "title", "status", "detail")})
                               for step in data.get("steps", [])],
            measured=list(data.get("measured", [])), held=list(data.get("held", [])),
            for_reader=list(data.get("for_reader", [])), rule=str(data.get("rule", "")),
            fingerprint=str(data.get("fingerprint", "")))
    return None
