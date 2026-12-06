"""Cases from the terminal: make one, convert files into it, list it.

    python -m onset_hfo.case new  /data/cases/P017 P017
    python -m onset_hfo.case convert /data/cases/P017 night1.edf night2.edf --all-as seeg --mains 50
    python -m onset_hfo.case list /data/cases/P017
    python -m onset_hfo.case prep /data/cases/P017
    python -m onset_hfo.case draft /data/cases/P017
    python -m onset_hfo.case check /data/cases/P017
    python -m onset_hfo.case ask /data/cases/P017 "Did the leading channel hold in every segment?"

`prep` runs every step that needs no judgement (overview, segments by the
case's rule, the interictal and ictal analyses), ticks none of them, and
writes a brief of what ran and what waits for a reader
(`onset_review.caseprep`). It does nothing when no input has changed since
the last one, so it can be scheduled nightly.

`convert` types every channel the file calls EEG, SEEG or ECoG as `--all-as`
(names like ECG*, EMG*, EOG*, DC*, TRIG* keep the batch rule's types), the
way the window's one-click button does. Check one file in the window first.
"""

from __future__ import annotations

import argparse
import sys

from onset_hfo.case import bridges
from onset_hfo.case.model import Case


def _types(info: dict, all_as: str) -> dict:
    import fnmatch

    exceptions = (("ECG*", "ecg"), ("EKG*", "ecg"), ("EMG*", "emg"), ("EOG*", "eog"),
                  ("DC*", "misc"), ("TRIG*", "stim"), ("STI*", "stim"))
    out = {}
    for row in info["channels"].itertuples():
        kind = all_as if row.declared in ("eeg", "seeg", "ecog") else row.declared
        for pattern, other in exceptions:
            if fnmatch.fnmatch(str(row.name).upper(), pattern):
                kind = other
                break
        out[str(row.name)] = kind
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m onset_hfo.case")
    sub = parser.add_subparsers(dest="command", required=True)
    new = sub.add_parser("new", help="make an empty case")
    new.add_argument("folder")
    new.add_argument("pseudonym")
    conv = sub.add_parser("convert", help="convert clinical files into a case")
    conv.add_argument("folder")
    conv.add_argument("files", nargs="+")
    conv.add_argument("--all-as", choices=("seeg", "ecog"), required=True)
    conv.add_argument("--mains", type=float, choices=(50.0, 60.0), required=True)
    conv.add_argument("--bad", default="", help="comma-separated contacts known bad")
    listing = sub.add_parser("list", help="what a case holds")
    listing.add_argument("folder")
    prep = sub.add_parser("prep", help="run the steps that need no judgement, unattended, "
                                       "and write a brief of what waits for a reader")
    prep.add_argument("folder")
    prep.add_argument("--files", nargs="*", default=[],
                      help="clinical files to convert first (needs --all-as and --mains)")
    prep.add_argument("--all-as", choices=("seeg", "ecog"), default="")
    prep.add_argument("--mains", type=float, choices=(50.0, 60.0), default=None)
    prep.add_argument("--bad", default="", help="comma-separated contacts known bad")
    prep.add_argument("--any-stage-if-unscored", action="store_true",
                      help="with no sleep scored, take segments from any time (the "
                           "brief says so) rather than wait for sleep to be marked")
    prep.add_argument("--skip-ictal", action="store_true")
    asking = sub.add_parser("ask", help="ask a question about the case; the answer is "
                                        "checked against its results before it is shown")
    asking.add_argument("folder")
    asking.add_argument("question", nargs="?", default="")
    asking.add_argument("--chat", action="store_true", help="keep asking, one line each")
    asking.add_argument("--backend", default="",
                        choices=["", "none", "ollama", "openai_compat", "transformers"],
                        help="the model to answer with; by default the one the desktop "
                             "assistant is configured for, else none (the analyses' own "
                             "sentences are quoted)")
    asking.add_argument("--model", default="")
    asking.add_argument("--base-url", default="")
    asking.add_argument("--trace", action="store_true", help="show every query and check")
    checking = sub.add_parser("check", help="how the findings hold up with each segment, "
                                            "recording or seizure left out in turn")
    checking.add_argument("folder")
    drafting = sub.add_parser("draft", help="print the findings as they would be drafted "
                                            "from the results, each line with its source")
    drafting.add_argument("folder")
    drafting.add_argument("--save-as", default="", metavar="NAME",
                          help="save the draft as the case's findings under this name")
    prep.add_argument("--force", action="store_true",
                      help="run even when nothing has changed since the last prep")
    args = parser.parse_args(argv)

    if args.command == "new":
        case = Case.create(args.folder, args.pseudonym)
        print(f"case {case.case_id} at {case.root}")
        return 0
    case = Case.open(args.folder)
    if args.command == "prep":
        return _prep(case, args)
    if args.command == "ask":
        return _ask(case, args)
    if args.command == "check":
        from onset_review import caseskeptic

        found = caseskeptic.checks(case)
        for check in found:
            print(f"{check.what}, {check.outcome}: {check.sentence}\n    [{check.source}]")
        print(caseskeptic.NOTE if found else "No finding to check: run an analysis first.")
        return 0
    if args.command == "draft":
        from onset_review import casedraft

        lines = casedraft.draft(case)
        for entry in lines:
            print(f"{entry['text']}\n    [{entry['source']}]")
        if args.save_as:
            casedraft.save(case, "\n".join(entry["text"] for entry in lines), args.save_as)
            print(f"saved as the findings of case {case.case_id}, by {args.save_as}")
        return 0
    if args.command == "list":
        print(f"case {case.case_id}: {len(case.recordings)} recording(s)")
        for rec in case.recordings:
            print(f"  run {rec.run}: {rec.source_name} ({rec.source_format}), "
                  f"{rec.n_channels} ch, {rec.sfreq:g} Hz, {rec.duration_s / 3600:.2f} h")
        done = [k for k, v in case.steps.items() if v.get("done")]
        print(f"  steps done: {', '.join(done) or 'none'}")
        return 0
    failed = 0
    bad = [b.strip() for b in args.bad.split(",") if b.strip()]
    for path in args.files:
        try:
            info = bridges.inspect(path)
            report = bridges.convert(path, case, channel_types=_types(info, args.all_as),
                                     bad=bad, line_freq=args.mains)
            print(f"{path}: run {report.run}, {report.n_channels} ch at {report.sfreq:g} Hz, "
                  f"{report.duration_s / 3600:.2f} h; left out: "
                  f"{', '.join(report.left_out) or 'nothing identifying'}")
            for warning in report.warnings:
                print(f"  warning: {warning}")
        except Exception as error:      # noqa: BLE001 - one bad file does not stop the rest
            failed += 1
            print(f"{path}: not converted: {error}", file=sys.stderr)
    return 1 if failed else 0


def _ask(case, args) -> int:
    from onset_review.caseassistant import CaseAssistant, backend_for

    backend = backend_for(args.backend, args.model, args.base_url)
    assistant = CaseAssistant(case, backend)
    print(f"case {case.case_id} · answering with: {backend.describe()}", file=sys.stderr)
    history: list[tuple[str, str]] = []

    def one(question: str) -> int:
        answer = assistant.ask(question, history=history)
        print(("[refused] " if answer.refused else "") + answer.text)
        if answer.sources:
            print("  from: " + "; ".join(answer.sources))
        if args.trace:
            for entry in answer.trace:
                print(f"  {entry}")
        if not answer.refused:
            history.append((question, answer.text))
        return 1 if answer.refused else 0

    if args.chat:
        for line in sys.stdin:
            if line.strip():
                one(line)
        return 0
    if not args.question:
        print("give a question, or --chat", file=sys.stderr)
        return 2
    return one(args.question)


def _prep(case, args) -> int:
    from onset_review.caseprep import prepare_case

    if args.files and (not args.all_as or args.mains is None):
        print("--files needs --all-as and --mains", file=sys.stderr)
        return 2
    result = prepare_case(
        case, files=args.files, all_as=args.all_as, mains=args.mains,
        bad=[b.strip() for b in args.bad.split(",") if b.strip()],
        any_stage_if_unscored=args.any_stage_if_unscored, with_ictal=not args.skip_ictal,
        force=args.force,
        progress=lambda fraction, message: print(f"  {fraction:4.0%}  {message}",
                                                 file=sys.stderr))
    if result.unchanged:
        print(f"case {case.case_id}: nothing has changed since the prep of {result.when}; "
              f"its brief is {result.folder / 'brief.md'}")
    else:
        print(f"case {case.case_id}: brief written to {result.folder / 'brief.md'}")
    for step in result.steps:
        print(f"  {step.status:8s} {step.title}: {step.detail}")
    print(f"  {len(result.for_reader)} thing(s) waiting for a reader")
    return 1 if result.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
