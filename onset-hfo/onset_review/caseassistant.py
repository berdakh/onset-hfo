"""Questions about a whole case, answered from its results and checked by code.

The assistant (`onset_agent`) answers about one saved analysis of one window.
A case is several recordings, pooled segments, several seizures, a map, a set
of checks and a reader's findings, and the questions asked about it in a
meeting are about all of that at once: *which channels led overnight, did
that hold in every segment, was it the same contact in each seizure, what is
still unreviewed.* This module answers those, for one case, under the same
split the window assistant works by:

    The model decides what to look up and how to say it. The case's results
    decide what is true. A checker proves it, for every answer.

**It reads, and only reads.** Seven tools, each a read of what an analysis
already wrote (`TOOLS`). None runs a detector, changes a file, ticks a step
or writes a finding. Arguments are validated by the same strict dispatcher
(`onset_agent.tools.dispatch`), and no model text is ever evaluated.

**Refused before the model sees it.** A question about treatment, diagnosis
or where seizures start, or about another patient, is refused by
`onset_agent.guard.check_question`, with no model called.

**Briefed, not left to find its way.** The case's overview, both analyses'
summaries and the checks are fetched first and given to the model as tool
results, with whatever the wording asks for (a named channel, the agreement
with the marked zone, the findings). Most questions need nothing more.

**Every answer is checked, and a failed one is not shown.**

* every number must appear in a tool result (`guard.verify_answer`);
* nothing may say what should be done (the same), or speak of an onset zone
  or focus other than the contacts a clinician marked, in any word order;
* every channel named must be one this case's results hold -- a model that
  writes a plausible contact name the case has never recorded is caught here.

A failed answer is sent back once with what was wrong; if it fails again the
reply is a refusal that says why.

**What an answer rests on is listed by code, not by the model.** `sources`
are the files behind the tool results the answer was written from.

**With no model, it quotes.** The default backend is none: the answer is then
the analyses' own sentences for what the question is about, chosen by its
wording. That is less than a model does and never wrong in a new way, and it
is what the tests run on. A model is the one the desktop assistant is
configured for (`assistant_config.load_defaults`), or the one named on the
command line; nothing here downloads or starts one.

    python -m onset_hfo.case ask /data/cases/P017 "Did the leading channel hold in every segment?"

Qt-free.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from onset_agent import guard
from onset_agent.backends import AssistantMessage, Backend, Interrupted, ToolCall, extract_json_object
from onset_agent.tools import Tool, ToolError, dispatch, tool_schemas

__all__ = ["CaseAssistant", "CaseAnswer", "QuotingBackend", "TOOLS", "ABOUT", "backend_for",
           "known_names"]

MAX_STEPS = 5
MAX_CALLS_PER_TURN = 3
TOP = 8

#: The fixed reply to "what can you do", with no model called.
ABOUT = ("I answer questions about this one case from its saved results: the recordings, "
         "the pooled interictal analysis, the ictal onset analysis, how each finding holds "
         "up with part of the data left out, the agreement with a marked zone, what is "
         "still waiting for a reader, and the saved findings. Every number I give is checked "
         "against those results. I do not diagnose, say where seizures start, or say what "
         "should be done.")

_ZONE = re.compile(r"onset[- ]zone|\bsoz\b|epileptogenic|\bfocus\b|\bfoci\b|"
                   r"seizures? (?:start|begin|originate|arise)", re.IGNORECASE)
_MARKED = re.compile(r"\bmarked\b|\bmarks?\b|\bmarking\b", re.IGNORECASE)

#: Stage names and the like that look like contact names and are not.
_NOT_CHANNELS = {"N1", "N2", "N3", "R1", "W1", "V1", "V2", "V3"}


def _relative(case, path) -> str:
    try:
        return str(Path(path).relative_to(case.root))
    except ValueError:
        return str(path)


def _num(value, digits: int = 2):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if number != number else round(number, digits)


# -- the tools: each a read of what an analysis wrote --------------------------------------
def _overview(case) -> dict:
    from onset_review.casereport import readiness

    return {
        "case": case.case_id,
        "recordings": [{"run": r.run, "minutes": _num(float(r.duration_s) / 60.0, 1)}
                       for r in case.recordings],
        "steps_ticked_by_a_reader": [key for key in case.steps if case.step_done(key)],
        "marked_zone_contacts": list(case.zone("soz")),
        "a_report_still_waits_for": [f"{what}: {why}" for what, met, why in readiness(case)
                                     if not met],
        "source": "case.json"}


def _interictal(case, k: int = TOP) -> dict:
    from onset_hfo.case.segments import load_segments, seizure_caveat
    from onset_review.caseinterictal import latest_result

    result = latest_result(case)
    if result is None:
        return {"available": False, "statement": "No interictal analysis has been run."}
    _, rule, info = load_segments(case)
    rows = [{"channel": str(r.channel), "rate_per_min": _num(r.rate_per_min),
             "interval": [_num(r.rate_ci_low), _num(r.rate_ci_high)],
             "tied_with_the_busiest": bool(r.tied),
             "segments_tied": int(r.segments_tied), "segments_analysed": int(r.segments_analysed)}
            for r in result.table.head(int(k)).itertuples()]
    return {"available": True, "statement": result.statement(),
            "segments": int(result.n_segments), "minutes": _num(result.minutes, 1),
            "segment_rule": rule.describe() if rule is not None else "",
            "caveat": seizure_caveat(info), "channels": rows,
            "source": f"{_relative(case, result.folder)}/pooled.tsv"}


def _ictal(case, k: int = TOP) -> dict:
    from onset_review.caseictal import latest_ictal

    result = latest_ictal(case)
    if result is None:
        return {"available": False, "statement": "No ictal onset analysis has been run."}
    rows = [{"channel": str(r.channel), "median_index": _num(r.median_ei),
             "seizures_at_the_cutoff": int(r.seizures_high), "seizures": int(r.seizures)}
            for r in result.combined.head(int(k)).itertuples()]
    seizures = [{"seizure": str(r.seizure), "run": str(r.run), "status": str(r.status)}
                for r in result.seizures.itertuples()] if len(result.seizures) else []
    return {"available": True, "statement": result.statement(),
            "seizures_analysed": int(result.n_analysed), "seizures": seizures,
            "channels": rows, "source": f"{_relative(case, result.folder)}/combined.tsv"}


def _checks(case) -> dict:
    from onset_review import caseskeptic

    found = caseskeptic.checks(case)
    return {"checks": [{"finding": c.what, "outcome": c.outcome, "sentence": c.sentence,
                        "source": c.source} for c in found],
            "note": caseskeptic.NOTE if found else "No finding to check."}


def _channel(case, channel: str) -> dict:
    from onset_review.casemap import combined_table

    table = combined_table(case)
    wanted = str(channel).strip().upper()
    hit = table.loc[table["channel"].astype(str).str.upper() == wanted]
    if not len(hit):
        raise ToolError(f"no channel {channel!r} in this case's results; the analysed "
                        f"channels are: {', '.join(table['channel'].astype(str)[:40])}")
    row = hit.iloc[0]
    return {"channel": str(row["channel"]),
            "interictal_rate_per_min": _num(row["rate_per_min"]),
            "interictal_interval": [_num(row["rate_ci_low"]), _num(row["rate_ci_high"])],
            "tied_with_the_busiest": bool(row["tied"]),
            "segments_tied": _num(row["segments_tied"], 0),
            "segments_analysed": _num(row["segments_analysed"], 0),
            "ictal_median_index": _num(row["median_ei"]),
            "seizures_at_the_cutoff": _num(row["seizures_high"], 0),
            "seizures": _num(row["seizures"], 0),
            "placed_on_the_template": bool(row["placed"]), "structure": str(row["where"] or ""),
            "a_zone_is_marked": bool(case.zone("soz")),
            "in_the_marked_zone": bool(row["soz"]),
            "source": "the combined table of the Map step"}


def _agreement(case) -> dict:
    from onset_review.caseictal import latest_ictal
    from onset_review.casemap import agreement, combined_table, statement

    table = combined_table(case)
    if not len(table):
        return {"available": False, "statement": "No analysis has been run."}
    ictal = latest_ictal(case)
    found = agreement(table, ictal.consistent() if ictal else [])
    measures = {name: {"highest_channel": m["top"], "highest_in_the_marked_zone": m["top_in_soz"],
                       "auc_against_the_marked_zone": _num(m["auc"])}
                for name, m in found["measures"].items()}
    return {"available": True, "statement": statement(table, found),
            "channels": int(found["n_channels"]), "channels_in_the_marked_zone":
            int(found["n_soz"]), "measures": measures, "high_on_both": found["both"],
            "source": "the combined table of the Map step"}


def _findings(case) -> dict:
    from onset_review import casedraft

    record = casedraft.load(case)
    old = set(casedraft.stale(case, record))
    return {"saved": bool(record["lines"]), "saved_by": record.get("saved_by", ""),
            "lines": [{"text": e["text"],
                       "whose": (f"quoted from {e['source']}" if e.get("source")
                                 else f"written by {e.get('by') or 'the reader'}"),
                       "superseded": e["text"] in old} for e in record["lines"]],
            "source": _relative(case, casedraft.findings_path(case))}


def _obj(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or [],
            "additionalProperties": False}


_K = {"type": "integer", "minimum": 1, "maximum": 30, "description": "how many channels"}

TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("case_overview",
         "The case: its recordings and their length, which steps a reader has ticked, the "
         "contacts marked as onset zone, and what a report still waits for.",
         _obj({}), _overview),
    Tool("interictal_summary",
         "The pooled interictal analysis: its own statement, the segments and minutes, the "
         "segment rule and its caveat, and the busiest channels with rate, interval, "
         "whether tied with the busiest and in how many segments.",
         _obj({"k": _K}), _interictal),
    Tool("ictal_summary",
         "The ictal onset analysis: its own statement, each marked seizure and whether it "
         "was analysed, and the channels with the highest median index.",
         _obj({"k": _K}), _ictal),
    Tool("finding_checks",
         "How each finding holds up with each segment, recording or seizure left out in "
         "turn, the two halves in time, and one segment's share of the leader's events.",
         _obj({}), _checks),
    Tool("channel",
         "Everything the case holds about one channel: interictal rate and interval, ictal "
         "index, template structure, and whether it is in the marked zone.",
         _obj({"channel": {"type": "string",
                           "description": "channel name as analysed, e.g. 'AD1-AD2'"}},
              ["channel"]),
         _channel),
    Tool("zone_agreement",
         "How the interictal rate and the ictal index line up with the contacts the "
         "clinician marked, for this patient: an observation, not a validation.",
         _obj({}), _agreement),
    Tool("saved_findings",
         "The reader's saved findings, line by line, with whose each line is and whether "
         "the results have changed since it was quoted.",
         _obj({}), _findings),
]}


def known_names(case) -> set:
    """Every channel and contact name the case's results hold, upper-cased."""
    from onset_hfo.case.electrodes import contacts_of
    from onset_review.casemap import combined_table

    names = {str(c).upper() for c in combined_table(case)["channel"].astype(str)}
    for channel in list(names):
        names |= {str(c).upper() for c in contacts_of(channel)}
    names |= {str(c).upper() for c in case.zone("soz")}
    names.add(str(case.case_id).upper())        # "P017" has a contact's shape
    for rec in case.recordings:
        try:
            names |= {str(n).upper() for n in case.channels(rec)["name"]}
        except (OSError, KeyError, ValueError):
            continue
    return names


# -- which queries a question gets before the model is called ----------------------------
_AGREEMENT = re.compile(r"zone|agree|concord|both measure|line up|overlap", re.IGNORECASE)
_FINDINGS = re.compile(r"findings\b|written|wrote|draft|signed|sign-off", re.IGNORECASE)
_ICTAL = re.compile(r"seizure|ictal|onset", re.IGNORECASE)
_INTERICTAL = re.compile(r"interictal|hfo|ripple|rate|busiest|segment|sleep|overnight",
                         re.IGNORECASE)
_CHECKS = re.compile(r"hold|stable|robust|left out|leave|depend|every segment|each segment|"
                     r"each seizure|consistent|fragile|check", re.IGNORECASE)
_STATUS = re.compile(r"wait|review|ready|left to do|still|recording|how long|how many|step|"
                     r"tick|de-?ident", re.IGNORECASE)


def briefing(case, question: str, names: set) -> list[tuple[str, dict]]:
    """The queries run before the model is called: the base four, then
    whatever the wording asks for."""
    calls: list[tuple[str, dict]] = [("case_overview", {}), ("interictal_summary", {}),
                                     ("ictal_summary", {}), ("finding_checks", {})]
    named = [token.upper() for token in guard.CHANNEL_TOKEN.findall(question)]
    for name in dict.fromkeys(named):
        if name in names and "-" in name:
            calls.append(("channel", {"channel": name}))
    if _AGREEMENT.search(question):
        calls.append(("zone_agreement", {}))
    if _FINDINGS.search(question):
        calls.append(("saved_findings", {}))
    return calls[:9]


# -- with no model: the analyses' own sentences ------------------------------------------
class QuotingBackend(Backend):
    """No model. The answer is the statements of what the question is about,
    read out of the briefing's tool results, word for word."""

    name = "none (quotes the analyses)"
    is_language_model = False

    def chat(self, messages: list[dict], tools: list[dict]) -> AssistantMessage:
        question = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        results = {m["name"]: json.loads(m["content"]) for m in messages
                   if m["role"] == "tool"}
        wants = {"interictal_summary": bool(_INTERICTAL.search(question)),
                 "ictal_summary": bool(_ICTAL.search(question)),
                 "finding_checks": bool(_CHECKS.search(question)),
                 "zone_agreement": "zone_agreement" in results,
                 "saved_findings": "saved_findings" in results,
                 "case_overview": bool(_STATUS.search(question)),
                 "channel": "channel" in results}
        if not any(wants.values()):
            wants.update(interictal_summary=True, ictal_summary=True, finding_checks=True)
        parts: list[str] = []
        for name, wanted in wants.items():
            payload = results.get(name)
            if not wanted or not payload or "error" in payload:
                continue
            if name == "case_overview":
                minutes = sum(r["minutes"] or 0 for r in payload["recordings"])
                parts.append(f"{len(payload['recordings'])} recording(s), {minutes:g} minutes "
                             "in all.")
                waits = payload["a_report_still_waits_for"]
                parts.append("A report still waits for: " + "; ".join(waits) + "."
                             if waits else "Nothing a report still waits for.")
            elif name == "finding_checks":
                parts += [f"{c['finding']}, {c['outcome']}: {c['sentence']}"
                          for c in payload["checks"]] or [payload["note"]]
            elif name == "saved_findings":
                parts += ([f"{line['text']} [{line['whose']}]" for line in payload["lines"]]
                          or ["No findings are saved."])
            elif name == "channel":
                parts.append(_channel_sentence(payload))
            else:
                parts.append(payload["statement"])
                if payload.get("caveat"):
                    parts.append(payload["caveat"])
        return AssistantMessage(content=json.dumps({"answer": " ".join(parts)}))


def _channel_sentence(row: dict) -> str:
    parts = []
    if row["interictal_rate_per_min"] is not None:
        low, high = row["interictal_interval"]
        parts.append(f"interictal rate {row['interictal_rate_per_min']:g}/min (interval "
                     f"{low:g}–{high:g})"
                     + (", tied with the busiest" if row["tied_with_the_busiest"] else ""))
    if row["ictal_median_index"] is not None:
        parts.append(f"ictal median index {row['ictal_median_index']:g}")
    if row["a_zone_is_marked"]:
        parts.append("in the marked zone" if row["in_the_marked_zone"]
                     else "not in the marked zone")
    else:
        parts.append("no zone is marked to compare it with")
    return f"{row['channel']}: " + "; ".join(parts) + "."


SYSTEM = """You answer questions about one epilepsy monitoring case, {case}, for the clinical \
team reviewing it. You are given the results of read-only queries over the case's saved \
analyses. Rules:
- State only what those results say. Every number you write must appear in them.
- Name only channels that appear in them.
- Report measurements. Never say what should be done, never diagnose, and never say where \
seizures start or name an onset zone; "the contacts the clinician marked" is the only zone.
- When a check says a finding did not hold or could not be checked, say so.
- Two to five sentences, plain words.
Reply with exactly {{"answer": "..."}} or, if the results cannot answer it, \
{{"refusal": "..."}}.{tools}"""

_TOOLS_NOTE = (" If you need more, call one of: {names}. Otherwise answer from what you have.")


@dataclass
class CaseAnswer:
    question: str
    text: str = ""
    refused: bool = False
    reason: str = ""
    #: The files behind the tool results the answer was written from.
    sources: list = field(default_factory=list)
    #: Every query, model message and check, in order.
    trace: list = field(default_factory=list)
    verified: bool = False

    @property
    def tools_called(self) -> list:
        return [entry["tool"] for entry in self.trace if entry.get("type") == "tool"]

    def as_dict(self) -> dict:
        return {"question": self.question, "answer": self.text, "refused": self.refused,
                "reason": self.reason, "sources": self.sources, "verified": self.verified,
                "tools": self.tools_called}


class CaseAssistant:
    """An evidence-only assistant over one case."""

    def __init__(self, case, backend: Backend | None = None, max_steps: int = MAX_STEPS,
                 max_retries: int = 1):
        self.case = case
        self.backend = backend or QuotingBackend()
        self.max_steps = max_steps
        self.max_retries = max_retries

    def ask(self, question: str, should_stop=None, on_event=None,
            history: list[tuple[str, str]] | None = None) -> CaseAnswer:
        """Answer one question, or refuse and say why."""
        question = " ".join(str(question or "").split())
        answer = CaseAnswer(question)

        def note(entry: dict) -> None:
            answer.trace.append(entry)
            if on_event is not None:
                on_event(entry)

        def refuse(reason: str, text: str = "") -> CaseAnswer:
            answer.refused, answer.reason = True, reason
            answer.text = text or reason
            note({"type": "refused", "reason": reason})
            return answer

        if not question:
            return refuse("no question was asked")
        if guard.about_the_assistant(question):
            answer.text, answer.verified = ABOUT, True
            note({"type": "about"})
            return answer
        scope = guard.check_question(question, self.case.case_id)
        if not scope.ok:
            note({"type": "scope", "ok": False})
            return refuse("outside what this assistant answers", scope.reason)

        names = known_names(self.case)
        numbers: set[float] = set()
        sources: list[str] = []
        messages: list[dict] = [{"role": "system", "content": ""}]

        def run_calls(calls: list[ToolCall], briefed: bool) -> None:
            messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                for c in calls]})
            for call in calls:
                try:
                    payload, ok = dispatch(self.case, call.name, call.arguments, TOOLS), True
                except ToolError as error:
                    payload, ok = {"error": str(error)}, False
                except Exception as error:      # noqa: BLE001 - a read that fails is reported
                    payload, ok = {"error": f"{type(error).__name__}: {error}"}, False
                note({"type": "tool", "tool": call.name, "arguments": call.arguments,
                      "ok": ok, "briefing": briefed})
                if ok:
                    numbers.update(guard.collect_numbers(payload))
                    for source in _sources(payload):
                        if source not in sources:
                            sources.append(source)
                messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name,
                                 "content": json.dumps(payload, default=str)})

        base = briefing(self.case, question, names)
        run_calls([ToolCall(name, args, id=f"brief-{i + 1}")
                   for i, (name, args) in enumerate(base)], briefed=True)
        for past_question, past_answer in list(history or [])[-4:]:
            messages.append({"role": "user", "content": str(past_question)})
            messages.append({"role": "assistant", "content": str(past_answer)})
        messages.append({"role": "user", "content": question})

        retries = 0
        for step in range(self.max_steps):
            if should_stop is not None and should_stop():
                return refuse("stopped before an answer was written")
            offer = step > 0 and self.backend.is_language_model
            messages[0]["content"] = SYSTEM.format(
                case=self.case.case_id,
                tools=_TOOLS_NOTE.format(names=", ".join(TOOLS)) if offer else "")
            try:
                message = self.backend.chat(messages, tool_schemas(TOOLS) if offer else [])
            except Interrupted:
                return refuse("stopped before an answer was written")
            if message.tool_calls:
                calls = message.tool_calls[:MAX_CALLS_PER_TURN]
                note({"type": "model", "step": step, "asked_for": [c.name for c in calls]})
                run_calls(calls, briefed=False)
                continue
            content = message.content or ""
            parsed = extract_json_object(content, prefer=("answer", "refusal"))
            if parsed is None:
                parsed = {"answer": content.strip()}
            said_no = str(parsed.get("refusal") or "").strip()
            text = str(parsed.get("answer") or "").strip()
            if said_no and not text:
                return refuse("the results do not answer this", said_no)
            problems = self.check(text, numbers, names) if text else \
                ["the reply was empty"]
            note({"type": "check", "step": step, "ok": not problems, "problems": problems})
            if not problems:
                answer.text, answer.sources, answer.verified = text, sources, True
                return answer
            if retries >= self.max_retries:
                return refuse("the answer did not pass its checks: " + "; ".join(problems[:4]),
                              "I could not give an answer that the case's results support. "
                              + _sentence("; ".join(problems[:4])))
            retries += 1
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content":
                             "That answer was not supported: " + "; ".join(problems[:4])
                             + '. Answer again from the results only, as {"answer": "..."}.'})
        return refuse("no answer within the allowed steps")

    @staticmethod
    def check(text: str, numbers: set, names: set) -> list[str]:
        """What `text` says that the case's results do not support."""
        problems = list(guard.verify_answer(text, [], set(), numbers).problems)
        # The only zone a case holds is the one a clinician marked. A sentence
        # that speaks of an onset zone, a focus or an epileptogenic zone
        # without saying it is the marked one is the model naming one, in
        # whatever word order ("the onset zone is LA1-LA2" passes the window
        # assistant's pattern, which looks for "LA1-LA2 is the ...").
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            if _ZONE.search(sentence) and not _MARKED.search(sentence):
                problems.append("the answer speaks of an onset zone or focus that is not "
                                "the one the clinician marked; a measurement is not a "
                                "localisation")
                break
        for token in dict.fromkeys(guard.CHANNEL_TOKEN.findall(text)):
            name = token.upper()
            if name in names or name in _NOT_CHANNELS:
                continue
            # Run, segment and seizure labels, and report versions, are not
            # contacts: "sz-01" does not match the pattern, "run01" would.
            if re.fullmatch(r"(?:RUN|SEG|SZ|SES)\d+", name):
                continue
            problems.append(f"{token} is not a channel in this case's results")
        return problems


def _sentence(text: str) -> str:
    """`text` with its first letter raised and a full stop; `str.capitalize`
    would lower every channel name in it."""
    text = text.strip()
    return (text[:1].upper() + text[1:]).rstrip(".") + "." if text else ""


def _sources(payload) -> list[str]:
    found = []
    if isinstance(payload, dict):
        if isinstance(payload.get("source"), str) and payload["source"]:
            found.append(payload["source"])
        for value in payload.values():
            found += _sources(value)
    elif isinstance(payload, list):
        for value in payload:
            found += _sources(value)
    return found


def backend_for(kind: str = "", model: str = "", base_url: str = "") -> Backend:
    """The backend to answer with: the one named, else the one the desktop
    assistant is configured for, else none (the analyses are quoted)."""
    from onset_agent.backends import make_backend

    if not kind:
        from onset_review.assistant_config import load_defaults

        found = load_defaults()
        kind, model, base_url = found.kind, model or found.model, base_url or found.base_url
    if kind in ("", "none", "scripted"):
        return QuotingBackend()
    return make_backend(kind, model=model or None, base_url=base_url or None)
