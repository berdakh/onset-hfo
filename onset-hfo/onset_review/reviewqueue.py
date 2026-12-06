"""Which events to judge next, and when judging more cannot change the answer.

A reader going through four hundred events in time order, or channel by
channel from the busiest down, judges every one of them before the question
they came with is answered: *which channel has the most real events?* Most of
those verdicts cannot change that answer. Once the busiest channel has
thirty-one confirmed events, a channel with thirty detections in all cannot
overtake it whatever a reader says about them, and its events need not be
read for that question at all.

This module does the arithmetic that says so, and nothing cleverer.

**Bounds, not estimates.** For each channel, the events a reader has
confirmed are a floor on its confirmed count, and the floor plus the events
nobody has judged is a ceiling. No verdict still to come can take a channel
outside those two numbers. A channel *could still lead* when its ceiling
reaches the highest floor among the others; the question is *settled* when
exactly one channel could. There is no model of the reader here, no
confidence level and no assumption that the unjudged events resemble the
judged ones -- which is exactly the assumption a careful reader would refuse.
What it costs is that it is conservative: it never says settled a verdict
early, and it sometimes says it a few verdicts late.

**Counts, not rates.** Every channel in one window was recorded for the same
minutes, so the order by confirmed count is the order by confirmed rate. A
confirmed *rate* is still offered only for a channel judged in full
(`Adjudication.progress`); nothing here changes that, and a channel can be
settled as the leader while its own rate is still "31 of 50".

**Unsure is not confirmed.** An event marked unsure is judged: it is in
neither the confirmed nor the rejected count, exactly as the report treats
it, and it is not offered again. A reader who clears it puts it back.

**What it orders.** `channel_order` puts the channels that could still lead
first, the one that could reach highest first of all, because every verdict
on it either raises the floor the others must beat or lowers the ceiling it
is holding over them. The channel a reader is in the middle of stays first
while it could still lead, so the list does not jump between two channels on
alternate key presses. Channels that can no longer lead keep the ranking's
order, after the rest.

It answers one question, the busiest channel, because that is the one the
headline states. It says nothing about where to operate, and a settled order
of counts is not a localisation.

Qt-free; `panels.EventsPanel` and `reviewmode` are what show it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = ["ChannelStanding", "Standing", "standing", "channel_order", "CONFIRMED",
           "REJECTED", "UNSURE"]

CONFIRMED, REJECTED, UNSURE = "agree", "disagree", "unsure"


@dataclass(frozen=True)
class ChannelStanding:
    """One channel's events, by what a reader has said of them."""

    channel: str
    total: int
    confirmed: int
    rejected: int
    unsure: int

    @property
    def left(self) -> int:
        """Events nobody has judged."""
        return self.total - self.confirmed - self.rejected - self.unsure

    @property
    def floor(self) -> int:
        """Confirmed events it has whatever is said of the rest."""
        return self.confirmed

    @property
    def ceiling(self) -> int:
        """Confirmed events it would have were every unjudged one real."""
        return self.confirmed + self.left


@dataclass
class Standing:
    """Where the reading stands on the question of the busiest channel."""

    #: Every channel with an event in the list, in the ranking's order.
    channels: list = field(default_factory=list)

    def _others_floor(self, channel: str) -> int:
        return max((c.floor for c in self.channels if c.channel != channel), default=0)

    @property
    def contenders(self) -> list:
        """The channels that could still have the most confirmed events,
        alone or jointly, the one that could reach highest first."""
        able = [c for c in self.channels
                if c.ceiling > 0 and c.ceiling >= self._others_floor(c.channel)]
        return sorted(able, key=lambda c: -c.ceiling)      # stable: ties keep the ranking

    @property
    def left(self) -> int:
        """Unjudged events in the whole list."""
        return sum(c.left for c in self.channels)

    @property
    def left_to_settle(self) -> int:
        """Unjudged events on the channels that could still lead: the most
        that could have to be read before the question is answered."""
        return sum(c.left for c in self.contenders)

    @property
    def settled(self) -> bool:
        """No verdict still to be given can change which channel leads.

        Either one channel's floor is above every other's ceiling, or the
        channels that could lead are judged in full and finished level. A
        list with nothing confirmed is never settled: a lead of nought is
        not a lead.
        """
        able = self.contenders
        if not able or max(c.floor for c in able) == 0:
            return False
        return len(able) == 1 or self.left_to_settle == 0

    @property
    def leaders(self) -> tuple:
        """The leading channel once settled (several when they finished
        level); () before that."""
        return tuple(c.channel for c in self.contenders) if self.settled else ()

    def sentence(self) -> str:
        """Where the reading stands, in one sentence of counts."""
        if not self.channels:
            return "No event in the list."
        able = self.contenders
        if not able:
            return "Every event in the list is judged and none is confirmed."
        names = ", ".join(c.channel for c in able[:4]) + (
            f" and {len(able) - 4} more" if len(able) > 4 else "")
        if self.settled and len(able) == 1:
            lead = able[0]
            rest = max((c.ceiling for c in self.channels if c.channel != lead.channel),
                       default=0)
            tail = (f"; the {self.left} unjudged event(s) cannot change that"
                    if self.left else "")
            return (f"Settled: {lead.channel} has the most confirmed events "
                    f"({lead.floor} confirmed; no other channel can reach more than "
                    f"{rest}){tail}.")
        if self.settled:
            tail = (f" The {self.left} unjudged event(s) elsewhere cannot change that."
                    if self.left else "")
            return (f"Settled level: {names} each have {able[0].floor} confirmed "
                    f"events, and every event on them is judged.{tail}")
        if max(c.floor for c in able) == 0:
            return (f"No event is confirmed yet: {self.left} unjudged event(s) on "
                    f"{len(able)} channel(s).")
        aside = self.left - self.left_to_settle
        text = (f"{len(able)} channels could still have the most confirmed events "
                f"({names}), with {self.left_to_settle} unjudged event(s) on them.")
        if aside:
            text += f" The other {aside} unjudged event(s) cannot change which leads."
        return text


def standing(events, verdict_of, ranking=()) -> Standing:
    """The standing of `events` (a frame with `channel` and `key` columns,
    the list as it is filtered) under `verdict_of(key)`.

    `ranking` is the channels in the ranking's order; channels it does not
    name follow, by name.
    """
    tally: dict[str, list] = {}
    if events is not None and len(events):
        for channel, key in zip(events["channel"], events["key"], strict=True):
            counts = tally.setdefault(str(channel), [0, 0, 0, 0])
            counts[0] += 1
            verdict = verdict_of(str(key))
            if verdict == CONFIRMED:
                counts[1] += 1
            elif verdict == REJECTED:
                counts[2] += 1
            elif verdict:
                counts[3] += 1      # unsure, or any verdict that is not a confirmation
    place = {name: index for index, name in enumerate(ranking)}
    names = sorted(tally, key=lambda name: (place.get(name, len(place)), name))
    return Standing([ChannelStanding(name, *tally[name]) for name in names])


def channel_order(state: Standing, current: str = "") -> list:
    """The channels in the order to read them: those that could still lead,
    highest ceiling first, then the rest in the ranking's order.

    `current`, the channel being read, stays first while it could still lead
    and still has an unjudged event.
    """
    able = [c.channel for c in state.contenders]
    here = next((c for c in state.contenders if c.channel == current and c.left), None)
    if here is not None:
        able.remove(here.channel)
        able.insert(0, here.channel)
    chosen = set(able)
    return able + [c.channel for c in state.channels if c.channel not in chosen]
