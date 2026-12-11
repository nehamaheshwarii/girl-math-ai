"""Extractive synthesis of user research notes — no LLM, no key.

Everything here is extracted, not generated: every theme, pain quote,
and opportunity points at the sentence and segment it came from. That
is deliberate. A synthesiser that invents what users said is worse
than useless, and an extractive v1 makes the output testable end to
end (see tests/) before any LLM summary mode is added on top, with
the same citation contract Projects 01 and 02 use.

Rules baked into the code:
- A theme appears only if a note actually matches its keywords, with
  a count and an example citation each — same discipline as Project
  02's Q&A themes. "Accessibility" is in the map on purpose: the
  sample never mentions it, so it must never appear in the report.
- Pain and opportunity evidence is matched at sentence level, and a
  sentence only counts as evidence for a theme if it contains one of
  that theme's keywords *and* a pain/ask word. That stops a wish
  about bulk approvals (a Feature request) being quoted as evidence
  about Onboarding just because it sits in the same interview.
- An opportunity is one line per theme, grounded in the evidence:
  a verbatim ask if users stated one, a pain signal if they only
  reported pain, and an explicit "no opportunity stated" if the
  evidence supports neither. No invented recommendations, ever.

Output shape (from analyze()):
  counts        — notes / interviews / tickets
  participants  — people in order of first appearance
  themes        — per theme: segment count, interview coverage
                  ("6 of 8 interviews"), example citation + sentence
  pain          — per theme: up to 3 pain quotes, each cited
  opportunities — per theme: ask / pain-only / none, with the
                  grounding sentence and its citation
"""
from __future__ import annotations

import re

from .parse import Segment

# Curated theme map: keyword groups a PM doing discovery would
# actually look for. Keywords are matched as substrings on lowercased
# text, like Project 02's themes — simple, explainable, and good
# enough for keyword-dense notes. A segment counts once per theme,
# even if it hits several keywords.
THEMES: dict[str, tuple[str, ...]] = {
    "Onboarding": ("onboard", "sign up", "signup", "set up", "setup",
                   "getting started", "invite", "tutorial", "first week",
                   "new hires", "were live in", "department live"),
    "Pricing": ("price", "pricing", "per-seat", "per-user", "seat",
                "expensive", "billing", "annual plan",
                "charged", "cheque"),
    "Performance": ("slow", "lag", "loading", "crash", "freeze",
                    "timeout", "fast enough", "speed"),
    "Integrations": ("integrat", "sync", "quickbooks", "slack",
                     "export", "import", "connect", "api"),
    "Reporting": ("report", "dashboard", "analytics", "insight",
                  "cost centre", "by department", "spend by"),
    "Support": ("support", "ticket", "reply", "response", "chat team",
                "help articles", "help", "chase"),
    "Feature requests": ("wish", "would love", "feature", "add a way",
                         "need", "should let", "recurring",
                         "please add"),
    "Trust & security": ("security", "secure", "permission", "access",
                         "sso", "audit", "data is stored", "who can see"),
    "Mobile": ("mobile", "phone", "ios", "android", "warehouse floor"),
    # Deliberately unmatched by the sample: the report must not
    # invent a theme nobody mentioned.
    "Accessibility": ("accessibility", "screen reader",
                      "keyboard navigation", "contrast", "voiceover"),
}

# Frustration / wish language. "wish" is both: wanting something
# better is itself a pain signal, and it is also the ask.
PAIN_WORDS = ("frustrat", "annoy", "confus", "difficult", "hard to",
              "can't", "cannot", "wish", "painful", "struggle",
              "gave up", "waste", "broken", "hate", "slow",
              "embarrass", "rough", "disappear", "stuck", "fail",
              "crash", "worry")
ASK_WORDS = ("wish", "would love", "would be great", "need a way",
             "add a way", "please add", "should let", "recurring",
             "need")

MAX_PAIN_QUOTES_PER_THEME = 3

SENTENCE_RE = re.compile(r"(?<![A-Z][.!?])(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def _sentences(text: str) -> list[str]:
    bounds = [0]
    for m in SENTENCE_RE.finditer(text):
        bounds.append(m.end())
    bounds.append(len(text))
    return [text[a:b].strip() for a, b in zip(bounds, bounds[1:])
            if text[a:b].strip()]


def _contains(text: str, words: tuple[str, ...]) -> bool:
    """True if *text* contains any of *words*, matched at a word
    boundary. Plain substring matching lies here: "rough" matches
    "through" ("walked me through it"), and "fast" matches "adds up
    fast" — both would attribute evidence to the wrong theme. A word
    boundary at the start keeps stems working ("frustrat" still
    matches "frustrated") while "through" stops matching "rough".

    Deliberately dropped from the theme map for the same reason:
    bare "cost" in Pricing matches "cost centre", which is a
    reporting phrase — it once made a reporting ask ("I need a
    monthly report by cost centre") surface as a Pricing
    opportunity. "missing" in Feature requests matches "missing
    receipts", which is absent data, not a missing feature.
    """
    lowered = text.lower()
    return any(re.search(r"\b" + re.escape(w), lowered) for w in words)


def _theme_sentences(segment: Segment,
                     keywords: tuple[str, ...]) -> list[str]:
    """Sentences in *segment* that mention this theme."""
    return [s for s in _sentences(segment.text) if _contains(s, keywords)]


def search_segments(segments: list[Segment], term: str) -> list[Segment]:
    """Every segment whose text contains *term* (case-insensitive)."""
    lowered = term.lower()
    return [s for s in segments if lowered in s.text.lower()]


def analyze(segments: list[Segment]) -> dict:
    interviews = [s for s in segments if s.kind == "Interview"]
    tickets = [s for s in segments if s.kind == "Ticket"]

    participants: list[str] = []
    for segment in segments:
        label = segment.person
        if segment.detail:
            label = f"{segment.person} — {segment.detail}"
        if label not in participants:
            participants.append(label)

    themes: list[dict] = []
    pain: list[dict] = []
    opportunities: list[dict] = []

    for name, keywords in THEMES.items():
        matching = [s for s in segments if _contains(s.text, keywords)]
        if not matching:
            continue
        interview_matching = [s for s in matching if s.kind == "Interview"]
        example_segment = matching[0]
        example_sentences = _theme_sentences(example_segment, keywords)
        themes.append({
            "theme": name,
            "count": len(matching),
            "interview_count": len(interview_matching),
            "interview_total": len(interviews),
            "ticket_count": len(matching) - len(interview_matching),
            "example_citation": example_segment.citation(),
            "example_speaker": example_segment.person,
            "example_sentence": example_sentences[0]
            if example_sentences else example_segment.text[:200],
        })

        # Pain quotes: sentences that mention the theme *and* carry
        # frustration language, in note order, capped at three.
        quotes: list[dict] = []
        for segment in matching:
            for sentence in _theme_sentences(segment, keywords):
                if _contains(sentence, PAIN_WORDS):
                    quotes.append({"text": sentence,
                                   "citation": segment.citation()})
                    if len(quotes) >= MAX_PAIN_QUOTES_PER_THEME:
                        break
            if len(quotes) >= MAX_PAIN_QUOTES_PER_THEME:
                break
        if quotes:
            pain.append({"theme": name, "quotes": quotes})

        # Opportunity: one extractive line per theme. A verbatim ask
        # beats a pain signal; a pain signal beats inventing one.
        ask_sentence: dict | None = None
        pain_sentence: dict | None = None
        for segment in matching:
            for sentence in _theme_sentences(segment, keywords):
                if ask_sentence is None and _contains(sentence, ASK_WORDS):
                    ask_sentence = {"text": sentence,
                                    "citation": segment.citation()}
                if pain_sentence is None and _contains(sentence, PAIN_WORDS):
                    pain_sentence = {"text": sentence,
                                     "citation": segment.citation()}
            if ask_sentence is not None and pain_sentence is not None:
                break
        if ask_sentence is not None:
            opportunities.append({
                "theme": name, "type": "ask",
                "text": f"Users asked for: \u201c{ask_sentence['text']}\u201d",
                "citation": ask_sentence["citation"]})
        elif pain_sentence is not None:
            opportunities.append({
                "theme": name, "type": "pain-only",
                "text": (f"Pain reported, no ask stated: "
                         f"\u201c{pain_sentence['text']}\u201d — "
                         f"follow up to scope the fix."),
                "citation": pain_sentence["citation"]})
        else:
            opportunities.append({
                "theme": name, "type": "none",
                "text": ("Mentioned, but no pain or ask in the evidence "
                         "— no opportunity stated."),
                "citation": matching[0].citation()})

    themes.sort(key=lambda t: (-t["count"], t["theme"]))

    return {
        "counts": {"notes": len(segments),
                   "interviews": len(interviews),
                   "tickets": len(tickets)},
        "participants": participants,
        "themes": themes,
        "pain": pain,
        "opportunities": opportunities,
    }
