# 03 · User Research Synthesizer

Paste interview notes and support tickets and get a structured
synthesis: themes with verbatim counts, pain quotes, and one grounded
opportunity per theme — every item cited to the note it came from,
or it isn't in the report.

## The problem
Discovery produces a pile of messy notes — half-sentences, typos,
contradictions, a ticket thread that disagrees with an interview.
The signal is in there (which friction shows up in 6 of 8 interviews,
what users actually asked for), but a PM re-reading 40 pages finds the
loudest quote, not the most repeated theme. And a chatbot summary of
research sounds confident, cites nothing, and quietly invents the
recommendation you wanted to hear.

**Target user:** a PM doing discovery who needs verifiable signal
from a pile of notes, fast — before deciding what to build next.

## What it does
1. Get notes three ways: **paste them**, upload a `.txt`/`.md` file,
   or try the sample notes.
2. Notes are parsed into segments — one per interview or ticket —
   keeping the person, role/company, and date, with offsets for
   citations like `[Interview 3 · Dana Kim]`.
3. The report is **extracted, not generated**:
   - **Themes** — a curated keyword map (Onboarding, Pricing,
     Performance, Integrations, Reporting, Support, Feature requests,
     Trust & security, Mobile, Accessibility). A theme appears only
     if notes actually match it, with a note count, a verbatim
     interview count ("6 of 8 interviews"), and an example citation.
   - **Pain signals** — sentences carrying frustration/wish language
     ("frustrated", "can't", "confusing", "wish"...), up to 3 per
     theme, each cited.
   - **Opportunities** — one line per theme, grounded in the
     evidence: a verbatim ask if users stated one, a pain signal if
     they only reported pain, and an explicit "no opportunity stated"
     if the evidence supports neither. No invented recommendations.
4. Search the notes from the UI: type a term and see every matching
   note with its citation.

No API key, no model call, no invented recommendations. That is the
point of v1.

## Run it
Fastest test — no UI, no installs, no API key:
```bash
cd 03_user_research_synthesizer
python demo.py                     # structured report for the sample notes
python demo.py path/to/notes.txt
```

Full app:
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Tests: `pytest tests/ -q`

## Architecture
```
paste/upload → parse.py (one segment per interview/ticket,
                keeps person / role / date / offsets)
             → analysis.py (extractive: themes, pain quotes,
                opportunities — all cited, sentence-level)
             → demo.py (terminal report) / app.py (Streamlit UI + search)
```
Note format (headers are how a note is recognised):
```
Interview 1 — Priya Sharma, Finance Manager, Acme Logistics
Date: 2026-11-04
<free text, as messy as the real thing>

Ticket 4821 — Dana Kim, Meridian Supply
Date: 2026-11-06
<free text>
```
Text before the first header (a file preamble or disclaimer) is
skipped, never attributed to a person. Notes with no headers at all
are kept as a single segment rather than dropped.

## Product decisions (and why)
- **Extracted before generated.** A synthesis that invents what users
  said is the worst failure mode for this product. v1 proves the
  structure and the citations first; an LLM summary mode, if added,
  must pass Project 01's citation-verification contract (exact
  retrieved citations only, visible fallback to extractive).
- **Sentence-level evidence, not note-level.** A pain quote or an
  opportunity only counts for a theme if the *sentence* contains one
  of that theme's keywords *and* a pain/ask word. That stops a wish
  about bulk approvals (a Feature request) being quoted as evidence
  about Onboarding just because it sits in the same interview.
- **Word-boundary matching, not substrings.** Plain substring
  matching lies here: "rough" matches "through" ("walked me through
  it"), "fast" matches "adds up fast", and bare "cost" matches "cost
  centre" — a reporting phrase that once made a reporting ask surface
  as a Pricing opportunity. Keywords match at a word boundary; stems
  still work ("frustrat" matches "frustrated"), but "through" no
  longer matches "rough". Two keywords were dropped outright for the
  same reason: bare "cost" and "missing" ("missing receipts" is
  absent data, not a missing feature).
- **"No opportunity stated" is a feature.** A theme mentioned with no
  pain and no ask gets an explicit none, not a padded
  recommendation. In research, a confident invented next step costs
  more than an honest gap.
- **Synthetic sample, real uploads.** The sample notes are fictional
  (Northwind Robotics' expense app, the same fictional company as
  Projects 01 and 02), so the demo runs offline with no privacy or
  consent questions. Paste or upload real notes only if you have the
  right to use them — anonymise participants first.

## Evals
Starter checks in `evals/eval_questions.json` (against the synthetic
sample): Onboarding in 6 of 8 interviews, Feature requests the top
theme (7 notes), the Pricing opportunity asks for removing seats
mid-year, the Reporting opportunity asks for a monthly report by cost
centre, the Trust opportunity asks for SSO, and Accessibility — in
the theme map but never mentioned — must never appear. Grow this
against real (consented, anonymised) notes before claiming quality.

## Cost & latency
$0, milliseconds. Pure stdlib analysis; Streamlit is the only runtime
dependency.

## Risks & limitations
- Sample data in `sample_data/` is **synthetic**, written for this
  project — not real research. Use paste/upload for real notes.
- Keyword themes are literal: a theme phrased very differently from
  the map ("the app feels sluggish" without the word "slow") will be
  missed, and a keyword can match in passing. The citations exist so
  a human can check each item in seconds.
- One note is one segment: a long interview with several topics
  counts once per theme, however many times it mentions it. Counts
  are "notes mentioning", not "times mentioned".
- Parsing assumes `Interview N — Name, Role` / `Ticket N — Name`
  headers. Messy pastes without headers are kept as a single segment
  and will analyse less cleanly — the participant list in the UI is
  the quick check that parsing worked.
- This is a synthesis aid, **not a substitute for reading the notes**
  — and not a source of quotes to use without checking the original.

## Roadmap
- LLM summary mode with citation verification (Project 01's U4 contract)
- Theme map learned from the notes (clustering), eval-gated against the curated map
- Sentiment per theme (positive vs pain), not just pain
- Import from common research tools (Dovetail / Notion export), consent-checked
- Quarter-over-quarter comparison: same theme, then vs now
