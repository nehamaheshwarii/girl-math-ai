"""Parse research notes — interview notes and support tickets — into
citable segments.

One note is one segment: who it came from, what kind of note it is,
when it was written, and the text. Every downstream output cites a
segment, so a theme, a pain quote, or an opportunity can always be
traced back to the exact note that said it — the same citation
discipline as Projects 01 and 02, applied to messy qualitative data.

Supported note headers (one per note, blank line or not before it):
  "Interview 3 — Priya Sharma, Finance Manager, Acme Logistics"
  "Ticket 4821 — Dana Kim, Meridian Supply"
followed optionally by a "Date: 2026-11-04" line. Body lines run
until the next header. Text before the first header (a file preamble
or disclaimer) is skipped, never attributed to a person.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

HEADER_RE = re.compile(
    r"^(Interview|Ticket)\s+#?(\d+)\s*[—\-–]\s*(.+?)\s*$")
DATE_RE = re.compile(r"^Date:\s*(.+?)\s*$")


@dataclass
class Segment:
    segment_id: int
    kind: str  # "Interview" or "Ticket" (or "Note" for unlabelled input)
    number: int
    person: str
    detail: str  # role / company, everything after the person's name
    date: str
    text: str
    start_char: int = 0
    end_char: int = 0

    def citation(self) -> str:
        if self.kind == "Note":
            return f"[Notes · segment {self.segment_id}]"
        return f"[{self.kind} {self.number} · {self.person}]"


def _parse_header(rest: str) -> tuple[str, str]:
    """Split "Priya Sharma, Finance Manager, Acme Logistics" into
    person and detail. The first comma-separated part is the person;
    the rest is their role/company, kept as written."""
    parts = [p.strip() for p in rest.split(",") if p.strip()]
    if not parts:
        return "Unknown", ""
    return parts[0], ", ".join(parts[1:])


def parse_notes(text: str) -> list[Segment]:
    """Split *text* into segments (one per note), in order."""
    segments: list[Segment] = []
    offset = 0  # character offset of the current line in *text*

    def flush(kind, number, person, detail, date, lines, start, end):
        body = " ".join(l.strip() for l in lines if l.strip())
        if body:
            segments.append(Segment(
                segment_id=len(segments), kind=kind, number=number,
                person=person, detail=detail, date=date, text=body,
                start_char=start, end_char=end))

    current: dict | None = None
    current_lines: list[str] = []
    current_start = 0

    for raw_line in text.splitlines(keepends=True):
        line = raw_line.strip()
        line_start = offset
        offset += len(raw_line)
        if not line:
            continue
        header = HEADER_RE.match(line)
        if header is not None:
            if current is not None:
                flush(current["kind"], current["number"],
                      current["person"], current["detail"],
                      current["date"], current_lines,
                      current_start, line_start)
            person, detail = _parse_header(header.group(3))
            current = {"kind": header.group(1),
                       "number": int(header.group(2)),
                       "person": person, "detail": detail, "date": ""}
            current_lines = []
            current_start = line_start
            continue
        date_match = DATE_RE.match(line)
        if date_match is not None and current is not None:
            # A date line belongs to the note's metadata, not its body.
            current["date"] = date_match.group(1)
            continue
        if current is None:
            # Text before the first header is preamble/disclaimer —
            # skipping it beats attributing it to a made-up person.
            continue
        current_lines.append(line)

    if current is not None:
        flush(current["kind"], current["number"], current["person"],
              current["detail"], current["date"], current_lines,
              current_start, offset)
    if not segments:
        # Notes with no headers at all: keep them as one segment
        # rather than returning nothing for a real document.
        body = " ".join(text.split())
        if body:
            segments.append(Segment(segment_id=0, kind="Note", number=0,
                                    person="Notes", detail="", date="",
                                    text=body, start_char=0,
                                    end_char=len(text)))
    return segments
