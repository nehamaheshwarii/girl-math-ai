"""Test Project 03 end-to-end from the terminal — no UI, no API key, no deps.

Run:  python demo.py
      python demo.py path/to/notes.txt

Default: analyses the synthetic sample notes in sample_data/ and
prints the structured report: themes with verbatim interview counts,
pain quotes, and one extractive opportunity per theme — every item
cited to the note it came from.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.parse import parse_notes  # noqa: E402
from src.analysis import analyze  # noqa: E402

SAMPLE = Path(__file__).parent / "sample_data" / "sample_interviews.txt"


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else SAMPLE
    text = path.read_text(encoding="utf-8", errors="ignore")
    segments = parse_notes(text)
    report = analyze(segments)

    print(f"Analysed {path.name}: {report['counts']['notes']} notes "
          f"({report['counts']['interviews']} interviews, "
          f"{report['counts']['tickets']} support tickets)")
    print("Participants:")
    for person in report["participants"]:
        print(f"  - {person}")

    print(f"\n## Themes ({len(report['themes'])})")
    for theme in report["themes"]:
        print(f"- {theme['theme']}: {theme['count']} note(s) — "
              f"{theme['interview_count']} of {theme['interview_total']} "
              f"interviews, e.g. {theme['example_citation']} "
              f"({theme['example_speaker']}): "
              f"{theme['example_sentence'][:140]}")

    print(f"\n## Pain signals ({len(report['pain'])} themes)")
    for entry in report["pain"]:
        print(f"- {entry['theme']}:")
        for quote in entry["quotes"]:
            print(f"    \u201c{quote['text']}\u201d {quote['citation']}")

    print(f"\n## Opportunities ({len(report['opportunities'])})")
    for opp in report["opportunities"]:
        print(f"- [{opp['type']}] {opp['theme']}: {opp['text']} "
              f"{opp['citation']}")


if __name__ == "__main__":
    main()
