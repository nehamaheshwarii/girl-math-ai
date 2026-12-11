import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.parse import parse_notes
from src.analysis import analyze, search_segments, THEMES

SAMPLE = Path(__file__).parent.parent / "sample_data" / "sample_interviews.txt"


def _report():
    return analyze(parse_notes(SAMPLE.read_text(encoding="utf-8")))


def _segments():
    return parse_notes(SAMPLE.read_text(encoding="utf-8"))


def _report_text(report):
    """One flat string of everything the report claims, so the eval
    checks in evals/eval_questions.json can be verified against it."""
    parts = []
    for theme in report["themes"]:
        parts.append(
            f"{theme['theme']} {theme['count']} "
            f"{theme['interview_count']} of {theme['interview_total']}")
    for entry in report["pain"]:
        parts.extend(q["text"] for q in entry["quotes"])
    for opp in report["opportunities"]:
        parts.append(opp["text"])
    return " ".join(parts)


def test_notes_split_by_header_with_metadata():
    segments = _segments()
    assert len(segments) == 11
    kinds = [s.kind for s in segments]
    assert kinds.count("Interview") == 8
    assert kinds.count("Ticket") == 3
    first = segments[0]
    assert first.kind == "Interview" and first.number == 1
    assert first.person == "Priya Sharma"
    assert first.detail == "Finance Manager, Acme Logistics"
    assert first.date == "2026-11-04"
    ticket = [s for s in segments if s.kind == "Ticket"][0]
    assert ticket.number == 4821
    assert ticket.person == "Dana Kim"
    # Segment ids are unique and citations name the note + person.
    ids = [s.segment_id for s in segments]
    assert len(ids) == len(set(ids))
    for s in segments:
        assert s.person in s.citation()
        assert str(s.number) in s.citation()


def test_preamble_disclaimer_is_not_a_segment():
    segments = _segments()
    assert not any("SYNTHETIC DATA" in s.text for s in segments)
    assert segments[0].person == "Priya Sharma"


def test_theme_counts_match_the_sample():
    report = _report()
    counts = {t["theme"]: t["count"] for t in report["themes"]}
    assert counts == {
        "Feature requests": 7,
        "Onboarding": 6,
        "Support": 5,
        "Integrations": 4,
        "Performance": 4,
        "Pricing": 4,
        "Reporting": 3,
        "Trust & security": 2,
        "Mobile": 1,
    }
    # Most discussed first.
    ordered = [t["count"] for t in report["themes"]]
    assert ordered == sorted(ordered, reverse=True)


def test_verbatim_interview_coverage():
    report = _report()
    by_theme = {t["theme"]: t for t in report["themes"]}
    assert by_theme["Onboarding"]["interview_count"] == 6
    assert by_theme["Onboarding"]["interview_total"] == 8
    assert by_theme["Feature requests"]["interview_count"] == 6
    assert by_theme["Mobile"]["interview_count"] == 1
    for theme in report["themes"]:
        assert theme["interview_count"] <= theme["interview_total"]


def test_accessibility_never_appears_without_evidence():
    # "Accessibility" is in the theme map on purpose, but the sample
    # never mentions it — the report must not invent it.
    report = _report()
    names = {t["theme"] for t in report["themes"]}
    assert "Accessibility" not in names
    assert "Accessibility" not in _report_text(report)


def test_pain_quotes_are_cited_and_real():
    report = _report()
    segments = _segments()
    by_citation = {s.citation(): s for s in segments}
    pain_by_theme = {e["theme"]: e["quotes"] for e in report["pain"]}
    onboarding = pain_by_theme["Onboarding"]
    assert any("frustrated by the setup" in q["text"]
               for q in onboarding)
    assert len(onboarding) == 3
    assert any("can't be adjusted mid-year" in q["text"]
               for q in pain_by_theme["Pricing"])
    for entry in report["pain"]:
        assert 1 <= len(entry["quotes"]) <= 3
        for quote in entry["quotes"]:
            segment = by_citation[quote["citation"]]
            assert quote["text"] in segment.text


def test_opportunities_are_grounded_asks_or_pain():
    report = _report()
    by_theme = {o["theme"]: o for o in report["opportunities"]}
    # One opportunity per theme, no more, no fewer.
    assert {o["theme"] for o in report["opportunities"]} == \
        {t["theme"] for t in report["themes"]}
    # Asks quote the ask, not a neighbouring theme's sentence.
    assert by_theme["Pricing"]["type"] == "ask"
    assert "remove seats mid-year" in by_theme["Pricing"]["text"]
    assert by_theme["Reporting"]["type"] == "ask"
    assert "monthly report by cost centre" in by_theme["Reporting"]["text"]
    assert by_theme["Integrations"]["type"] == "ask"
    assert "sync with QuickBooks" in by_theme["Integrations"]["text"]
    assert by_theme["Trust & security"]["type"] == "ask"
    assert "SSO" in by_theme["Trust & security"]["text"]
    # Pain-only themes say so, and name the pain.
    assert by_theme["Onboarding"]["type"] == "pain-only"
    assert "frustrated by the setup" in by_theme["Onboarding"]["text"]
    assert by_theme["Performance"]["type"] == "pain-only"
    assert by_theme["Mobile"]["type"] == "pain-only"
    # Every opportunity cites a real segment containing its quote.
    segments = _segments()
    by_citation = {s.citation(): s for s in segments}
    for opp in report["opportunities"]:
        assert opp["citation"] in by_citation


def test_no_opportunity_when_evidence_supports_none():
    # A theme mentioned with no pain and no ask must say so,
    # not invent a recommendation.
    report = analyze(parse_notes(
        "Interview 1 — Sam Lee, Analyst, Example Co\n"
        "Date: 2026-11-01\n"
        "The dashboard looks nice and the colours are pleasant.\n"))
    assert [t["theme"] for t in report["themes"]] == ["Reporting"]
    assert len(report["opportunities"]) == 1
    assert report["opportunities"][0]["type"] == "none"
    assert "no opportunity stated" in report["opportunities"][0]["text"]
    assert report["pain"] == []


def test_word_boundary_matching_regression():
    # "through" must not match the pain word "rough", and "cost
    # centre" must not make Pricing appear. Both were real
    # misattributions before the word-boundary fix.
    report = analyze(parse_notes(
        "Interview 1 — Sam Lee, Analyst, Example Co\n"
        "Date: 2026-11-01\n"
        "She walked me through it and it was fine.\n"
        "I need a monthly report by cost centre.\n"))
    assert report["pain"] == []
    names = {t["theme"] for t in report["themes"]}
    assert "Pricing" not in names
    assert "Reporting" in names


def test_search_finds_segments_case_insensitively():
    segments = _segments()
    hits = search_segments(segments, "SSO")
    assert len(hits) == 1
    assert hits[0].person == "Dana Kim"
    assert search_segments(segments, "onboarding")
    assert search_segments(segments, "zzzz") == []


def test_empty_notes_give_empty_report():
    report = analyze(parse_notes(""))
    assert report["counts"] == {"notes": 0, "interviews": 0, "tickets": 0}
    assert report["themes"] == []
    assert report["pain"] == []
    assert report["opportunities"] == []


def test_unlabelled_notes_are_kept_as_one_segment():
    segments = parse_notes(
        "Onboarding was confusing and the price feels high.")
    assert len(segments) == 1
    assert segments[0].kind == "Note"
    report = analyze(segments)
    names = {t["theme"] for t in report["themes"]}
    assert {"Onboarding", "Pricing"} <= names


def test_eval_file_checks_hold_against_the_sample():
    import json
    evals = json.loads(
        (Path(__file__).parent.parent / "evals"
         / "eval_questions.json").read_text(encoding="utf-8"))
    text = _report_text(_report())
    for check in evals["checks"]:
        if "must_contain" in check:
            assert check["must_contain"] in text, check["expected"]
        if "must_not_contain" in check:
            assert check["must_not_contain"] not in text, check["expected"]
