"""User Research Synthesizer — Streamlit UI.

Run:  streamlit run app.py
Works with no API key: the synthesis is extracted, not generated,
so every theme, pain quote, and opportunity cites the note it came
from. Paste notes, upload a .txt/.md file, or use the sample.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st  # noqa: E402

from src.parse import parse_notes  # noqa: E402
from src.analysis import analyze, search_segments  # noqa: E402

st.set_page_config(page_title="User Research Synthesizer", page_icon="🔍")
st.title("User Research Synthesizer")
st.caption("Paste interview notes and support tickets. Get themes with "
           "verbatim counts, pain quotes, and one grounded opportunity "
           "per theme — every item cited to the note it came from.")

SAMPLE = Path(__file__).parent / "sample_data" / "sample_interviews.txt"

with st.sidebar:
    st.header("Notes")
    uploaded = st.file_uploader("Upload notes (.txt, .md)",
                                type=["txt", "md"])
    use_sample = st.button("Use the sample notes")
    pasted = st.text_area("…or paste notes here", height=200)

if "segments" not in st.session_state:
    st.session_state.segments = None

if uploaded is not None:
    text = uploaded.getvalue().decode("utf-8", errors="ignore")
    st.session_state.segments = parse_notes(text)
elif use_sample:
    st.session_state.segments = parse_notes(
        SAMPLE.read_text(encoding="utf-8"))
elif pasted.strip():
    st.session_state.segments = parse_notes(pasted)

segments = st.session_state.segments
if not segments:
    st.info("Upload notes, paste some, or use the sample to start.")
else:
    report = analyze(segments)
    st.sidebar.success(
        f"{report['counts']['notes']} notes "
        f"({report['counts']['interviews']} interviews, "
        f"{report['counts']['tickets']} tickets)")
    st.sidebar.write("Participants:")
    for person in report["participants"]:
        st.sidebar.markdown(f"- {person}")

    search = st.text_input("Find in notes",
                           placeholder="e.g. onboarding, pricing, SSO")
    if search.strip():
        hits = search_segments(segments, search)
        st.subheader(f"Matches for \u201c{search}\u201d ({len(hits)})")
        for segment in hits:
            st.markdown(f"**{segment.citation()}** — {segment.person}"
                        + (f", {segment.detail}" if segment.detail else "")
                        + (f" · {segment.date}" if segment.date else ""))
            st.write(segment.text[:600] + ("…" if len(segment.text) > 600 else ""))
    else:
        st.subheader("Themes")
        for theme in report["themes"]:
            st.markdown(
                f"- **{theme['theme']}** — {theme['count']} note(s), "
                f"{theme['interview_count']} of "
                f"{theme['interview_total']} interviews, "
                f"e.g. {theme['example_citation']} "
                f"({theme['example_speaker']}): "
                f"{theme['example_sentence']}")

        st.subheader("Pain signals")
        if not report["pain"]:
            st.write("No frustration language found in these notes.")
        for entry in report["pain"]:
            st.markdown(f"**{entry['theme']}**")
            for quote in entry["quotes"]:
                st.markdown(f"- \u201c{quote['text']}\u201d "
                            f"{quote['citation']}")

        st.subheader("Opportunities")
        for opp in report["opportunities"]:
            st.markdown(f"- **[{opp['type']}] {opp['theme']}**: "
                        f"{opp['text']} {opp['citation']}")
