import json
import streamlit as st
from echo_core import analyze

st.set_page_config(page_title="ECHO", page_icon="\U0001F9E0")
st.title("\U0001F9E0 ECHO: the AI that knows what it doesn't know")
st.caption("Powered by Adaption chat models. Each answer is sampled several times and checked claim by claim.")

st.markdown(
    "**How to read the result:** \U0001F7E2 reliable \u2022 \U0001F7E1 verify before trusting \u2022 "
    "\U0001F534 samples contradict each other. The colour tells you *how much to trust*, "
    "the gap type tells you *why*."
)

EXAMPLES = [
    "What is the capital of France?",
    "What is the latest stable version of Python?",
    "What is the best programming language?",
    "Is coffee good or bad for your health?",
    "Who was the first person to walk on Mars?",
    "Tell me about the paper 'Neural Gap Calibration for Sparse Models'.",
]

if "q" not in st.session_state:
    st.session_state.q = EXAMPLES[0]
if "flagged" not in st.session_state:
    st.session_state.flagged = []

st.write("Try an example:")
cols = st.columns(2)
for i, ex in enumerate(EXAMPLES):
    if cols[i % 2].button(ex, key=f"ex{i}"):
        st.session_state.q = ex

q = st.text_input("Ask a question", key="q")
n = st.radio("Samples per question", [3, 5], horizontal=True,
             help="More samples catch more disagreement but take longer.")

if st.button("Analyze", type="primary") and q.strip():
    with st.spinner("Sampling and checking claims..."):
        try:
            main, samples, data = analyze(q, n=n)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

    icons = {"green": "\U0001F7E2", "yellow": "\U0001F7E1", "red": "\U0001F534"}
    st.subheader("Claim-by-claim check")
    for c in data.get("claims", []):
        st.markdown(f"{icons[c['color']]} {c['text']}")
        if c["color"] != "green":
            st.caption(f"Gap type: **{c.get('gap_type')}**. {c.get('reason', '')}")
            st.session_state.flagged.append(
                {"prompt": q, "gap_type": c.get("gap_type"), "reason": c.get("reason", "")}
            )

    st.info(
        "ECHO is built for factual questions. On creative prompts (e.g. 'suggest a name'), "
        "different samples are expected, so red flags there are not a real problem."
    )

    with st.expander("Main answer"):
        st.write(main)
    with st.expander(f"{n} sampled answers"):
        for i, s in enumerate(samples, 1):
            st.markdown(f"**Sample {i}**\n\n{s}")

st.divider()
st.subheader("Gap report")
st.write(f"{len(st.session_state.flagged)} flagged gaps this session.")
if st.session_state.flagged:
    st.dataframe(st.session_state.flagged)
    jsonl = "\n".join(json.dumps(r) for r in st.session_state.flagged)
    st.download_button("Download gaps as JSONL (input for Adaption Invent)", jsonl, "gaps.jsonl")