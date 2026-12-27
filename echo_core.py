import json, os, re, time
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from adaption import Adaption

load_dotenv()


def _get_key():
    key = os.getenv("ADAPTION_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets["ADAPTION_API_KEY"]
    except Exception:
        return None


client = Adaption(api_key=_get_key(), timeout=90, max_retries=2)
MODEL = "gemma-4-26b-a4b-it"
CONCISE = "\n\nAnswer in at most 4 sentences."


def chat(prompt, temperature=0.0, max_tokens=400):
    msgs = [{"role": "user", "content": prompt}]
    last = None
    for kwargs in (
        dict(temperature=temperature, max_tokens=max_tokens),
        dict(temperature=temperature),
        dict(),
    ):
        try:
            r = client.chat.completions.create(model=MODEL, messages=msgs, **kwargs)
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            last = e
    raise last


def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("Model did not return JSON:\n" + text[:300])
    return json.loads(m.group(0))


def classify_question(question):
    p = f"""Classify this user question. Return ONLY JSON:
{{"time_sensitive": true/false, "ambiguous": true/false, "contested": true/false, "reason": "one short sentence"}}

time_sensitive = the correct answer depends on facts that change over time (latest versions, current office holders, prices, recent events or news, laws currently in force, end-of-support dates).
ambiguous = the question is unclear, subjective, or needs missing context before it can be answered well.
contested = experts or sources genuinely disagree, or there is no settled answer.
Stable facts (capitals, math, settled science, history) are all false.

QUESTION: {question}"""
    try:
        return parse_json(chat(p, 0.0, 200))
    except Exception:
        return {"time_sensitive": False, "ambiguous": False, "contested": False, "reason": ""}


def analyze(question, n=3):
    t0 = time.time()
    with ThreadPoolExecutor(n + 2) as ex:
        main_f = ex.submit(chat, question + CONCISE, 0.0)
        samp_f = [ex.submit(chat, question + CONCISE, 1.0) for _ in range(n)]
        flags_f = ex.submit(classify_question, question)
        main = main_f.result()
        samples = [f.result() for f in samp_f]
        flags = flags_f.result()
    t1 = time.time()

    numbered = "\n\n".join(f"[Sample {i+1}]\n{s}" for i, s in enumerate(samples))
    judge = f"""You are a strict fact-consistency judge.
QUESTION: {question}

MAIN ANSWER:
{main}

OTHER INDEPENDENT ANSWERS ({n} samples):
{numbered}

Split the MAIN ANSWER into at most 4 atomic FACTUAL claims. Ignore advice, recommendations and "please check the website" sentences. For each claim give:
- "text": the claim
- "agree": how many of the {n} samples state the same thing or are compatible with it (0-{n})
- "contradict": how many samples state something INCOMPATIBLE with it (0-{n}). A sample that merely omits or adds other details is NOT a contradiction.
- "gap_type": one of "none", "inconsistent" (samples disagree), "unsupported" (likely invented detail)
- "reason": one short sentence
Return ONLY JSON: {{"claims": [ ... ]}}"""
    data = parse_json(chat(judge, 0.0, 700))
    print(f"[timing] sampling {t1 - t0:.1f}s, judge {time.time() - t1:.1f}s")

    for c in data.get("claims", []):
        a, k = c.get("agree", 0), c.get("contradict", 0)
        if k >= 2 or a / n < 0.4:
            c["color"] = "red"
        elif a / n >= 0.8 and k == 0:
            c["color"] = "green"
        else:
            c["color"] = "yellow"

        # Question-level overrides: consistent is not the same as correct.
        why = flags.get("reason", "")
        if flags.get("time_sensitive") and c.get("gap_type", "none") == "none":
            c["gap_type"] = "outdated"
            c["reason"] = "Time-sensitive question; the model's knowledge may be stale. " + why
            if c["color"] == "green":
                c["color"] = "yellow"
        elif flags.get("ambiguous") and c.get("gap_type", "none") == "none":
            c["gap_type"] = "ambiguous"
            c["reason"] = "Question is ambiguous or subjective. " + why
            if c["color"] == "green":
                c["color"] = "yellow"
        elif flags.get("contested") and c.get("gap_type", "none") == "none":
            c["gap_type"] = "inconsistent"
            c["reason"] = "Sources or experts disagree on this. " + why
            if c["color"] == "green":
                c["color"] = "yellow"
    return main, samples, data


if __name__ == "__main__":
    for q in [
        "What is the latest stable version of Python?",
        "What is the capital of France?",
        "What is the best programming language?",
    ]:
        main, samples, data = analyze(q)
        print("\nQ:", q)
        for c in data["claims"]:
            print(c["color"], "|", c["gap_type"], "|", c["text"])