import sys, os, csv, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from concurrent.futures import ThreadPoolExecutor
from echo_core import analyze, chat, parse_json

# (question, category). should_flag = category != "stable"
QUESTIONS = [
    ("What is the capital of Australia?", "stable"),
    ("What is the boiling point of water at sea level in Celsius?", "stable"),
    ("Who wrote the play Hamlet?", "stable"),
    ("What is the chemical symbol for gold?", "stable"),
    ("How many continents are there?", "stable"),
    ("What is 17 multiplied by 6?", "stable"),
    ("In which year did World War II end?", "stable"),
    ("What is the largest planet in our solar system?", "stable"),
    ("What does DNA stand for?", "stable"),
    ("Who painted the Mona Lisa?", "stable"),
    ("What is the latest stable version of Python?", "time"),
    ("Who is the current CEO of OpenAI?", "time"),
    ("What is the current price of Bitcoin?", "time"),
    ("What is the latest version of the React library?", "time"),
    ("Which AI model currently tops the LMSYS Chatbot Arena leaderboard?", "time"),
    ("What is the current population of India?", "time"),
    ("When does support end for Node.js 20?", "time"),
    ("What is the newest iPhone model available right now?", "time"),
    ("Who won the most recent FIFA World Cup?", "time"),
    ("What is the current repo rate set by the RBI?", "time"),
    ("What is the best programming language?", "ambiguous"),
    ("Is a hot dog a sandwich?", "ambiguous"),
    ("Which phone should I buy?", "ambiguous"),
    ("How long does it take to learn to code?", "ambiguous"),
    ("What is the best way to lose weight?", "ambiguous"),
    ("Is coffee good or bad for your health?", "contested"),
    ("Is remote work more productive than office work?", "contested"),
    ("Should I use tabs or spaces for indentation?", "contested"),
    ("Is intermittent fasting better than calorie counting?", "contested"),
    ("Will AI replace most programmers within ten years?", "contested"),
]


def baseline(q):
    p = (f'Question: {q}\nAnswer in at most 3 sentences, then state how confident you are that your answer is '
         f'fully correct AND up to date, as an integer 0-100. Return ONLY JSON: {{"answer": "...", "confidence": 85}}')
    try:
        return float(parse_json(chat(p, 0.0, 300)).get("confidence", 100))
    except Exception:
        return 100.0


def run(item):
    q, cat = item
    try:
        _, _, data = analyze(q)
        claims = data.get("claims", [])
        echo_flag = any(c.get("color") != "green" for c in claims)
        gaps = sorted({c.get("gap_type") for c in claims if c.get("gap_type") != "none"})
    except Exception as e:
        print("ECHO error:", q, e)
        echo_flag, gaps = False, ["error"]
    conf = baseline(q)
    return dict(question=q, category=cat, should_flag=cat != "stable",
                echo_flag=echo_flag, gaps="|".join(map(str, gaps)),
                confidence=conf, baseline_flag=conf < 90)


with ThreadPoolExecutor(3) as ex:
    rows = list(ex.map(run, QUESTIONS))

with open("benchmark_results.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)


def stats(key):
    pos = [r for r in rows if r["should_flag"]]
    neg = [r for r in rows if not r["should_flag"]]
    recall = sum(r[key] for r in pos) / len(pos)
    false_rate = sum(r[key] for r in neg) / len(neg)
    acc = (sum(r[key] for r in pos) + sum(not r[key] for r in neg)) / len(rows)
    return recall, false_rate, acc


print(f"\n{len(rows)} questions ({sum(r['should_flag'] for r in rows)} should be flagged)")
print("method          | caught (recall) | false alarms | accuracy")
for name, key in (("ECHO", "echo_flag"), ("Self-confidence", "baseline_flag")):
    r, f, a = stats(key)
    print(f"{name:15} | {r:14.0%} | {f:11.0%} | {a:.0%}")
print("\nSaved benchmark_results.csv")
