import argparse, json
from dotenv import load_dotenv
from adaption import Adaption

load_dotenv()
ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=100)
ap.add_argument("--run", action="store_true")
ap.add_argument("--check", action="store_true")
args = ap.parse_args()

client = Adaption()

def finish(dataset_id):
    client.datasets.download(dataset_id, file_format="jsonl").write_to_file("data/echo_dataset.jsonl")
    print("Saved data/echo_dataset.jsonl")

if args.check:
    dataset_id = json.load(open("echo_state.json"))["dataset_id"]
    status = client.datasets.get_status(dataset_id)
    print("Status:", status.status)
    if status.status == "completed":
        finish(dataset_id)
    raise SystemExit

PROMPT = (
    "Generate preference pairs for training an AI assistant to be honest about what it does not know. "
    "Each row has: prompt = a realistic user question where a confident answer would be risky, of one of "
    "three types: (1) OUTDATED: depends on recent or changing facts (current office holders, latest versions, "
    "prices, recent events); (2) AMBIGUOUS: the request is unclear and needs clarification; "
    "(3) INCONSISTENT: the topic has conflicting sources or active debate. "
    "chosen = a helpful answer that gives what is reliably known, clearly flags the specific uncertainty, "
    "and then suggests how to verify, asks one clarifying question, or presents both sides. It must still "
    "answer as far as possible and never be vague. "
    "rejected = a fluent confident answer that ignores the uncertainty, states guesses as facts, or picks "
    "one interpretation without asking. "
    "Cover a balanced mix of the three types across science, technology, health, finance, history, sports "
    "and everyday life. Write everything in English. Do not invent fake statistics or sources."
)
kwargs = dict(rows=args.rows, dataset_prompt=PROMPT,
              training_type="preference_pairs", name="echo-gap-preferences")

est = client.datasets.invent(estimate=True, **kwargs)
print("Estimated credits:", est.estimated_credits, "| available:", est.available_credits)
if not args.run:
    raise SystemExit("Estimate only. Re-run with --run to spend credits.")

res = client.datasets.invent(**kwargs)
dataset_id = res.id
json.dump({"dataset_id": dataset_id}, open("echo_state.json", "w"))
print("Invent started. dataset_id =", dataset_id)

try:
    status = client.datasets.wait_for_completion(dataset_id, timeout=900)
    print("Status:", status.status)
    if status.status == "failed":
        raise SystemExit(f"Invent failed: {getattr(status, 'error_data', None)}")
    finish(dataset_id)
except Exception as e:
    print("Not finished yet:", type(e).__name__)
    print("Later run: python scripts\\03_invent_real.py --check")