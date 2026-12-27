"""
ECHO - Day 1 smoke test for the Adaption SDK.

Goal: prove ingest -> adapt -> evaluate -> export works on a tiny CSV.
Default mode only ESTIMATES cost (spends no credits).
Run with --run to actually execute the pipeline.

NOTE: method names come from an Adaption docs-assistant answer.
If anything errors, check https://docs.adaptionlabs.ai and fix the call.
"""
import argparse
import os
import time

from dotenv import load_dotenv
from adaption import Adaption

load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default="data/sample.csv")
parser.add_argument("--run", action="store_true", help="actually spend credits")
args = parser.parse_args()

if not os.getenv("ADAPTION_API_KEY"):
    raise SystemExit("Set ADAPTION_API_KEY in your .env file first.")

client = Adaption()

# 1. INGEST
print("Uploading", args.csv)
dataset = client.datasets.upload_file(args.csv)
dataset_id = dataset.dataset_id

while True:
    status = client.datasets.get_status(dataset_id)
    if status.row_count is not None:
        print(f"Ingested {status.row_count} rows")
        break
    time.sleep(5)

# 2. ADAPT: estimate first
column_mapping = {"prompt": "instruction", "completion": "output"}
spec = {"max_rows": status.row_count}

estimate = client.datasets.adapt(
    dataset_id,
    column_mapping=column_mapping,
    job_specification=spec,
    estimate=True,
)
print("Estimated credits:", estimate.estimated_credits_consumed)

if not args.run:
    print("Estimate only. Re-run with --run to spend credits.")
    raise SystemExit(0)

client.datasets.adapt(
    dataset_id,
    column_mapping=column_mapping,
    job_specification=spec,
)
status = client.datasets.wait_for_completion(dataset_id, timeout=3600)
if status.status == "failed":
    raise RuntimeError(f"Adaptation failed: {status.error_data}")
print("Adaptation done")

# 3. EVALUATE
deadline = time.monotonic() + 600
while True:
    evaluation = client.datasets.get_evaluation(dataset_id)
    if evaluation.status in ("succeeded", "failed", "skipped"):
        break
    if time.monotonic() >= deadline:
        raise TimeoutError("Evaluation timed out")
    time.sleep(5)

if evaluation.quality:
    q = evaluation.quality
    print(f"Score before: {q.score_before}")
    print(f"Score after:  {q.score_after}")
    print(f"Improvement:  {q.improvement_percent}%")
else:
    print("No quality block returned; evaluation status:", evaluation.status)

# 4. EXPORT
client.datasets.download(dataset_id, file_format="jsonl").write_to_file(
    "adapted-data.jsonl"
)
print("Saved adapted-data.jsonl")
