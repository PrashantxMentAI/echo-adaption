import argparse, json, time
from dotenv import load_dotenv
from adaption import Adaption

load_dotenv()
ap = argparse.ArgumentParser()
ap.add_argument("--status", action="store_true")
ap.add_argument("--download", action="store_true")
ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
args = ap.parse_args()

client = Adaption()
try:
    state = json.load(open("echo_state.json"))
except Exception:
    state = {}

if args.status or args.download:
    print(client.autoscientist.get(state["run_id"]))
    if args.download:
        client.autoscientist.download(state["run_id"]).write_to_file("echo_model.tgz")
        print("Saved echo_model.tgz")
    raise SystemExit

UPLOAD_MAP = {"prompt": "enhanced_prompt", "chosen": "chosen", "rejected": "rejected"}
ds = client.datasets.upload_file("data/echo_clean.jsonl", processing_mode="raw", column_mapping=UPLOAD_MAP)
dataset_id = ds.dataset_id
print("Uploaded:", dataset_id)
for _ in range(60):
    st = client.datasets.get_status(dataset_id)
    print("Dataset status:", st.status)
    if st.status in ("succeeded", "ready"):
        break
    time.sleep(5)

run = client.autoscientist.create(
    dataset_id=dataset_id,
    model=args.model,
    training_method="instruction",
    column_mapping={"prompt": "enhanced_prompt", "completion": "chosen"},
    max_iterations=3,
)
print(run)
state["dataset_id"] = dataset_id
state["run_id"] = run.id
json.dump(state, open("echo_state.json", "w"))
print("Run started. Check with: python scripts\\04_autoscientist.py --status")