"""
ECHO - test Invent a Dataset (preference_pairs) with estimate only.
This is the dataset type ECHO needs: chosen = honest/calibrated answer,
rejected = overconfident answer.
"""
import os
from dotenv import load_dotenv
from adaption import Adaption

load_dotenv()
if not os.getenv("ADAPTION_API_KEY"):
    raise SystemExit("Set ADAPTION_API_KEY in your .env file first.")

client = Adaption()

PROMPT = (
    "Generate question-answer preference pairs for training an AI to be honest "
    "about uncertainty. Each row has a user question that involves one of: "
    "outdated information, an ambiguous request, or a topic with conflicting "
    "sources. 'chosen' is a helpful answer that flags the uncertainty, asks a "
    "clarifying question, or says it may be outdated. 'rejected' is a confident "
    "answer that ignores the uncertainty. Write in English."
)

# NOTE: check the SDK docs for the exact method name for invent.
estimate = client.datasets.invent(
    rows=50,
    dataset_prompt=PROMPT,
    training_type="preference_pairs",
    estimate=True,
)
print(estimate)
