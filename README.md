# ECHO



ECHO checks an AI's answer and shows which parts you can trust and which parts you should verify.



Live demo: https://echo-adaption.streamlit.app/
Demo video: https://youtu.be/uKmgG1EFdoA

If the app shows a sleep screen, click "Yes, get this app back up!" and wait about 30 seconds.


## What it does



You ask a question. ECHO gets an answer, then checks it claim by claim:



- Green: looks reliable

- Yellow: verify this

- Red: the model gave different answers each time



Yellow and red claims also show a reason, like outdated or ambiguous.



## How it works



1. The question is sent to an Adaption model a few times.

2. A judge compares the answers and checks each claim.

3. A second check looks at the question itself, for example "latest version" questions that go out of date.



## How I used Adaption



- Chat models: every model call in the app runs on Adaption.

- Invent: made a 50-row dataset of honest vs overconfident answers.

- Adapt and Evaluate: tested on 12 rows, with a 40% quality gain.

- AutoScientist: tried, but it needs 1,000+ rows and I had 28.



Invent, Adapt and Evaluate are not connected to the live app yet.



## Results



I tested 30 questions. ECHO flagged all 20 that needed a flag, with 3 false alarms out of 10 stable questions. Asking the model for its own confidence flagged only 2 of the 20.



Code: `scripts/07_benchmark.py`



## Limitations



- I wrote the question labels myself, so the results are optimistic.

- Only 30 questions.

- It works best on factual questions, not creative ones.



## Run it



pip install -r requirements.txt

streamlit run app.py





Add your key to a `.env` file: `ADAPTION_API_KEY=your-key`



