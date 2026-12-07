# Support ticket intent router and escalation queue
Assign a plausible starting queue or abstain. This evaluates **intent routing and out-of-scope escalation**, not urgency or SLA prediction: CLINC150 covers task-oriented utterances, not real help-desk tickets. False routings can delay resolution and escalation increases reviewer load. Compare escalation precision, recall and queue fraction rather than claiming savings.

- Source: [CLINC150 authors' benchmark](https://github.com/clinc/oos-eval), fixed repository revision. Official in-domain and out-of-scope splits. Original examples are downloaded, never committed.
- Compare TF-IDF + ComplementNB against word/character TF-IDF + logistic regression. Select an abstain threshold using **validation** OOS F1 only, then report test in-scope accuracy/macro F1, OOS AP, precision and recall, fraction escalated, and accuracy among accepted in-scope examples.
- The max class score is not a calibrated probability of being correct. Use human review; shadow-test on labelled tickets before rollout. Track escalation rates, per-queue recall, language changes and queue workload on new data. Never treat OOS as a security boundary.

### Run locally (Python 3.12)

```sh
python -m pip install -r requirements.txt
python run.py train
python run.py predict
python run.py serve --port 8000
```

The report is `outputs/report.html`; its JSON includes source URLs, file sizes and SHA-256 hashes. Training downloads source data into an untracked cache. `GET /health` checks whether a local model artifact exists. `POST /predict` takes JSON `{"input":"your query"}`; for image projects use `"base64:"` followed by base64-encoded PNG/JPEG bytes, or pass a local image path to the CLI only. The local service is an educational demo, not an authenticated production endpoint.

After training, run `python smoke.py` for a local HTTP/CLI integration check. For vision projects training writes a local benchmark image to `example.png` only for the smoke test, excluded from version control.
