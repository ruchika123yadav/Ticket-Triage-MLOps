# Ticket Triage · NLP & MLOps

A confidence-aware intent router for banking support tickets. It trains on ten intents from the public BANKING77 dataset, routes uncertain predictions to manual review, and captures minimal monitoring telemetry.

![Training and inference](docs/architecture.svg)

## Results on the original held-out split
![Confusion matrix](docs/confusion.svg)

| Metric | Result |
|---|---:|
| Training examples | 1,557 |
| Test examples | 400 |
| Accuracy | 98.0% |
| Macro F1 | 0.980 |
| Routed at 0.60 confidence | 89.75% |
| Accuracy among routed examples | 99.44% |

TF-IDF + class-balanced logistic regression, trained on the original training split only. Results apply to this ten-intent subset, not all banking queries. Scores are not calibrated; low confidence is a heuristic for human review.

## Launch
```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000
```
Open http://localhost:8000. The pipeline trains on startup when first requested. Submit “My debit card hasn't arrived”, inspect top-three intent scores, and record optional feedback. SQLite stores scores, labels, model version and feedback—not raw ticket text.

```bash
python -m app.model
python -m unittest discover -s tests -v
```
[Measured benchmark](docs/benchmark.json) · [Dataset attribution and license](data/DATASET.md)

This is a routing demonstration, not a banking decision system. Feedback is monitored but does not automatically retrain the model.

Docker (offline mode): `docker build -t ticket-triage-mlops . && docker run --rm -p 8000:8000 ticket-triage-mlops`. A local LLM in a separate container/host requires setting its reachable base URL.
