# Intent Classification

A lightweight scikit-learn intent router for classifying questions as **tool** or **rag**. It supports Bangla, Banglish, and English text and includes a browser-based testing playground.

## Features

- TF-IDF word and character n-grams
- Logistic regression classifier
- Tool/RAG routing with confidence scores
- Interactive frontend for testing questions
- Pytest coverage for router behavior

## Setup

```bash
python -m venv .venv
. .venv/bin/activate
pip install pytest scikit-learn
```

## Run tests

```bash
python -m pytest tests/test_intent_router.py -q
```

## Run the playground

```bash
python -m app.frontend
```

Open http://127.0.0.1:8765/

## Retrain the router

```bash
python scripts/train_router.py
```

The model is stored at `app/router/intent_router.joblib`.
