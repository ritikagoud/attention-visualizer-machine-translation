# Attention Visualizer for Machine Translation

English → French neural machine translation with a **bidirectional GRU encoder, GRU decoder, and 4-head additive attention**, exposed through a lightweight FastAPI service and an interactive browser-based attention heatmap.

> **Current status:** Source code and unit tests are available. **The model is not yet trained in this repository**, and **there is not yet a public deployed application**. Training on at least 10,000 parallel sentence pairs, publishing the trained checkpoint, and deployment are still required for a complete assignment submission.

## Architecture

```text
English source tokens
       |
Vocabulary + embedding
       |
Bidirectional GRU encoder
       |
Per-token encoder states
       |
GRU decoder + 4 independent additive attention heads
       |
French target tokens + attention matrix [head, target, source]
       |
FastAPI /api/translate
       |
Interactive attention heatmap / head selector
```

Each head learns a separate alignment distribution over English input tokens for each generated French token. The interface displays the mean of all heads or any single head.

## Features

- Tatoeba English–French parallel corpus downloaded through the PyTorch tutorial archive
- Training configuration uses **60,000 sentence pairs** by default; split into training, validation and test sets
- Tokenization, vocabulary building, padded batches and validation perplexity
- Encoder–decoder implemented in PyTorch with independently trained additive attention heads
- Greedy translation and test BLEU scoring
- FastAPI endpoints for translations and a health check
- Interactive heatmap with hover-to-inspect weights and attention-head switching
- Dockerfile for hosting on a platform that supports Docker
- Unit tests and GitHub Actions CI

## Run locally

Use Python 3.11:

```bash
pip install -r requirements.txt
python train.py --max-pairs 60000 --epochs 15
uvicorn app:app --host 0.0.0.0 --port 7860
```

Then open **http://localhost:7860**. The training script downloads the parallel corpus and saves `checkpoints/nmt.pt`.

For a small pipeline smoke run (not sufficient to establish translation quality):

```bash
python train.py --max-pairs 12000 --epochs 2
```

**Note:** The application loads `checkpoints/nmt.pt` at startup. The web service cannot translate until that file exists. This repository intentionally does not contain an untrained placeholder checkpoint.

## API

```text
GET  /api/health
POST /api/translate
```

Example request:

```bash
curl -X POST http://localhost:7860/api/translate \
  -H 'Content-Type: application/json' \
  -d '{"text":"i am very tired ."}'
```

Response includes `source_tokens`, `target_tokens`, `attention` (heads × target length × source length), `num_heads` and `unknown_tokens`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests check tokenization, model tensor dimensions, attention masks, probability normalization, and greedy decoding. **Tests do not prove translation quality.**

## Public hosting

The Dockerfile serves the application on port **7860**. After training, deploy the code **together with the real trained checkpoint** to a Docker-compatible host, such as Hugging Face Spaces (Docker SDK). The final public URL will be supplied by that host.

## Files

| Path | Purpose |
|---|---|
| `data.py` | Dataset download, text preprocessing, vocabulary and batch generation |
| `model.py` | BiGRU encoder, multi-head additive attention and GRU decoder |
| `train.py` | Model training, validation and BLEU evaluation |
| `inference.py` | Load trained weights; return translations and attention weights |
| `app.py` | FastAPI translation and health endpoints |
| `static/index.html` | Interactive attention heatmap and head controls |
| `tests/test_attention.py` | Automated unit tests |
| `Dockerfile` | Containerized API and interface |
| `.github/workflows/ci.yml` | Automated checks |

## Interpreting the heatmap

Rows represent generated French tokens; columns represent English source tokens. More intense cells correspond to higher attention probability. Attention shows what the model weights at each decoding step; it is **not a definitive explanation of why the translation was produced**.

## Assignment completion checklist

- [x] Recurrent encoder–decoder with attention
- [x] Interactive heatmap with attention-head switching
- [x] API and container configuration
- [x] Automated tests and documentation
- [ ] Document completed training on 10,000+ real parallel pairs
- [ ] Include a trained model checkpoint
- [ ] Deploy a functioning public URL
