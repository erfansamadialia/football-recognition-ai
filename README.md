# ⚽ Football Player Recognition System

**AI-based football player identification using deep learning — with a bilingual (EN/FA) RAG knowledge base, an open-set recognition path for adding new players without retraining, and crash-safe resumable training.**

[![Python](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110-teal.svg)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## What this project does

Given an image of a football player, the system identifies who it is and returns a confidence score. On top of that, it answers natural-language questions about the players — in **English or Persian (Farsi)** — grounded in a small knowledge base, using Retrieval-Augmented Generation (RAG).

This is a rebuild of an earlier ResNet50-only prototype, upgraded along three axes:

| Area | Before | Now |
|---|---|---|
| Backbone | ResNet50 only | Swappable modern backbone (EfficientNetV2-S by default, ViT/ConvNeXt via one config line) |
| Input preprocessing | Full frame | **Face-crop preprocessing** — removes background/jersey shortcuts that hurt generalization to new photos |
| Adding a player | Full retrain required | **Training-free enrollment** via embedding centroid (see below) |
| Training resilience | None documented | **Crash-safe, auto-resuming** training (see below) |
| Q&A | None | Bilingual RAG over a player knowledge base |
| i18n | English only | English + Persian throughout the API |

---

## Architecture

```
                    ┌─────────────────────┐
                    │   FastAPI Service   │
                    │  /predict  /chat    │
                    └──────────┬──────────┘
                               │
              ┌────────────────┴────────────────┐
              │                                  │
      ┌───────▼────────┐               ┌─────────▼─────────┐
      │  Recognition    │               │    RAG Pipeline     │
      │  Predictor      │               │  (bilingual Q&A)    │
      └───────┬────────┘               └─────────┬─────────┘
              │                                    │
   ┌──────────┴───────────┐              ┌─────────┴──────────┐
   │ Backbone (EffNetV2)   │              │ Multilingual        │
   │  ├─ Classifier head   │              │ Sentence-Transformer│
   │  └─ Embedding head    │              │ Vector Store         │
   │       (open-set)      │              │ (FAISS / numpy)      │
   └──────────┬───────────┘              └─────────┬──────────┘
              │                                     │
    ┌─────────▼──────────┐                ┌─────────▼──────────┐
    │ Embeddings Registry  │               │ players_kb.json      │
    │ (training-free adds) │               │ (bilingual EN/FA)    │
    └──────────────────────┘               └───────────────────────┘
```

The recognition path has **two heads sharing one backbone**: a classifier for players seen during training, and a normalized embedding for open-set matching against a lightweight registry — this is what lets you enroll a new player from a handful of photos with no retraining.

---

## Project structure

```
football_recognition_ai/
├── app/
│   ├── main.py                 # FastAPI entrypoint
│   ├── core/                   # config loader, logging, i18n (EN/FA)
│   ├── models/                 # model architecture + checkpoint save/resume
│   ├── inference/               # preprocessing + predictor (classifier + open-set)
│   ├── rag/                    # knowledge base, vector store, generator, pipeline
│   └── api/                    # routes: /predict, /chat, /health
├── training/
│   ├── dataset.py               # ImageFolder + augmentation
│   └── train.py                 # crash-safe resumable training loop
├── scripts/
│   ├── add_new_player.py        # training-free player enrollment
│   └── build_vector_store.py    # (re)build RAG embeddings from the KB
├── data/
│   ├── train/ , val/             # your dataset goes here (ImageFolder layout)
│   └── knowledge_base/players_kb.json   # bilingual player facts for RAG
├── models_store/
│   ├── checkpoints/              # training checkpoints (latest.pt, best.pt, epoch_*.pt)
│   └── embeddings_registry/       # training-free enrollments + RAG vector store
├── docker/                        # Dockerfile + docker-compose.yml
├── tests/                         # pytest suite
├── config.yaml                    # single source of truth for all settings
└── requirements.txt
```

---

## Getting started

### 1. Environment setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Preparing your dataset

Organize images in the standard `ImageFolder` layout — one subfolder per player:

```
data/train/
  Mehdi_Taremi/
    img001.jpg
    img002.jpg
    ...
  Sardar_Azmoun/
    ...
data/val/
  Mehdi_Taremi/
    ...
  Sardar_Azmoun/
    ...
```

Aim for at least ~50-100 training images and ~10-20 validation images per player for reasonable accuracy; augmentation (random crop, flip, color jitter, rotation, blur, random erasing) is applied automatically during training.

### 3. Training

```bash
python training/train.py
```

That's it — settings come from `config.yaml` (epochs, learning rate, backbone, batch size, etc.). Override on the command line when needed:

```bash
python training/train.py --epochs 60      # override epoch count
python training/train.py --fresh          # ignore any existing checkpoint, start clean
```

---

## How crash-safe resumable training works (read this before a long run)

This was a specific requirement: **if training is interrupted for any reason — power loss, an OOM kill, closing the laptop, Ctrl+C, a server reboot — you should be able to pick up exactly where you left off, not start over.**

> **Training hangs at the epoch boundary on a constrained VM?** This is a known DataLoader multiprocessing deadlock, not a bug in the training logic — it shows up on VMs with a small `/dev/shm` allocation or after worker semaphores build up over several epochs. `config.yaml` ships with `data.num_workers: 0` by default specifically to avoid this: it trades a bit of data-loading speed for eliminating the entire class of failure (no worker subprocesses at all). If you've changed it to `2` or higher and see hangs, set it back to `0`.


Here's exactly how it's implemented, end to end:

**What gets saved, and when.**
Every checkpoint bundles everything needed to resume as if nothing happened:
model weights, optimizer state (Adam/AdamW momentum), LR scheduler state, the AMP mixed-precision scaler's scale factor, the epoch number, the global step counter, the best validation metric seen so far, and the random-number-generator state (Python/NumPy/PyTorch/CUDA) for as-close-to-exact resume as practical. This is written:
- at the end of every epoch, to both `latest.pt` and a rotating `epoch_NNN.pt`,
- **and** every `save_every_steps` steps *during* an epoch (200 by default), so you never lose more than a few minutes of work even mid-epoch on a long dataset.

**Why the write itself can't corrupt your checkpoint.**
A crash *during* a file write is exactly the failure mode you'd worry about here. To rule it out, `save_checkpoint` never writes directly to `latest.pt` — it writes to a temporary file in the same folder, then calls `os.replace()` to swap it into place. `os.replace` is atomic at the OS level: at any instant, `latest.pt` is either the old complete file or the new complete file, never a half-written one. Worst case if power dies mid-write: you lose that one checkpoint write and fall back to the previous one — you never get a file that fails to load.

**Handling Ctrl+C / a process manager stopping the job gracefully.**
`train.py` installs handlers for `SIGINT` and `SIGTERM` (the signals from Ctrl+C and from most process managers doing a graceful stop). On receiving one, it finishes the current batch, force-saves a checkpoint, and exits cleanly — so a *deliberate* stop never loses anything beyond the in-flight batch.

**Resuming.**
Just run the same command again:

```bash
python training/train.py
```

`train.py` checks `models_store/checkpoints/latest.pt` on startup. If it exists, it loads the model, optimizer, scheduler, AMP scaler, RNG state, epoch, and step count, logs `"Resumed at epoch X, global_step Y, best_metric Z"`, and continues training from there — same learning-rate position, same optimizer momentum, nothing re-initialized. Pass `--fresh` if you deliberately want to discard the checkpoint and start over (e.g. after changing the dataset or backbone).

**A note on exactness.** Resume is "practically exact," not "bit-for-bit identical to an uninterrupted run" — dataloader worker shuffling order within the *current* epoch isn't restored (a genuinely uncommon and expensive thing to guarantee, and irrelevant to final model quality), but the epoch/step counters, optimizer state, and RNG seeds are, which is what determines training dynamics and where you are in the schedule.

---

## Face-crop preprocessing

Every image — train, val, and inference — is cropped to the largest detected face before it reaches the model. If no face is detected, it falls back to the uncropped original rather than failing.

**Two detector backends, chosen automatically:**
- **YuNet** (preferred) — a small (~230KB) deep-learning face detector, OpenCV's own modern recommendation over Haar Cascade. Handles off-angle faces, motion blur, and small/far faces far better — exactly the conditions real match-action sports photography produces.
- **Haar Cascade** (automatic fallback) — built into OpenCV, zero extra download, but noticeably weaker on non-frontal/action photos. Used only if the YuNet model file isn't present.

**Get the better detector (recommended, one-time, ~230KB):**
```bash
python scripts/download_face_model.py
```
Nothing else changes — the code picks it up automatically on the next run.

**Why this exists:** without face-cropping, the model sees the whole frame — background, jersey, crop framing — and on a small dataset it's easy for training to shortcut on those incidental cues instead of learning actual facial features. That shows up exactly as *"great accuracy on my validation set, poor accuracy on brand-new photos"*: validation images from the same source/session as training share those same incidental cues, but a photo from a different source doesn't.

**Before retraining, check how much of your dataset actually has a detectable face:**
```bash
python scripts/audit_dataset_faces.py
```
This prints a per-player detection rate. A fairly uniform rate across every player in the 60-80% range is typical of Haar Cascade on action photography, not a sign of bad individual photos — download the YuNet model above and re-run the audit to see it improve. A rate that's low for one or two *specific* players while others are high is more likely genuinely low-quality photos for just those players, worth a look.

**This changes the input distribution, so retrain from scratch after enabling, changing, or upgrading it:**
```bash
python training/train.py --fresh
```
Existing checkpoints were trained on full, uncropped frames (or on Haar-cropped frames, if you're upgrading to YuNet) — mixing input distributions in the same model produces worse results than either alone. Start clean here.

Toggle face-cropping off entirely if you ever need to via `config.yaml`:
```yaml
preprocessing:
  face_crop: false
```

---

---

## Recognizing players who aren't in the system

`/predict` returns `"player": null` when the photo doesn't confidently match anyone the system knows, rather than forcing a guess. This uses two signals together: the classifier's softmax confidence, and the distance between the image's embedding and that class's known embedding centroid. A softmax layer always outputs *some* prediction with high confidence even for a completely unfamiliar face — it can only choose among the classes it has, it can't say "none of these." Comparing the embedding to a per-class centroid catches that: if the photo isn't actually close to any known player in embedding space, it's rejected even if the classifier was confident.

This requires building the per-class centroids once, from your training images:
```bash
python scripts/build_class_centroids.py
```
Run this after training or retraining. It doesn't change the model, just adds a small lookup table to `models_store/embeddings_registry/registry.json`.

---

## Adding a new player without retraining

Enroll a new player from a handful of photos (5-20 recommended):

```bash
python scripts/add_new_player.py --name "New Player Name" --images_dir path/to/their/photos/
```

This computes the player's average embedding ("centroid") using the already-trained backbone and stores it in `models_store/embeddings_registry/registry.json`. No training job runs. The API picks up the new player on the very next `/predict` request — the recognizer checks both the classifier head (for players trained into the model) and the embedding registry (for players added this way), preferring whichever is more confident.

---

## Running the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive docs at `http://localhost:8000/docs`.

### `POST /predict?lang=en`
Multipart form upload, field name `file`. Returns:
```json
{
  "player": "Mehdi_Taremi",
  "confidence": 98.34,
  "source": "classifier",
  "message": "Player recognized"
}
```
Use `lang=fa` for Persian response messages.

### `POST /chat`
```json
{ "question": "Which club does Sardar Azmoun play for?", "lang": "en" }
```
or in Persian:
```json
{ "question": "سردار آزمون در چه پستی بازی می‌کند؟" }
```
(`lang` is optional — it's auto-detected from the script of the question if omitted.) Returns an answer plus the knowledge-base sources it was grounded in.

### `GET /health`
Reports whether the recognition model and RAG pipeline loaded successfully.

---

## The RAG knowledge base

`data/knowledge_base/players_kb.json` holds bilingual facts (bio, position, club, national team, career stats) per player. It ships with five sample entries. To add or edit players:

1. Edit `players_kb.json` (see existing entries for the schema — every field has an `_en` and `_fa` version).
2. Rebuild the embeddings: `python scripts/build_vector_store.py`.

Retrieval uses a multilingual sentence-embedding model (`paraphrase-multilingual-MiniLM-L12-v2`) so a question in either language can match content written in either language. By default, answers are generated **extractively** — directly from the matched knowledge-base text, fully offline, no API key required. Set `rag.generation_mode: "llm"` in `config.yaml` and export `ANTHROPIC_API_KEY` to have Claude rephrase the retrieved facts more fluently (still strictly grounded in the retrieved context — it's told not to answer from outside it).

---

## Docker

```bash
cd docker
docker compose up --build
```

Mounts `models_store/` and `data/` as volumes so trained checkpoints and the knowledge base persist outside the container.

---

## Testing

```bash
pytest tests/ -v
```

Covers model output shapes/normalization, checkpoint save/load round-trips (including the atomic-write guarantee), and knowledge-base loading.

---

## Tech stack

Python · PyTorch · Torchvision · timm · FastAPI · Sentence-Transformers · FAISS (optional) · Pillow · OpenCV · Docker

## Possible future improvements

Multi-player detection in a single frame, jersey-number OCR, team/formation recognition, video/live-camera tracking, model quantization for edge deployment, a third language, a lightweight web front-end for the chat + upload flow.

## License

MIT — see [LICENSE](LICENSE).
