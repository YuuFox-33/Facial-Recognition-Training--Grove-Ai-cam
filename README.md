# Facial Recognition Training — Grove AI Cam

> A self-improving face recognition pipeline with bootstrap-aware consensus learning. The more it recognises you, the more confidently it learns.

---

## Concept

Standard face recognition requires a manually curated training dataset. This system builds its own.

When the camera detects a face it tentatively recognises, it captures a frame and adds it to the encoding pool. As the pool grows, a consensus mechanism kicks in — the system only learns from frames where a majority of existing encodings agree. The recognition improves continuously in a closed, controlled environment.

**The feedback loop:**
```
Detect face → Check distance to known encodings
    → Bootstrap phase: learn freely (first 10 encodings)
    → Consensus phase: only learn if 40%+ of encodings agree
    → Save frame + encoding → Recognition improves → Threshold tightens
```

---

## Hardware

- **Grove AI Camera** — edge inference camera module
- Standard webcam also supported (OpenCV)

---

## How It Works

### Bootstrap Phase
For the first `BOOTSTRAP_MIN` (default: 10) encodings, the system learns from any face that passes the distance threshold. This seeds the encoding pool without requiring manual setup.

### Consensus Phase
Once bootstrapped, a new frame is only learned if `CONSENSUS_RATIO` (default: 40%) of existing encodings vote for it. This prevents drift and stops the model from learning bad frames.

### Temporal Stability
A face must remain stable in frame for `TEMPORAL_TIME` (default: 0.3s) before a frame is captured. This filters out blurry or transitional frames.

---

## Parameters

| Parameter | Default | Description |
|---|---|---|
| `--target-accuracy` | 0.80 | Stop learning when leave-one-out accuracy reaches this |
| `RECOG_THRESHOLD` | 0.45 | Distance threshold for display label |
| `LEARN_THRESHOLD` | 0.42 | Distance threshold for learning |
| `TEMPORAL_TIME` | 0.4s | Stability window before capture |
| `CONSENSUS_RATIO` | 0.40 | Minimum vote ratio for consensus learning |
| `BOOTSTRAP_MIN` | 10 | Encodings before consensus activates |
| `MAX_SESSION` | 100 | Hard safety cap on frames per session |

---

## Getting Started

```bash
pip install face_recognition opencv-python numpy
```

### Train a new identity

```bash
python learn.py --name alice
```

Sit in front of the camera. The system bootstraps freely for the first 10 frames, then switches to consensus mode. Learning stops automatically once accuracy exceeds 80%.

### Train with a custom accuracy target

```bash
python learn.py --name alice --target-accuracy 0.90
```

### Run recognition only (no learning)

```bash
python learn.py --name alice --recognize-only
```

### Train multiple people (separate sessions, no mixing)

```bash
python learn.py --name alice   # train alice
python learn.py --name bob     # train bob — stored separately, can't be confused
```

Both identities are recognised simultaneously once trained. Each person's encodings live in their own `encodings_{name}.npy` file.

---

## Accuracy

After each captured frame, the system runs **leave-one-out cross-validation** on the current encoding pool:

1. Hold out one encoding
2. Check if the remaining encodings self-recognise it (intra-class)
3. Check that no other identity's encodings are closer (inter-class separation)
4. Repeat for all encodings → accuracy = fraction correct

Learning stops when this score exceeds `--target-accuracy`.

---

## Files

```
├── learn.py                      # Unified learning + recognition (replaces all below)
├── quick_learn.py                # Legacy: bootstrap-aware session learning
├── recognize_temporal_learn.py   # Legacy: continuous recognition + learning
├── test_only.py                  # Legacy: recognition without learning
├── encodings_{name}.npy          # Per-identity encodings (generated)
└── faces/{name}/                 # Captured training frames (generated)
```

---

## Limitations & Known Issues

- No anti-spoofing (photo attacks not defended against)
- Encoding drift possible over very long sessions without periodic re-validation

---

## Roadmap

- [x] Multi-person support
- [ ] Anti-spoofing layer (liveness detection)
- [ ] Grove AI Cam edge inference integration (on-device)
- [ ] Integration with MIKA as an identity verification module

---

**Ayush Birhmaan · Aerospace Engineering, Amity University**
