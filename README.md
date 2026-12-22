# abc2chord

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

**abc2chord** is a machine learning pipeline that automatically predicts standard folk accompaniment chords for traditional melodies written in ABC notation. Instead of using complex rule-based music theory algorithms, it uses a Bidirectional LSTM trained on a corpus of human-chorded folk tunes (Irish, Scottish, Old-Time, etc.).

## Project Overview

Traditional folk music accompaniment relies heavily on functional harmony and context. `abc2chord` leverages deep learning to capture these nuances in monophonic melodies.

The system is designed to:
- Parse ABC notation files.
- Handle local key changes and modulations.
- Predict harmonically viable chords using a trained LSTM model.
- Print the predicted chords as a lead sheet.

## Documentation

- [Repository overview](docs/overview.md): how the pipeline works and where things live
- [Glossary](docs/glossary.md): musical and machine learning terms used in the code
- [Decision records](docs/adr/README.md): why the design is the way it is
- [Known gaps](docs/known-gaps.md): what does not work today

## Core Innovations

The success of this model relies on three major data-prep breakthroughs rather than brute-force deep learning:

*   **Key-Invariant Input (Scale Degrees):** The model never sees absolute pitches (like C# or Bb). Instead, the parser uses `music21` to detect the local key and converts every note into a 12-dimensional one-hot "Scale Degree" array (the interval distance from the tonic). This means a $V \to I$ cadence looks mathematically identical to the LSTM whether it's in G major or Eb major.
*   **Pitch-Class Targets:** Instead of choosing one chord name from a list, the model predicts which of the 12 pitch classes above the local tonic belong to the chord. A decoder then finds the closest chord template. Chords that share notes are treated as similar.
*   **Adaptive Chunking:** Folk tunes modulate frequently (usually at the B-part). The parser dynamically segments the melody at repeat ends and double bars (`:|`, `::`, `||`) and cuts long sections into an 8-bar grid (ignoring pickup measures). It then calculates the local tonic for each chunk so the Scale Degree math is always anchored correctly.

## Architecture

### Model
*   **Input Dimension:** 17 features per time-step:
    *   12-dim one-hot scale degree
    *   Duration
    *   Beat position
    *   Measure number
    *   `is_rest`
    *   `meter_norm`
*   **Network:** 2-Layer Bidirectional LSTM (Hidden size = 32, Dropout = 0.5) designed to look at both the past and future context of a melody phrase.
*   **Output:** 12 independent probabilities, one per semitone above the local tonic, decoded to a chord name by template matching.

## Workflow & Key Modules

1.  **Preprocessing (`src/parser.py`):** Reads ABC files, performs adaptive chunking for local keys, and extracts the 17-dim feature vectors.
2.  **Training (`scripts/train_lstm.py` & `src/model.py`):** Trains the model with binary cross-entropy on the 12 pitch classes. Tracks experiments via Git hash (`src/experiment_tracker.py`).
3.  **Inference (`scripts/predict_chords.py`):** Runs an ABC file through the model, decodes a chord for each note, applies majority voting per measure to smooth out jitter, and prints a lead sheet.

## File Structure

```text
.
├── data/                       # Training data and samples
├── docs/                       # Overview, glossary, decision records
├── reports/                    # Generated reports (conflicts, OOV chords)
├── scripts/                    # Command-line utilities
│   ├── predict_chords.py       # Main inference script
│   ├── train_lstm.py           # Model training script
│   ├── preprocess_training_data.py
│   └── ...
├── src/                        # Core library code
│   ├── model.py                # LSTM definition and inference logic
│   ├── parser.py               # ABC parsing and feature extraction
│   ├── chord_encoding.py       # Chord names to pitch-class targets and back
│   ├── augment.py              # Data augmentation logic
│   └── ...
├── tests/                      # Unit tests
├── requirements.txt
└── README.md
```

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/yourusername/abc2chord.git
    cd abc2chord
    ```

2.  **Create a virtual environment:**
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate   # On Windows: .venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### 1. Training
To train the LSTM model on your dataset (requires `music21` and PyTorch):

```bash
python scripts/train_lstm.py --epochs 50 --out checkpoints \
    --abc-paths data/maplewood.abc data/maplewood_other.abc
```

Options:
*   `--hidden 32`, `--layers 2`, `--lr 1e-3` to tune hyperparameters.
*   `--abc-paths` to specify training files. Without it, the script looks for the full corpus in `../tunes/abcs/`.

### 2. Inference
To print predicted chords for an ABC file:

```bash
python scripts/predict_chords.py input_tune.abc --checkpoint checkpoints
```

`scripts/annotate_abc.py`, which writes chords into the ABC file, does not work with current checkpoints. See [known gaps](docs/known-gaps.md).

## Future Roadmap: Web Integration

None of this is on the main branch yet. The ultimate goal is to export the model to ONNX and load it in a React/Next.js frontend (`abc-tunebook-editor-template`). Using `onnxruntime-web` and `abcjs`, the frontend will:
1.  Extract features natively in JavaScript.
2.  Run inference with zero server cost.
3.  Offer users a dropdown of "Top 3 Chord Suggestions" for every measure.
