# Repository overview

abc2chord predicts accompaniment chords for folk melodies written in ABC notation. It reads a tune, works out the local key of each section, describes every note relative to that key, and runs the sequence through a small bidirectional LSTM. The model predicts which pitch classes should sound under each note, and a decoder turns those into a chord name.

Terms in this document are defined in the [glossary](glossary.md). The reasons behind the design are in the [decision records](adr/README.md). Things that are broken or misleading today are in [known gaps](known-gaps.md).

## How a tune becomes chords

```mermaid
flowchart TD
    ABC[ABC file] --> P[music21 score]
    P --> K[Local key timeline]
    P --> C[Simplified chord labels]
    K --> F[One feature row per note]
    C --> F
    F --> X[17 input values per note]
    F --> Y[12 target values per note]
    X --> M[Bidirectional LSTM]
    Y -. training only .-> M
    M --> D[Template decoder]
    D --> V[Majority vote per measure]
    V --> L[Lead sheet]
```

1. **Parse.** `_iter_scores_from_abc` in `src/parser.py` splits a multi-tune file on `X:` lines, removes ornament characters that music21 misreads, and parses each tune. The inference scripts call music21 directly and skip this clean-up.
2. **Find local keys.** `_get_adaptive_key_timeline` splits the tune at structural barlines, breaks up long sections, and analyses the key of each chunk.
3. **Extract features.** `_extract_features_from_score` emits one row per note. Rests are skipped. Each row carries the chord in force at that moment, simplified by `simplify_chord_label`.
4. **Encode.** `tune_to_arrays` in `src/model.py` builds the input vector. `encode_chord_to_target` in `src/chord_encoding.py` builds the target vector.
5. **Predict.** `LSTMChordModel` returns 12 logits per note.
6. **Decode.** `decode_target_to_chord` compares the 12 probabilities with 120 chord templates (12 roots, 10 qualities) by cosine similarity and picks the closest.
7. **Vote.** `scripts/predict_chords.py` keeps the most common chord in each measure and prints a lead sheet.

## Model input and output

| Input position | Feature | Scaling |
| --- | --- | --- |
| 0 | Duration in quarter notes | Capped at 8, divided by 8 |
| 1 | Beat within the bar | Mapped from 1–8 to 0–1 |
| 2 | Measure number | Capped at 200, divided by 200 |
| 3 | `is_rest` | Always 0, because rests are skipped |
| 4–15 | Scale degree, one-hot | 0 or 1 |
| 16 | Time signature numerator | Capped at 12, divided by 12 |

The output is 12 independent probabilities, one for each semitone above the local tonic. In the key of G, a D7 chord is the set {7, 11, 2, 5}.

The default network has 2 layers, 32 hidden units per direction, dropout of 0.5 and 38,924 parameters. It trains with `BCEWithLogitsLoss` and Adam.

## Where things live

| Path | Purpose |
| --- | --- |
| `src/parser.py` | ABC parsing, local keys, chord simplification, Roman numerals, note features |
| `src/chord_encoding.py` | Chord name to 12-value target and back |
| `src/model.py` | Input encoding, dataset, LSTM, train and evaluation steps, checkpoint loading |
| `src/training_data.py` | Corpus locations and tune loading helpers |
| `src/experiment_tracker.py` | Run history tagged with the git commit |
| `src/augment.py` | Command line tool that writes 12 transposed MusicXML copies of a tune |
| `scripts/train_lstm.py` | Train a model |
| `scripts/predict_chords.py` | Print predicted chords as a lead sheet |
| `scripts/annotate_abc.py` | Write predicted chords into an ABC file. Does not work with current checkpoints |
| `scripts/quick_test.py` | Compare predictions with the written chords for one tune. Does not work with current checkpoints |
| `scripts/audit_data.py` | Report key conflicts and unusual chords to `reports/` |
| `scripts/patch_key_changes.py` | Insert `[K:]` changes at B-parts, based on the audit |
| `scripts/test_degrees.py` | Print Roman numeral mappings for inspection. Not a unit test |
| `scripts/download_training_data.py` | Fetch two corpus files into `data/` |
| `scripts/preprocess_training_data.py` | Build a CSV for a Random Forest. Separate from the LSTM pipeline |
| `tests/` | Unit tests, run by GitHub Actions on Python 3.10, 3.11 and 3.12 |

## Training data

The full corpus is five ABC files, described in `src/training_data.py` as 440 tunes with chords. Training looks for them in a sibling checkout of the `tunes` repository, at `../tunes/abcs/`. Two of the five, `maplewood.abc` and `maplewood_other.abc`, are also committed in `data/`.

`train_lstm.py` does not fall back to `data/`, so without the sibling checkout you have to name the files:

```bash
python scripts/train_lstm.py --abc-paths data/maplewood.abc data/maplewood_other.abc --out checkpoints
```

Tunes without chords are dropped. The rest are shuffled with seed 42 and 20% are held out for validation. The split is by tune, so notes from one tune never appear on both sides.

## What training writes

| File | Contents |
| --- | --- |
| `<out>/model_config.json` | Network shape and training options |
| `<out>/best_model_<commit>.pt` | Weights from the epoch with the lowest validation loss |
| `<out>/lstm_chord.pt` | Weights from the last epoch. This is the file that inference loads |
| `<out>/interrupted_model.pt` | Weights at the moment of a Ctrl+C |
| `experiments/run_history.json` | Options, losses and commit for every run |

## Running the tests

```bash
python -m unittest discover tests
```
