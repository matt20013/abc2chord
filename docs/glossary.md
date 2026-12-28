# Glossary

Terms as this repository uses them. Where a term has a wider meaning in music or machine learning, the entry gives the local one.

## Music and notation

**ABC notation**: A plain-text format for melodies. Header lines such as `T:` (title), `M:` (meter) and `K:` (key) come first, followed by the notes. Chords are written in double quotes before a note, as in `"G"B2`.

**A-part, B-part**: The sections of a folk tune, usually eight bars each and repeated. The B-part often moves to a different key.

**Cadence**: A chord movement that closes a phrase. V→I is the most common one.

**Chord quality**: The part of a chord name after the root, such as `m`, `7` or `dim`. An empty quality means major. The code also calls this the suffix.

**Enharmonic**: Two names for the same pitch, such as F# and Gb. The code always uses the flat name.

**Lead sheet**: Chord names laid out by measure, without the melody. This is what `predict_chords.py` prints.

**Local key**: The key of one section of a tune, which can differ from the key in the header.

**N.C.**: "No chord". Used for notes before the first chord symbol in a tune. Its target is twelve zeros.

**Pickup** (anacrusis): An incomplete measure before the first full bar. It is not counted when long sections are split.

**Pitch class**: A pitch with the octave ignored, numbered 0 (C) to 11 (B).

**Roman numeral, or degree**: A chord named by its position in the key, such as `V7` or `ii`. Upper case is major and lower case is minor. A `b` prefix means a semitone lower. In this code numerals count semitones above the tonic, so `III` is always four semitones up, even in a minor key.

**Scale degree**: The distance in semitones from the local tonic to a note, 0 to 11. This is chromatic, unlike the usual 1 to 7. "Degree" alone usually refers to a chord, and "scale degree" to a melody note.

**Slash chord**: A chord with a named bass note, such as `G/B`. The bass note is dropped.

**Tonic**: The home note of a key. `key_tonic_pc` is its pitch class.

## Keys and chunks

**Adaptive chunking**: Splitting a tune into sections and analysing the key of each one. See [ADR 0006](adr/0006-detect-local-keys-by-chunking.md).

**8-bar grid**: The fallback used when a section has more than 12 measures. It is cut into blocks of eight.

**Key conflict**: A tune whose header key differs from the key found by analysing its notes. Listed in `reports/key_conflicts.csv`.

**Key timeline**: A list of `(offset, tonic, label)` entries giving the local key from each point in a tune. Offsets are in quarter notes from the start.

**Relation**: The audit's name for the interval between the header key and the analysed key, such as `RELATIVE` or `MODAL`. It is chosen from the interval alone.

## Targets and decoding

**Chord template**: The 12-value pattern for one root and quality. There are 120.

**Flat target**: A target where every chord tone is 1.0. This is the default.

**Hierarchical target** (soft target): A target where chord tones have different weights, with the root highest. Turned on by `--hierarchical-targets`. See [ADR 0009](adr/0009-optional-hierarchical-targets.md).

**Multi-hot**: A vector in which several positions can be on at once. A one-hot vector has exactly one.

**OOV** (out of vocabulary): A chord label outside the set the audit expects. Listed in `reports/chord_oov.csv`.

**Relaxed mode, strict mode**: How far chord names are simplified. Relaxed, the default, turns `Em7` into `Em` and `Dmaj7` into `D`. Strict keeps `m7` and `maj7`.

**Super-class** (aggressive target): One of seven groups, `I`, `i`, `V`, `IV`, `bVII`, `bIII` and `N.C.`, that all Roman numerals were collapsed into. The mapping function remains but training no longer uses it. See [ADR 0007](adr/0007-roman-numeral-targets.md).

**Vocabulary**: The list of chord labels that the earlier classifier chose from, stored in `chord_vocab.json`. Current training does not write one.

## Training and inference

**Annotate**: To write predicted chords into the text of an ABC file.

**Augmentation**: Adding transposed copies of each tune to the training set, with `--augment-keys`. Off by default.

**Checkpoint**: A directory containing model weights and `model_config.json`. The inference scripts take the directory.

**Dirty worktree**: A checkout with uncommitted changes to tracked files. Training asks for confirmation before running from one.

**Majority vote**: Choosing the most common predicted chord in a measure as the chord for the whole measure.

**Mask value**: `-1.0`, used to fill targets past the end of a tune so that loss and accuracy can skip them.

**Near miss**: In `quick_test.py`, a wrong prediction that is a common substitute for the right chord, such as Em for G.

**Validation accuracy** (`val_acc`): The share of notes where all 12 predicted pitch classes match the target, with a cut-off of 0.5. One wrong pitch class makes the whole note wrong.
