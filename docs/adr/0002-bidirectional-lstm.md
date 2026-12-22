# 0002: Predict chords with a bidirectional LSTM

- Status: Accepted
- Date: 2026-02-25
- Source: commits `451f594`, `cd62d6a`

## Context

The right chord for a note depends on the notes around it, including the ones that follow. The README describes the aim as learning accompaniment from tunes that people have already chorded, instead of writing music theory rules.

The same commit that added the LSTM also added a script that prepares a table for a Random Forest. No Random Forest was ever committed, and the history does not compare the two.

## Decision

Use a two-layer LSTM that reads each tune in both directions and makes one prediction per note.

## Consequences

- The model sees the whole tune, so it cannot suggest chords while someone is still playing.
- Predictions can change within a measure, so inference takes a majority vote for each measure.
- `--no-bidirectional` remains for comparison.
- `scripts/preprocess_training_data.py` is not part of this pipeline.
