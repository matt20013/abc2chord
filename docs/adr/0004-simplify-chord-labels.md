# 0004: Simplify chord labels before training

- Status: Accepted
- Date: 2026-02-25
- Source: commits `f7e0e18`, `02b10f6`, `185d084`

## Context

The corpus writes the same harmony in many ways: `(F)`, `G/B`, `B-`, `F#m`, `Gbm`. An early count found 92 different labels, too many for the number of tunes.

## Decision

Pass every label through `simplify_chord_label`, which:

- removes brackets and bass notes
- repairs ABC spellings, such as `B-` for Bm
- renames sharps as flats
- in relaxed mode, reduces extended chords to major, minor, dominant seventh, diminished or augmented

Relaxed mode is the default. `--no-relaxed` keeps `m7` and `maj7`.

## Consequences

- The label count fell from 92 to 34.
- Inversions and colour tones are lost and cannot be predicted from the training data.
- Output uses flat names, so a tune in D shows `Gbm` where a player expects `F#m`.
- Relaxed mode is a module-level setting, so it must be set before any tune is parsed.
