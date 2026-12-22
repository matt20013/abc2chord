# 0007: Predict Roman numerals or super-classes

- Status: Superseded by [0008](0008-multi-hot-targets.md)
- Date: 2026-02-25
- Source: commits `ab78eb8`, `3eaf01b`

## Context

After [0003](0003-key-relative-input.md) the input was relative to the key, but the target was still an absolute chord name. The model had to learn D7→G and A7→D separately.

## Decision

Convert each chord to a Roman numeral and predict that as a single class. An "aggressive" option went further and collapsed the numerals into seven super-classes: `I`, `i`, `V`, `IV`, `bVII`, `bIII` and `N.C.`

Class weights used `log(1 + total / count)`. Plain inverse frequency had made the model guess rare chords.

## Consequences

- V→I became one pattern in every key.
- Super-classes lost real distinctions. `ii`, `iii` and `vi` all became `i`, so converting back to a chord name gave the tonic minor.
- Every wrong class cost the same, even when the two chords shared most of their notes.
- `annotate_abc.py` and `quick_test.py` were written for this design and were not updated afterwards.
