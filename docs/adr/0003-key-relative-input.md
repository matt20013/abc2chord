# 0003: Describe notes relative to the key

- Status: Accepted
- Date: 2026-02-25
- Source: commits `f7e0e18`, `a4309e7`, `1e0df4c`

## Context

The same tune can be played in any key, and its harmony moves with it. The first model saw absolute pitch. Commit `1e0df4c` calls that "a memorisation cue rather than a generalisation signal".

Transposing the training set into all 12 keys was the first answer, at twelve times the data.

## Decision

Give the model the scale degree of each note, as a 12-value one-hot vector, and leave out absolute pitch.

## Consequences

- A V→I cadence looks the same in every key.
- Transposed copies add almost nothing, so `--augment-keys` is off by default.
- Every prediction depends on finding the right tonic. A wrong key shifts all 12 input values. This is why [0006](0006-detect-local-keys-by-chunking.md) matters.
- The model cannot use register, because octave information is gone.
- `--no-scale-degree-onehot` keeps a single-number version for comparison.
