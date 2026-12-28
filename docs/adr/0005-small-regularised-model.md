# 0005: Keep the model small and regularised

- Status: Accepted
- Date: 2026-02-25
- Source: commits `cd62d6a`, `b324d6d`, `1e0df4c`

## Context

The full corpus is about 440 tunes. Commits `b324d6d` and `1e0df4c` say that larger versions were overfitting.

## Decision

Reduce the hidden size from 128 to 64 and then to 32 per direction. Use dropout of 0.5 and weight decay of 1e-4, and hold out 20% of tunes for validation.

## Consequences

- The model has 38,924 parameters. It trains on a laptop and would be small enough for a browser.
- The sizes were chosen for this corpus and for the classifier used at the time. They have not been revisited since [0008](0008-multi-hot-targets.md), or for a larger corpus.
- The run histories behind these choices were not committed.
