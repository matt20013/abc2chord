# 0009: Offer weighted chord tones as an option

- Status: Accepted, off by default
- Date: 2026-02-25
- Source: commit `a089902`, pull request #11

## Context

With flat targets, the root of a chord counts no more than its fifth. Pull request #11 says this risks confusing roots with other intervals.

## Decision

Add `--hierarchical-targets`. It weights the root at 1.0, the third at 0.9 and the remaining tones between 0.5 and 0.8. The setting is saved in `model_config.json` so that `predict_chords.py` decodes with matching templates.

## Consequences

- Both kinds of target can be compared from the same code.
- `val_acc` is not meaningful for these runs, because it expects targets of 0 or 1. See [known gaps](../known-gaps.md).
- Loss values cannot be compared between the two modes.
- No comparison has been recorded, so there is no evidence yet for changing the default.
