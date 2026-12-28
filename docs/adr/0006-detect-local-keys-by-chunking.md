# 0006: Detect local keys by chunking

- Status: Accepted
- Date: 2026-02-25
- Source: commits `3eaf01b`, `4123133`, pull request #6

## Context

Folk tunes often change key at the B-part without saying so in the notation. With one key per tune, every scale degree in that section is wrong.

The first fix was to audit the corpus for key conflicts and insert `[K:]` changes into the ABC files. That works only for tunes that have been audited, so it does not help with a new tune at inference time. The history does not state this as the reason for the change.

## Decision

Work out keys from the notes. `_get_adaptive_key_timeline`:

1. splits the tune at double bars, repeat ends and key objects
2. cuts any section longer than 12 measures into blocks of eight, not counting a pickup
3. analyses the key of each chunk with music21
4. merges neighbouring chunks that share a tonic

## Consequences

- Training and inference find keys in the same way, with no manual step.
- The header key is not used, even when it is right. In `data/maplewood_other.abc`, 3 of 37 tunes start with a different tonic from their header.
- Short chunks give the analysis little to work with. Relative major and minor are easy to confuse, and that changes the tonic.
- A key named by a key object is not trusted. It only marks where to split.
- `patch_key_changes.py` is no longer needed for training.
