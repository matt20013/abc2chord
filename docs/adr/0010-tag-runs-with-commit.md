# 0010: Tag every training run with its commit

- Status: Accepted
- Date: 2026-02-25
- Source: commits `451f594`, `a4309e7`, `32c334b`

## Context

The model and its features were changing several times a day. A result is hard to use without knowing which code produced it.

## Decision

Write each run to `experiments/run_history.json` with its commit, options and losses, and put the commit in the name of the best checkpoint. If tracked files have uncommitted changes, ask before training and add `_dirty` to the name.

## Consequences

- No tracking service or account is needed.
- Unattended training from a dirty worktree stops, because there is nobody to answer the prompt.
- Two runs from the same commit into the same directory overwrite each other's best checkpoint.
- The history is meant to be committed, but none has been. Past results cannot be checked.
