# 0001: Record architecture decisions

- Status: Accepted
- Date: 2026-12-22

## Context

Most of this project was built in two days, and its prediction target changed several times. The README still described a design that had been replaced within an hour of being documented. The reasons for each change were only in commit messages and pull requests.

## Decision

Keep a short record in `docs/adr/` for each decision that affects the model, the data or the way results are compared.

## Consequences

- A change of direction needs a new record as well as code.
- Bug fixes and refactors do not need one.
