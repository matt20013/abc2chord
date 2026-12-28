# 0008: Predict pitch classes instead of chord names

- Status: Accepted
- Date: 2026-02-25
- Source: commits `e9bdf9a`, `a089902`, pull request #8
- Supersedes: [0007](0007-roman-numeral-targets.md)

## Context

A classifier treats G and Em as unrelated, although they share two of three notes. Pull request #8 describes the change but gives no reason for it. The reasoning here is inferred from the design.

## Decision

Predict 12 independent values, one for each semitone above the local tonic, using `BCEWithLogitsLoss`. To name the chord, compare the result with 120 templates by cosine similarity. If no value reaches 0.1, the answer is `N.C.`

Chord names are parsed with a regular expression. An earlier version used `pychord`.

## Consequences

- A nearly right chord costs less than an unrelated one.
- The output size is fixed, so checkpoints do not need a vocabulary file.
- The decoder can name chords that the training labels never contain.
- Some templates have identical notes, such as Csus4 and Fsus2, or the inversions of aug and dim7. The first match wins.
- Accuracy now means that all 12 values are right, so it cannot be compared with figures from before this change.
- There are no class weights. Common chords may dominate again.
