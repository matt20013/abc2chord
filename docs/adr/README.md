# Architecture decision records

Each record describes one decision, why it was made and what follows from it.

Records 0002 to 0010 were written on 22 December 2026, after the fact, from commit messages, pull requests and code. The dates are when the decision reached the code. Where the history gives no reason, the record says so.

| Record | Decision | Status |
| --- | --- | --- |
| [0001](0001-record-decisions.md) | Record architecture decisions | Accepted |
| [0002](0002-bidirectional-lstm.md) | Predict chords with a bidirectional LSTM | Accepted |
| [0003](0003-key-relative-input.md) | Describe notes relative to the key | Accepted |
| [0004](0004-simplify-chord-labels.md) | Simplify chord labels before training | Accepted |
| [0005](0005-small-regularised-model.md) | Keep the model small and regularised | Accepted |
| [0006](0006-detect-local-keys-by-chunking.md) | Detect local keys by chunking | Accepted |
| [0007](0007-roman-numeral-targets.md) | Predict Roman numerals or super-classes | Superseded by 0008 |
| [0008](0008-multi-hot-targets.md) | Predict pitch classes instead of chord names | Accepted |
| [0009](0009-optional-hierarchical-targets.md) | Offer weighted chord tones as an option | Accepted, off by default |
| [0010](0010-tag-runs-with-commit.md) | Tag every training run with its commit | Accepted |

## Adding a record

Copy the headings from an existing record, take the next number, and add a row above. When a decision changes, write a new record and mark the old one as superseded. Do not rewrite the old one.
