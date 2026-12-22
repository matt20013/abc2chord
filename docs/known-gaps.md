# Known gaps

Problems found while documenting commit `5b21b2a` on 22 December 2026. Each was reproduced by running the code or confirmed by reading it. The checks used Python 3.13, music21 10.5.3 and PyTorch 2.16.0. None of them is fixed here.

## Broken

**`annotate_abc.py` cannot use a current checkpoint.** It has its own copy of the older classifier, needs a `chord_vocab.json` that training no longer writes, and reads the 12 outputs as class numbers. Only `--mock` works. Use `predict_chords.py`, which prints chords but does not write them into the ABC file.

**`quick_test.py` cannot use a current checkpoint.** It stops because `chord_vocab.json` is missing, and it also treats the outputs as classes.

**Training can crash on the validation set.** Validation tunes are padded to the length of the longest training tune. If a validation tune is longer, batching fails with `stack expects each tensor to be equal size`. This happened with `--abc-paths data/maplewood_other.abc` and default options.

**Training finds no tunes by default in a fresh clone.** `train_lstm.py` looks only in `../tunes/abcs/`. The fallback to `data/` exists in `src/training_data.py`, but the script does not call it. Pass `--abc-paths`.

## Misleading results

**A checkpoint without weights gives random chords.** If `lstm_chord.pt` is missing, `load_model_and_vocab` returns an untrained model without a warning, and `predict_chords.py` prints its output as normal.

**Inference uses the last epoch, not the best one.** Training saves the best weights as `best_model_<commit>.pt`, but `load_model_and_vocab` loads `lstm_chord.pt`.

**Validation accuracy does not work with hierarchical targets.** It compares predictions of 0 or 1 with targets such as 0.9, so any note that has a chord counts as wrong. Use validation loss for those runs.

**The 66% accuracy figure has no source in the repository.** It was added to the README before the switch to multi-hot targets, and no run history is committed. The current model needs a fresh measurement on the full corpus.

**Unknown chord qualities become "no chord".** `encode_chord_to_target` returns zeros for a quality it has no template for, such as `m7b5`.

**Predictions can include chords that training never contains.** Relaxed mode removes `m7`, `maj7`, `sus2`, `sus4` and `dim7` from the training labels, but the decoder still considers them.

## Key detection

**Inline key changes are ignored.** With music21 10.5.3, neither `[K:G]` nor a `K:` line in the middle of a tune produced a key object. The changes that `patch_key_changes.py` inserts therefore had no effect in these checks. Even when a key object is present, the parser uses it only as a place to split, then works out the key from the notes.

**`|:` and `P:` do not start a new section.** Only the barline at the end of a measure is checked, so `:|`, `::` and `||` split a tune and a lone `|:` does not.

## Missing or left over

- `scripts/export_onnx.py` was described in the README but has never been in the git history. Browser export is still an idea. Pull request #10 proposes a chord feedback interface.
- `ChordVocabulary`, `apply_super_class`, `calculate_class_weights` and `--target-type` belong to earlier designs. The option is accepted and ignored.
- `pychord` is in `requirements.txt` but nothing imports it.
- `data/patched/` holds a sample tune and a file of album notes, not the patched corpus described in its commit message.
- The README has an MIT badge, but there is no `LICENSE` file.
- Dependencies have no version limits, so results can change with a new music21 release.
