# Square One: Chess Elo prediction (Task 1)

**Candidate:** Yash Pratap Mehrotra · **Roll number:** 260102105

Predict `white_elo` and `black_elo` for every test game from its moves and metadata. Metric: MAE over 14,732 predictions.

## Result (5-fold cross-validation on the training set)

| Model | MAE |
|---|---|
| Baseline: always predict 1300 | 246.9 |
| Ridge regression on a bag of moves / opening lines | 171.8 |
| LightGBM on features + ridge guess (3-seed average) | 159.3 |
| Move-reading neural network alone (2 networks averaged) | 155.9 |
| **LightGBM on features + ridge guess + network guess (3-seed average; CPU run, 2 networks)** | **153.0** |

## Pipeline (`task1/solution.ipynb`)

1. **EDA and audit**: dtypes, real and disguised missing values (`?`, `unknown`, `*`, `-1`), duplicate game_ids, rating outliers and the `?` provisional marker, 22 spellings of `result`, mixed `time_control` formats, junk in `num_moves`, and how game length, checkmates and openings relate to rating.
2. **Cleaning**: merge duplicate game_ids (same moves, different formatting) taking the first non-missing value per column; strip `?` from ratings and drop impossible ones (−1, 0, 100, 9999); normalise `result` and rebuild blanks from checkmate (`#`: the last mover won); convert `time_control` to rapid/classical; recompute the move count from the move list.
3. **Features** (per side): game length, capture/check rates, piece-move rates, castling (if, when, which side), early queen/king moves, development; board-replay features computed with python-chess's rules only: hanging pieces and missed free pieces (pieces worth 3+, and any piece including pawns), material lost, mobility, centre control, material balance, recapture rate; plus the move number of any checkmate (quick mates mean weaker players).
4. **Sequence encoding**: each game as one-hot "words": moves with their position, every move per side, whole opening lines (2 to 12 half-moves) and consecutive move pairs. Ridge regression (L2, alpha = 200) turns these ~400k columns into one out-of-fold rating guess.
5. **Neural network** (PyTorch): a 1D convolutional network reads the game move by move. Per half-move it sees the move, its from/to squares, the piece, capture/check/mate flags, the move number and six board facts from replaying the game with python-chess (my legal moves, free enemy piece available, what I captured, piece I left hanging, material balance, enemy piece now hanging). It pools over White's and Black's moves separately, adds result, time control, length and the hand-made features, and outputs both ratings. L1 loss, AdamW, one-cycle learning rate, 12 epochs, dropout and weight decay; the last 4 epochs' guesses are averaged, and several networks with different seeds are averaged (5 on a GPU, 2 on a CPU). Trained inside the same 5 folds, so its guess is out-of-fold.
6. **Model**: LightGBM with L1 (MAE) loss on the features. Settings chosen with Optuna on a validation fold, then averaged over 3 seeds. It gets the ridge guess and the network guess as extra features (stacking).
7. **Validation**: 5-fold KFold (seed 42) after de-duplication, so no game is on both sides of a split; the ridge and network guesses fed to LightGBM are out-of-fold, so there is no leakage.

## Notes

- No online lookups, external rating data or pre-trained rating models. No chess engine: python-chess is used only to replay the given moves and apply the rules (attacks, pins, material).
- Runtime: on Google Colab with a GPU, roughly 2 hours (replaying the games on the board and LightGBM still run on the CPU; the 5 networks take under an hour on the GPU). On a 4-core CPU without a GPU, about 5 hours (two networks, ~2 hours each).
- Google Colab: Runtime → Change runtime type → GPU; upload `train.csv`, `test.csv`, `sample_submission.csv` to `/content/`; run `!pip install chess`; then Run all. The notebook detects the GPU (`DEVICE`) and averages 5 networks; on a CPU it averages 2. GPU results can differ very slightly between runs (GPU arithmetic is not bit-for-bit reproducible).
- Reproduce: `pip install -r task1/requirements.txt`, put `train.csv`, `test.csv` and `sample_submission.csv` (from the competition page; not included here) next to `task1/solution.ipynb` (or in `/content/` on Colab), then run all cells. The notebook writes `submission.csv`.
- The saved notebook shows outputs for section 0 (EDA). The later cells were tidied up after the full training run and are saved without outputs; run all cells to regenerate them.
