# Spacecraft Anomaly Detection

An LSTM learns normal NASA telemetry (SMAP satellite, Curiosity rover) and flags moments where reality stops matching its prediction.

## Results

Event level, 81 labeled channels, 104 anomalies. Main model: seed 42.

| Method | Precision | Recall | F1 | Found | False alarms |
|---|---|---|---|---|---|
| z-score baseline (3 std) | 0.055 | 0.548 | 0.100 | 57 | 974 |
| LSTM + dynamic threshold | 0.612 | 0.606 | 0.609 | 63 | 40 |
| LSTM + dynamic threshold + pruning | 0.784 | 0.385 | 0.516 | 40 | 11 |
| **LSTM + NASA windows** (added later) | **0.857** | **0.635** | **0.729** | **66** | **11** |
| 3-seed ensemble + NASA windows | 0.867 | 0.625 | 0.726 | 65 | 10 |
| Paper (Hundman et al., 2018; different setup) | 0.875 | 0.800 | - | - | - |

| Recall by type | z-score | LSTM | LSTM + pruning | LSTM + NASA windows |
|---|---|---|---|---|
| Contextual (43) | 0.233 | 0.512 | 0.163 | **0.581** |
| Point (61) | **0.770** | 0.672 | 0.541 | 0.672 |

| F1 by spacecraft | z-score | LSTM | LSTM + pruning | LSTM + NASA windows |
|---|---|---|---|---|
| SMAP | 0.073 | 0.628 | 0.571 | **0.774** |
| MSL | 0.243 | 0.571 | 0.421 | **0.632** |

**Stability over 3 seeds** (42, 1, 2; one model each, `results/seed_stability.csv`):

| Detector | F1 min-max | Found min-max | False alarms min-max |
|---|---|---|---|
| no pruning | 0.594-0.611 | 59-63 | 30-40 |
| + pruning | 0.516-0.543 | 40-44 | 10-14 |
| + NASA windows | 0.729-0.746 | 65-69 | 9-12 |

The gain from NASA windows is far larger than the seed-to-seed spread. Averaging the three models (ensemble) did not improve on a single model.

Full tables: `results/metrics.csv`, `results/events.csv`.

![E-10](results/plots/E-10.png)

## Method

Past 250 steps of telemetry and commands -> 2-layer LSTM (80 units, dropout 0.3) -> next telemetry value -> smoothed error (EWMA, span 30) -> threshold chosen from the errors alone -> optional pruning (13%). Training holds out the last 20% of windows for early stopping and never opens the labels.

**NASA windows** (`detect_windows` in `src/detect.py`) follows the error processing in NASA's public telemanom code with its default settings: smoothing span 105, thresholds chosen per local window of 2,100 steps sliding by 70, a check for unusually low errors, 100-step buffers around flags, 13% pruning, and the first 500 test steps of long channels left unchecked. Two deliberate differences: no channel-specific exception (telemanom special-cases `C-2`), and the last, longer window checks every step it owns (telemanom can skip up to 69 steps there).

## Run

Python 3.11. Extract the Kaggle dataset `patrickfleith/nasa-anomaly-detection-dataset-smap-msl` into `data/raw/`.

The dashboard alone needs only `requirements.txt` and the small data already in this repository (see `data/raw/README.md`). Training and tests also need PyTorch and the full dataset:

```powershell
pip install -r requirements-train.txt
python -m unittest discover -s tests
python src/train.py       # resumes if interrupted
python src/train.py --seed 1; python src/train.py --seed 2   # optional: ensemble and stability
python src/evaluate.py
python -m streamlit run app.py   # dashboard at http://localhost:8501
```

The dashboard replays recorded test data with thresholds computed from the whole file. It is not real-time detection.

## Limitations

- **Still below the paper on recall** (0.635 against 0.800), even with NASA windows.
- **NASA windows were added after the first results were known.** Nothing was tuned on the labels here: the method and every setting were fixed in advance from NASA's code and run once. But NASA chose those defaults while working on this same dataset, so this is not a fully independent test.
- **The ensemble was planned as the final model and did not help** (F1 0.726 against 0.729 for seed 42 alone). Both rows are reported.
- **One fix came after seeing results.** The first pruning run scored 0.857 precision and 0.231 recall. Its "normal" error floor included points next to each peak. An unlabeled check found this in 41 of the 44 fully pruned channels, so the 100-step exclusion from NASA's telemanom code was added. No other setting was changed.
- **Which row to quote.** Pruning was the planned method. It raises precision but loses many events. Both rows are shown; choosing one by its F1 here would be selecting on test labels.
- **104 events, not 105.** `P-2` is listed twice with overlapping ranges, merged here. `T-10` has no labels and is not scored.
- **z-score is stronger on point anomalies** (0.770 recall), at the cost of 974 false alarms. Fragmented flags count separately, which lowers its precision.
- Three seeds is a small sample. Several channels have constant training telemetry, so results vary by channel.
