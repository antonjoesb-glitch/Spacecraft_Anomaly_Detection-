# Data in this repository

`labeled_anomalies.csv` and `data/train`, `data/test` come from the Kaggle dataset
`patrickfleith/nasa-anomaly-detection-dataset-smap-msl`.

To keep the repository small, each `.npy` file here holds **only column 0**, the
telemetry value, unchanged. That is all the dashboard and the scoring read.

**Training needs the full arrays** (the other columns are the commands sent to the
spacecraft). Before running `src/train.py`, download the dataset and extract it over
this folder.
