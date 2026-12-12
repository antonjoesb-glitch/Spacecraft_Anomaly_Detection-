# Spacecraft Anomaly Detection: Complete Beginner Guide

Read parts 1 to 5 to understand the project. Use parts 6 to 9 to present it.

---

## 1. The project in one minute

Spacecraft send back thousands of sensor readings, such as temperature, power and radiation. Engineers cannot watch every reading all day. A small strange change can be the first sign of a fault.

**Our project teaches a computer what normal looks like, then flags moments that do not look normal.**

An everyday example: you know your friend always replies within 5 minutes. One day they take 5 hours. Nobody gave you a rule, but you learned the pattern and noticed the break. Our model does the same with sensor readings.

| Question | Answer |
|---|---|
| What data? | Real NASA telemetry from the SMAP satellite and the Curiosity rover (called MSL) |
| What model? | LSTM, a neural network made for sequences |
| What does it output? | The moments it considers abnormal |
| How do we check it? | Against 104 anomalies labeled by NASA experts |

---

## 2. Words you need to know

| Word | Simple meaning |
|---|---|
| **Telemetry** | Sensor readings a spacecraft sends to Earth |
| **Channel** | One sensor's data, for example `S-1`. We have 82 |
| **Time step** | One reading in the sequence |
| **Anomaly** | Something abnormal |
| **Point anomaly** | A value far outside the normal range, like a body temperature of 45 °C |
| **Contextual anomaly** | A value that is normal in general but wrong at that moment, like a winter coat in summer |
| **LSTM** | A neural network that remembers earlier steps to predict the next one |
| **Training** | Showing the model examples so it adjusts itself |
| **Epoch** | One full pass through the training examples |
| **Prediction error** | The gap between the predicted and real value |
| **Threshold** | The line above which an error counts as abnormal |
| **Baseline** | A simple method we must compare against |
| **False alarm** | The model flagged something that was not an anomaly |

---

## 3. What was done, step by step

```
NASA data -> learn normal -> predict next value -> measure error
          -> smooth error -> set threshold -> prune -> flag -> score
```

1. **Got the data.** Kaggle dataset `patrickfleith/nasa-anomaly-detection-dataset-smap-msl`. Each channel has a training file and a test file.
2. **Checked the data.** We found two problems. Channel `P-2` was listed twice with overlapping ranges, so we merged it (105 became 104 anomalies). Channel `T-10` has no labels, so it is not scored. That leaves 81 scored channels.
3. **Built a baseline.** The z-score rule: flag a reading more than 3 standard deviations from the training average.
4. **Trained 82 small LSTMs**, one per channel (part 4).
5. **Predicted the test data** and measured the error at each step.
6. **Smoothed the error**, so one noisy reading does not trigger an alarm.
7. **Set the threshold automatically** from the errors, without looking at the answers.
8. **Pruned weak alarms** that barely stand out from normal errors.
9. **Scored against the experts.** An anomaly counts as found if any flag overlaps it.
10. **Built a dashboard** to show everything.
11. **Improved the detector.** We added the "local windows" method from NASA's own public code, with NASA's default settings. Nothing was tuned on the answers. This is our best detector.
12. **Trained 2 more models with different random seeds** to check that the results are not luck.

Ten automatic tests check the core logic, and all pass.

---

## 4. How the model was trained

**The idea:** look at the last 250 steps and guess the next value.

| Setting | Value | Why |
|---|---|---|
| Input | Last 250 steps: the sensor value plus commands sent to the spacecraft | Commands help explain changes |
| Output | The next sensor value | The gap from reality is our signal |
| Network | 2 LSTM layers, 80 units each | The NASA paper's sizes |
| Size | About 86,000 (SMAP) or 96,000 (MSL) learnable numbers per model | Small enough for a laptop |
| Dropout | 0.3 | Randomly switches off parts during training, so it does not just memorize |
| Validation | Last 20% of the training windows | Checks the model on data it did not learn from |
| Epochs | Up to 35; stops early after 10 without improvement | 38 of the 82 models stopped early |
| Loss and optimizer | Mean squared error, Adam | Loss measures wrongness; Adam reduces it |
| Hardware and time | NVIDIA RTX 2050 laptop GPU, about 10 minutes in total | |

**Key point for judges:** training never uses the anomaly labels. The model learns from the training telemetry only. Labels are used at the end for scoring. The pruning fix in part 5 was made after we saw a first score, and we say so.

**How the threshold is chosen:** we try "average error + z x standard deviation" for z from 2.5 to 10. We keep the one that removes the most extreme errors while flagging few points and few separate stretches.

---

## 5. Results

| Method | Precision | Recall | F1 | Found (of 104) | False alarms |
|---|---|---|---|---|---|
| z-score baseline | 5.5% | 54.8% | 0.100 | 57 | 974 |
| LSTM without pruning | 61.2% | 60.6% | 0.609 | 63 | 40 |
| LSTM + pruning (first planned method) | 78.4% | 38.5% | 0.516 | 40 | 11 |
| **LSTM + NASA windows (our best)** | **85.7%** | **63.5%** | **0.729** | **66** | **11** |
| 3-seed ensemble + NASA windows | 86.7% | 62.5% | 0.726 | 65 | 10 |
| NASA paper (fuller setup) | 87.5% | 80.0% | - | - | - |

- **Precision:** of the alarms raised, how many were real?
- **Recall:** of the real anomalies, how many did we find?
- **F1:** one number that balances both. Higher is better.

**What the numbers say**
- The baseline finds 57 anomalies but raises 974 false alarms. Nobody could use that.
- **NASA windows find the most anomalies (66) with only 11 false alarms.** The old detectors had to choose: many finds with 40 false alarms, or few finds with 11.
- When it raises an alarm, it is right about 6 times out of 7 (85.7%). It catches about 2 of every 3 anomalies (63.5%).
- Contextual anomalies are the hard ones. NASA windows find 58%, the baseline 23%.
- For point anomalies the baseline still wins: 77%, against 67% for NASA windows.
- **It is not luck.** We trained 3 models with different random seeds. NASA windows scored F1 0.73 to 0.75 on all three. The old pruned detector scored 0.52 to 0.54.
- Averaging the 3 models (the ensemble) did not improve the score. We say so.

**Why not accuracy?** Anomalies are rare. A model that always says "normal" would look accurate and be useless.

**A mistake we found and fixed.** Our first pruning code found only 23% of anomalies. It treated points right beside a peak as "normal", so real peaks did not stand out. We confirmed this without using labels and added the 100-step buffer NASA's code uses. No other setting changed.

---

## 6. What to showcase

Show these four things:

1. **Real problem and real NASA data.**
2. **Anomalies the simple rule misses** (live, channels below).
3. **Far fewer false alarms:** 974 down to 11, while finding more anomalies (66).
4. **Honest evaluation:** a baseline, 3 random seeds, a comparison with the paper, and known limits.

### Best channels for the demo

Use Detector **LSTM + NASA windows**, Model **Single LSTM (seed 42)**.

| Channel | Spacecraft | What you will see | z-score baseline |
|---|---|---|---|
| **S-1** (main) | SMAP | Long anomaly 5300-5747, flagged 5290-5639, no false alarms | Misses it |
| **E-10** | SMAP | Two anomalies, both found early, no false alarms | Misses both |
| **T-12** | MSL (Curiosity) | Contextual anomaly found, no false alarms | Misses it |
| **P-1** (limits) | SMAP | 3 anomalies: NASA windows find 0 | Finds 2, with 36 false alarms |

Do **not** use `M-5` with NASA windows: it misses that one. (The old "LSTM + pruning" still finds it.)
These are hand-picked clear examples. Tell judges that; overall results are in part 5.

![S-1 result](overview_images/S-1.png)

*Top: real telemetry and prediction. Bottom: error and threshold. Orange: expert-labeled anomaly. Small red bar: our flag.*

---

## 7. How to run the demo

**Before judges arrive:** plug in the laptop, start the dashboard and play S-1 once.

Open PowerShell and run these one at a time:

```powershell
Set-Location D:\Nasa-Spacecraft-Anomaly
```

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m streamlit run app.py
```

Then open **http://localhost:8501**. Keep PowerShell open; press Ctrl+C there to stop. The dashboard uses saved predictions, so nothing is retrained. **Backup:** keep screenshots or a screen recording in case something fails.

---

## 8. Five-minute script

**0:00 Problem.** *"A spacecraft sends thousands of readings. Humans cannot watch them all, and a missed fault can end a mission. We built a system that learns normal behavior and flags what breaks the pattern."*

**0:45 Data.** *"This is real telemetry from NASA's SMAP satellite and the Curiosity rover, with anomalies labeled by experts."*

**1:15 Idea.** *"The LSTM reads the last 250 steps and predicts the next value. If reality is far from the prediction, something may be wrong. It never trains on the anomaly labels."*

**1:45 Live demo.**
1. Choose SMAP, `S-1`, **LSTM + NASA windows**. Point to the orange band and the red mark.
2. Switch Detector to **z-score baseline**: *"The simple rule misses this one."*
3. Switch back, open **Replay**, press **Play**. *"This replays recorded data. The thresholds were computed from the whole file."*
4. Choose MSL, `T-12`: *"The same method on the Curiosity rover."*

**3:15 Results.** Open **Overall results**: *"The baseline raises 974 false alarms. We find 66 of 104 anomalies with only 11. We checked this on 3 separately trained models, and all three agree."*

**4:00 Limits.** Choose SMAP, `P-1`: *"Here we miss all three. On recall we are still below NASA's paper: 64% against 80%."*

**4:30 Close.** *"Next we would try longer predictions and more seeds. The same idea could be tried on other machines that produce sensor data."*

---

## 9. Questions judges may ask

| Question | Answer |
|---|---|
| Why an LSTM? | The data is a sequence, and an LSTM remembers earlier steps. |
| Why not a fixed limit? | It cannot see context. The z-score finds only 23% of contextual anomalies. |
| Did you train on the anomalies? | No labels are used in training. They are used for scoring. We fixed one pruning bug after a first score, confirmed without labels. |
| Did you tune NASA windows on the test answers? | No. We used NASA's default settings and ran it once. To be fully honest: NASA chose those defaults on this same dataset. |
| What are "NASA windows"? | Instead of one threshold for the whole file, each stretch is judged against its own recent errors, as in NASA's code. |
| Why one model per channel? | Every sensor behaves differently. |
| Why is recall 64%, not higher? | We favor few false alarms. NASA's paper reaches 80% with a fuller setup. |
| Why below the paper? | The paper's full system differs in details, such as how predictions are made and combined. |
| Is it real time? | No. Replay shows recorded data. Live use needs a threshold based only on past data. |
| Why 104 and not 105? | P-2 is listed twice with overlapping ranges, so we merged it. |
| Are the numbers stable? | Yes, we trained 3 models with different random seeds. F1 was 0.73 to 0.75 every time. |
| Did combining the 3 models help? | No. The ensemble scored the same as one model. We report it anyway. |
| What is the accuracy? | Accuracy is misleading for rare events. A model that always says "normal" would look over 99% accurate. We use precision, recall and F1. |
| Does it explain the cause? | No. It says when to look, not what broke. |
| Did you use AI tools? | Answer truthfully: an AI coding assistant helped build it. Check your event's rules. |

### Never say these

- "It is better than NASA."
- "It detects in real time."
- "It has 86% accuracy." (85.7% is **precision**.)
- "It beats the baseline at everything." (It loses on point anomalies.)

---

## 10. Where everything is

Folder: `D:\Nasa-Spacecraft-Anomaly`

| File | Purpose |
|---|---|
| `app.py` | Dashboard |
| `src/check_data.py` | Checks the data |
| `src/train.py` | Trains the LSTMs |
| `src/detect.py` | Threshold, pruning and scoring logic |
| `src/evaluate.py` | Builds result tables and plots |
| `tests/` | Automatic tests |
| `results/` | Scores, predictions and plots (`seed_stability.csv`: the 3-seed check) |
| `README.md` | Technical summary |

## 11. Final checklist

- [ ] I can explain the project in 30 seconds
- [ ] I know precision, recall and F1
- [ ] I know both anomaly types
- [ ] I remember: 66 of 104 found, 11 false alarms, against 974 for the baseline
- [ ] I practiced the demo three times
- [ ] I have a backup video or screenshots
- [ ] I can state three limits honestly
