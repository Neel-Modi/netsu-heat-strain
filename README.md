# Netsu: heat-strain warnings from a screenless wristband

Netsu is our DS 440 capstone project at Penn State (fall 2026). The idea is a wristband with no screen that tells an outdoor worker when their heat strain is rising and what to do about it, like taking a break or stopping to cool down. It isn't a medical device and it doesn't diagnose anything.

It was a team project. This repo has the code and the Google Colab notebooks behind the results in our final paper. The band itself, the worker app and the supervisor dashboard are only designs, so they aren't in here.

## What the model does

Every minute the model answers one question: will this person have a heat event in the next 30 minutes? We count a heat event when core temperature reaches 38.5 C, or when the session was stopped because the person couldn't go on.

The model never sees core temperature. It gets 17 inputs that a wristband could measure. Seven come from heart rate, seven from lower-arm skin temperature, and three describe the environment (air temperature, humidity and whether a sun lamp was on). Each input only uses the current minute and earlier ones.

Our working model is gradient boosting with a monotone rule. We call it GBm. It's scikit-learn's HistGradientBoostingClassifier (depth 5, learning rate 0.1, 300 trees), set up so that predicted risk can't go down when heart rate, skin temperature, air temperature, humidity or sun go up. We compare it with logistic regression (B4, our baseline) and plain gradient boosting (GB). A second step turns the risk score into the band's four alert levels (Attention, Break soon, Stop work, Buddy check) with a 10-minute hold between alerts.

We always train and test on different people. The alert cutoff is set on the training people only, which is what a real band would have to do. The main test splits the 40 people into five folds, and ten reshuffles give 11 splits in total.

## Data

We don't store the two public datasets here. The code downloads each file and stops if its MD5 doesn't match.

| Dataset | What it is | Licence | Download |
|---|---|---|---|
| PROSPIE (Loughborough University) | Measured lab data with one row per minute. 40 people, 155 sessions of walking in a climate chamber, with rectal core temperature, heart rate and lower-arm skin temperature | CC BY-NC 4.0 | https://doi.org/10.17028/rd.lboro.26076577.v1 (file: https://ndownloader.figshare.com/files/47227096, MD5 `cdbdb0795d3c5d2923d199466513c163`) |
| D'Lugos CORE cycling dataset | 24 adults cycling for 60 minutes in the heat, with rectal temperature and a CORE chest sensor. We only use it as an outside test, never for training | CC BY 4.0 | https://doi.org/10.6084/m9.figshare.29120024.v1 (file: https://ndownloader.figshare.com/files/54711737, MD5 `01214bfc835215fe1a5d3f5da1e9ad52`) |

Our group also built synthetic files on top of PROSPIE. They aren't in this repo, because they are derived from PROSPIE (CC BY-NC 4.0). The notebooks and tests that use them expect these names and paths.

| File | What it is | Used by |
|---|---|---|
| `data/Sythetic_Master-V1.csv` | A jittered copy of every PROSPIE session, plus 42 firefighter sessions that pair core temperature from a public firefighter dataset (Mauvieux et al., CC BY 4.0) with sensor values from PROSPIE sessions | Netsu_12a |
| `data/synthetic_V3_time_series/netsu_prospie_real_plus_extended_8h.csv` | Every measured PROSPIE minute, with each session continued to 8 hours by a simulation | Netsu_19, tests |
| `data/synthetic_V3_time_series/netsu_prospie_extended_30min_labels.csv` | The 30-minute labels that came with that file. We make our own labels and only use these in a test | tests |
| `data/synthetic_v2/netsu_synthetic_prospie_8h.csv` | 12 fully simulated 8-hour sessions, each built on one PROSPIE person's body data | Netsu_13b, Netsu_19, tests |

Netsu_12a, 13b and 19 add these rows to the training data. A synthetic row always stays with the PROSPIE person it came from, so it can't end up in a test fold. Without the files those three notebooks can't be run, and the tests that need them are skipped. With them, in Colab, they go in a folder called `Netsu_data` in your Google Drive. The simulated minutes haven't been checked against real multi-hour recordings, so we only use them to test the pipeline and the alert logic.

## Repo layout

| Folder | Contents |
|---|---|
| `src/` | Data loading, features, models, benchmark, alert logic and the time-to-event model |
| `notebooks/` | The Colab notebooks, Netsu_01 to Netsu_19 |
| `tests/` | Smoke tests and tests for the synthetic data loader |

## Setup

You need Python 3.10 to 3.13 (the pinned numpy doesn't have a build for newer versions).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Running it

The tests take about 30 seconds, plus the first download of PROSPIE.

```bash
OMP_NUM_THREADS=1 python -m pytest tests -v -s
```

In Windows PowerShell, run `$env:OMP_NUM_THREADS=1` first and then the pytest line without the prefix. The tests check a few numbers we reported, for example that logistic regression on our first test setup still gives AUROC 0.860 with 56% false alarms.

Each notebook runs by itself. Open it in Google Colab and choose Runtime > Run all. It installs scikit-learn 1.6.1, writes the helper files it needs (the same ones as in `src/`), downloads the data and reproduces a reference result before reporting anything new. Results are saved to Google Drive, so if Colab disconnects you can Run all again and it skips what's finished. We ran the gradient boosting with one CPU thread, because the trees come out slightly different with more threads. Netsu_04 and Netsu_09 need a GPU runtime, and Netsu_04 has to run before Netsu_09.

| Notebook | What it's for |
|---|---|
| Netsu_01 | A first look at the data and four simple baselines (first test setup) |
| Netsu_04 | 20 model types tuned the same way (first test setup). This is why we kept boosting |
| Netsu_07 | The final test setup and the main comparison, plus the first work bout, the other-group test, clothing and the cycling check |
| Netsu_08 | How the band behaves: alert levels, the hold and needless alerts per 8-hour shift |
| Netsu_09 | Does CatBoost, XGBoost, LightGBM, EBM or TabICLv2 beat GBm? |
| Netsu_10 | Changes aimed at the weak spots, and the heart-rate dropout test |
| Netsu_11 | A time-to-event model, so that Stop work comes closer to the event |
| Netsu_12a, 12b | Exploratory runs with synthetic training rows, training size, alert budgets and inputs added or removed |
| Netsu_13a, 13b | GBm settings chosen per fold, new inputs, session weights and limits on input interactions |
| Netsu_14, 15 | Band settings chosen by rule, hysteresis, training with sensor dropout and a personal adapter |
| Netsu_19 | Training with the synthetic 8-hour data, plus a benchmark on simulated minutes |

The numbers skip because we left out the notebooks that the final paper doesn't use.

## Main results

This table averages the 11 splits of the same 40 people. In the matched column every model's cutoff is reset so that all three warn 80% of event sessions at least 15 minutes ahead, which makes the false alarms comparable. A false alarm is an alert in a session that had no heat event.

| Model | AUROC | Warned 15+ min ahead | Median warning (min) | False alarms, matched 80% | False alarms, cutoff from training people |
|---|---|---|---|---|---|
| B4 logistic regression | 0.825 | 80.3% | 31.4 | 62.1% | 61% |
| Gradient boosting (GB) | 0.825 | 81.3% | 31.5 | 50.9% | 50% |
| Monotone gradient boosting (GBm) | 0.835 | 80.3% | 32.5 | 40.9% | 40% |

At the same 80% warning rate, GBm raised a false alarm in 41% of sessions without a heat event, compared with 62% for logistic regression, and it had fewer false alarms in all 11 splits. Its median warning was 33 minutes. Through the band's alert logic it gave 4.24 needless alerts per 8-hour shift against 6.01 for logistic regression. After that we tested 17 planned changes over two rounds, each with a rule written down before the run. None of them was confirmed, so we kept GBm as it is.

## Limitations

The sample is small. With 40 people, one session without an event moves a false-alarm rate by about 2 points, and all 11 splits reuse the same people. We have no untouched test set, so the main result may be a little optimistic. Everything was recorded in a lab, nobody reacted to an alert, and heart rate came from chest monitors or a finger sensor, not from a wrist. The sessions only last one to two hours, so the per-shift numbers are lab rates scaled to 8 hours, and we can't test our target of fewer than one needless alert per shift on this data. The model also missed the 80% warning target on a new work protocol, and it warned only 54% of event sessions in impermeable suits compared with 88% in coveralls.

## Licence

The code is under the MIT licence (see `LICENSE`). The datasets keep their own licences. PROSPIE is CC BY-NC 4.0, so it can't be used commercially, and the cycling dataset is CC BY 4.0. The synthetic files are built from PROSPIE, so CC BY-NC 4.0 applies to them too. None of the data is included here.

## Citing the data

G. Havenith, S. Davey, V. Downie, K. Griggs, and V. Richmond, "Dataset for 'Prediction of core body temperature from multiple variables' and 'The physiological strain index does not reliably identify individuals at risk of reaching a thermal tolerance limit' (PROSPIE project)," Loughborough Univ., v1, 2024, doi: 10.17028/rd.lboro.26076577.v1.

B. C. McLaughlin, J. T. Aguilera, and A. C. D'Lugos, "Validity of the CORE wearable sensor during constant-load cycling exercise in the heat," J. Therm. Biol., vol. 132, Art. no. 104241, 2025, doi: 10.1016/j.jtherbio.2025.104241.

A. D'Lugos, "Validity of the CORE wearable sensor during constant-load cycling exercise in the heat.xlsx," figshare, v1, 2025, doi: 10.6084/m9.figshare.29120024.v1.

B. Mauvieux, A. Markov, S. Besnard, Y. Touitou, and B. J. Edwards, "Circadian timing and heat stress in firefighters," Mendeley Data, v1, 2025, doi: 10.17632/7ghxcsd9sz.1.
