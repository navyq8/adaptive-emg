# Adaptive EMG

How much does an eight-electrode armband need to relearn when someone puts it back on? This small Python experiment tests whether **nine labeled gestures** can restore performance after the band moves.

![The original profile classified 308 out of 480 gestures correctly after a refit. A fresh profile classified 425 correctly.](calibration.svg)

A fresh profile improved accuracy for **7 of 8 wearers** in the refit group. Each person performed three examples each of rock, paper and scissors to calibrate. The benchmark scored later repetitions.

## Try it locally

Open [index.html](index.html) in a browser after downloading the repository. The offline simulator lets you rotate eight synthetic channels, adjust signal gain and recalibrate a gesture classifier.

Python 3.9 or newer works without third-party packages. The first command uses synthetic waveforms to show how the classifier works. The second runs the offline tests.

```sh
python3 emg.py
python3 -m unittest -v
```

## Reproduce the experiment

The [Myo Dataset](https://github.com/michidk/myo-dataset/tree/7457b02307cb6db6e41792153017654ecd833ddd) stays outside this repository. The benchmark verifies the names and contents of all 1,890 EMG files before reporting scores. The integration test runs when `MYO_DATA` points to the pinned recordings.

```sh
git clone https://github.com/michidk/myo-dataset.git ../myo-dataset
git -C ../myo-dataset checkout --detach 7457b02307cb6db6e41792153017654ecd833ddd
export MYO_DATA="../myo-dataset/dataset"
python3 benchmark.py "$MYO_DATA"
python3 -m unittest -v
```

| Armband | Calibration source | Wearers | Test trials | Accuracy | Macro F1 |
|---|---|---:|---:|---:|---:|
| First fitting | Other wearers | 13 | 780 | 66.15% | 0.5917 |
| First fitting | Personal profile | 13 | 780 | **86.67%** | **0.8551** |
| Refit | Other wearers | 8 | 480 | 56.46% | 0.5067 |
| Refit | Original personal profile | 8 | 480 | 64.17% | 0.6052 |
| Refit | Fresh personal profile | 8 | 480 | **88.54%** | **0.8789** |

Compare methods **within each fitting**. Only eight people returned for the second fitting. Each method sees the same 60 test trials per person within a fitting. Accuracy and three-class macro F1 are calculated per person and then averaged equally across people.

## How it works

```mermaid
flowchart TD
  A["240 samples on 8 channels"] --> B["Center each channel and compute log RMS"]
  B --> C["Subtract the mean across electrodes"]
  C --> D{"Calibration or test?"}
  D -- Calibration --> E["Average three trials per gesture"]
  D -- Test --> F["Measure distance to each gesture center"]
  E --> F
  F --> G["Choose the nearest gesture"]
```

1. **Separate the recordings.** Use repetitions 0–2 of each gesture in block 1 for the original profile and block 4 for recalibration. Test on blocks 2–3 and 5–6, respectively. The comparison model pools only the block 1 calibration trials of the other 12 people.
2. **Measure muscle activity.** Take the center 240 samples of each trial. Remove the mean of each electrode, calculate its root mean square amplitude, then subtract the channel average of the log amplitudes. This preserves the relative signal strength across electrodes when overall gain changes.
3. **Classify one trial at a time.** Average the eight features for each gesture. The nearest centroid by Euclidean distance wins. Each recording contributes one prediction.

## Scope

This is a standalone calibration baseline from my EMG hand-control work. The [related Kaggle model comparison](https://www.kaggle.com/code/navyq8/emg-hand-gestures-40-keras-models-compared) is a separate experiment and may require access. All results above come from [the local benchmark](benchmark.py).

The trials are already segmented and always contain a known gesture. The classifier cannot identify rest or an unfamiliar movement. These results measure offline classification only. Live control, sensor drift during wear and hardware response remain untested here.
