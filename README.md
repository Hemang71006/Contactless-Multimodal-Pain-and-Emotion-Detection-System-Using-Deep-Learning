# Contactless Multimodal Pain and Emotion Detection System Using Deep Learning

This research project studies facial expressions, camera-based heart rate estimation (rPPG) and physiological signals associated with pain. The repository currently includes environment checks and data preparation utilities. Model training and live inference are planned.

## Datasets

| Dataset | Planned use |
| --- | --- |
| FER2013 | Classify seven facial expression categories from images. |
| UBFC-rPPG | Compare camera-based heart rate estimates with synchronized pulse oximeter readings. |
| SILVER-Pain | Evaluate how wearable signals relate to reported pain across participants. |
| PhysioPain v4 | Train and evaluate physiological pain classification baselines. |

Evaluate each component on its own labeled data. Separate recordings from different participants cannot establish the accuracy of a combined contactless pain detector.

## Windows setup

Use Python 3.12. From the repository root, run the following commands. Skip environment creation and installation if already configured.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/check_setup.py
```

Without a configured dataset path, the setup script checks the environment only. See the [dataset guide](data/README.md) for archive names and cloud preparation instructions.
