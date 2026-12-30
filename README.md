# Contactless Multimodal Pain and Emotion Detection System Using Deep Learning

This research project studies facial expressions, camera-based heart rate estimation (rPPG) and physiological signals associated with pain. The repository includes a webcam face tracker, environment checks and data preparation utilities. An experimental rPPG mode estimates pulse. Emotion and pain estimation are planned.

## Datasets

| Dataset | Planned use |
| --- | --- |
| FER2013 | Classify seven facial expression categories from images. |
| PEMF | Test facial pain expression transfer between pressure and laser using observer emotion ratings. |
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

## Webcam preview

From the project root on Windows, download Google's Face Landmarker model once if it is missing, then start the preview.

```powershell
if (!(Test-Path trained_models/face_landmarker.task)) {
    curl.exe -fL https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task -o trained_models/face_landmarker.task
}
.\.venv\Scripts\python.exe -m src.camera
```

Face the camera in even lighting. The preview tracks one face and outlines the forehead and both cheeks. Left and right refer to the person facing the camera. The overlay shows elapsed capture time, processing FPS and the number of usable regions. Press **Q** or **Esc** to quit.

The tracker samples mean RGB inside each polygon before drawing the overlay. It skips tiny or out-of-frame regions and clears all samples when tracking is lost. Frames stay in memory. The default preview shows tracking only.

- Use `--camera 1` to select another camera.
- Use `--check` to process 60 frames without opening a window and print detection counts.
- Run `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` for offline tests without webcam access.

## Experimental webcam pulse (rPPG)

After setting up the webcam model above, run the following from the project root.

```powershell
.\.venv\Scripts\python.exe -m src.camera --pulse
```

Use steady lighting, keep one face visible and hold still for 15 seconds. The preview updates the pulse estimate once per second. Press **Q** or **Esc** to stop. No frames or pulse readings are saved.

The estimator compares pairs of regions over shared timestamps in the last 15 seconds. It uses [POS](https://doi.org/10.1109/TBME.2016.2609282), a 0.7–3 Hz bandpass and an FFT. Short gaps up to 0.30 seconds may be interpolated. Losing one cheek does not erase the other histories. Complete tracking loss, a long capture interruption or rejection of every region restarts collection.

| Display | Meaning |
| --- | --- |
| Good | Two concentrated peaks agree within 5 BPM. |
| Est. ~ BPM | Low confidence. Two weaker peaks agree within 3 BPM, reinforce one another and have similar timing in all three parts of the window. |
| Last | A previous strong value with its age, shown for up to 3 seconds during weak signal. It is excluded from current estimates. |
| -- | Insufficient evidence. Hold still, avoid flicker and check the full face is in view. |

Brightness alone does not guarantee a usable signal. Periodic motion and shared light fluctuations can still produce false estimates. These thresholds are experimental and have not been validated against a reference pulse sensor.
