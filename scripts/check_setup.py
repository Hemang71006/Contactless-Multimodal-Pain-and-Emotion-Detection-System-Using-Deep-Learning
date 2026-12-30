"""Offline setup checks. Does not open a camera or train models."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
from data_path import data_root

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".venv/mpl"))

import cv2
import mediapipe
import numpy as np
import pyarrow.feather as feather
import pandas
import scipy
import sklearn
import plotly
import streamlit
import ipykernel


def check():
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Run with the project virtual environment")
    print("Python", sys.version.split()[0], "OpenCV", cv2.__version__, "MediaPipe", mediapipe.__version__)
    if not os.environ.get("PAIN_DATA_ROOT") and not (ROOT / "data/local-root.txt").exists():
        print("Environment OK. Google Drive storage selected. Local dataset checks skipped.")
        print("See data/README.md for dataset locations and setup.")
        return
    RAW = data_root() / "raw"
    for cohort, expected in (("young_adults", 18), ("older_adults", 7)):
        path = RAW / "silver" / cohort / (cohort + ".feather")
        table = feather.read_table(path, columns=["subject","PainLevel","bvp","hr","temperature","eda","timestamp_ns"])
        people = len(table["subject"].unique())
        labels = table.num_rows - table["PainLevel"].null_count
        if people != expected or not labels:
            raise ValueError(f"Unexpected participant count or empty labels in {cohort}")
        print(cohort, people, "people,", table.num_rows, "rows,", labels, "non-null ratings")
    for name in ("10-gt", "8-gt"):
        folder = RAW / "ubfc" / name
        ref = np.loadtxt(folder / "gtdump.xmp", delimiter=",")
        if ref.ndim != 2 or ref.shape[1] != 4 or not np.isfinite(ref).all():
            raise ValueError(f"Check reference format for {name}")
        video = cv2.VideoCapture(str(folder / "vid.avi"))
        try:
            frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = video.get(cv2.CAP_PROP_FPS)
            if not video.isOpened() or frames < 2 or fps <= 0:
                raise ValueError(f"Cannot open {name}")
            for idx in (0, frames//2, frames-1):
                video.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = video.read()
                if not ok or frame.size == 0:
                    raise ValueError(f"Cannot decode {name} at frame {idx}")
            print(name, frames, "frames,", fps, "nominal FPS,", len(ref), "reference samples,", round((ref[-1,0]-ref[0,0])/1000,2), "reference seconds")
        finally:
            video.release()
    print("Dataset file checks passed. Signal alignment and model accuracy remain untested.")


if __name__ == "__main__":
    check()
