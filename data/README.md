# Dataset guide

Keep datasets in Google Drive and use temporary cloud runtime storage for extraction. Keep participant records, model checkpoints and credentials outside Git.

| Drive folder | Archive | Contents or purpose |
| --- | --- | --- |
| FER2013 | `FER2013.zip` | 35,887 facial images across seven expression classes. Preserve the training and test splits. |
| PhysioPain v4 | `PhysioPain-v4.zip` | Physiological pain classification. Check signal units and label definitions before training. |
| SILVER-Pain | `silver.zip` | Wearable signals and pain ratings from 25 participants. |
| [PEMF](https://doi.org/10.3758/s13428-022-01992-4) | `Clips.zip`, `Pictures.zip`, `PEMF_Database.xlsx` and supplementary files | Observer ratings and matched clips from 68 people. Group all versions of one identity together when splitting. |
| UBFC-rPPG | `Copy of DATASET_1.zip` and `Copy of DATASET_2.zip_01.zip` through `Copy of DATASET_2.zip_04.zip` | Face videos paired with reference pulse data. |

Set `PAIN_DATA_ROOT` to the absolute path of a temporary data directory in the cloud runtime. The current preparation scripts cover SILVER-Pain and UBFC-rPPG.

## SILVER-Pain v3

[Open release](https://data.mendeley.com/datasets/m38f8ydn49/3) · [Authors' processing code](https://github.com/straybird16/SILVER-pain) · CC BY 4.0. Cite Xie et al., SILVER-Pain Dataset, Mendeley Data, v3, doi:10.17632/m38f8ydn49.3. Document any transformations.

In the cloud runtime, place the existing Drive archive at `<data root>/downloads/silver.zip`. On the first run execute `python scripts/extract_silver.py` from the repository root. It checks the archive while unpacking and refuses to overwrite existing files. Local archive SHA-256 for this download (a local fingerprint, not a publisher signature):

```
c5deebceef6f8cb92a4e9e45a533abd04fa6c54d88a5b954ca469ce2db327e53
```

Use the Feather file in each folder under `<data root>/raw/silver/`. The CSV is a second representation of the same table. Do not concatenate the two.

| Cohort | Participants | Signal rows | Non-null PainLevel rows |
| --- | ---: | ---: | ---: |
| young_adults | 18 | 3,007,059 | 4,390 |
| older_adults | 7 | 554,400 | 259 |

The open files contain wearable signals and ratings. There is no raw face video. Inspect the cohort readmes before aligning signals. Missing ratings do not mean zero pain. Never fill gaps across participants, trials or recording segments. Treat the different wearable devices as a potential confound in age comparisons.

## UBFC-rPPG

[University archive](https://doi.org/10.25666/H586803T) · [Author page and citation](https://sites.google.com/view/ybenezeth/ubfcrppg). Cite Bobbia et al., Unsupervised skin tissue segmentation for remote photoplethysmography, doi:10.1016/j.patrec.2017.10.017.

In a cloud runtime only, run `python scripts/ubfc_archive.py` for the two DATASET_1 sample pairs. This reads only the necessary ZIP ranges, validates each new file by ZIP CRC and saves approximately 3.07 GB. Keep at least 4 GB free. Original files are under `<data root>/raw/ubfc/{10-gt,8-gt}/`.

- `vid.avi` contains the camera recording.
- `gtdump.xmp` contains comma-separated milliseconds, heart rate, SpO2 and contact PPG, in that order.

Use the contact waveform and timestamps to evaluate pulse estimates after alignment. Video FPS is nominal. These recordings have no pain or general emotion labels. The two pairs are for software checks and cannot support a population accuracy claim.
