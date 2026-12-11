# Dataset Guide & Public Dataset Registry

## 1. Primary Public Datasets

### A. Google - American Sign Language Fingerspelling Recognition (Kaggle)
- **URL:** https://www.kaggle.com/competitions/asl-fingerspelling
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Size:** ~40 GB (`train_landmarks/` Parquet files + `train.csv` with `participant_id` and `phrase`)
- **Format:** Pre-extracted MediaPipe Holistic landmarks per frame across fingerspelled phrases.
- **Role in this Project:**
  - Primary public source for **signer-tracked temporal landmark sequences**, especially useful for dynamic gestures (**J** and **Z**) and signer-independent validation splits (`participant_id`).
  - Because labels are phrase-level (not frame-by-frame letter timestamps), preprocessing scripts extract/filter usable segments and pair them with our custom webcam dynamic sequences recorded via the Dataset Collection page.

#### How to Download
Option 1 — Web Browser:
1. Sign in to Kaggle and open https://www.kaggle.com/competitions/asl-fingerspelling
2. Click **Join Competition** / accept rules.
3. Download the dataset archive (or specific `train_landmarks` shards + `train.csv` if space-limited) and note the folder path on your PC.

Option 2 — Kaggle CLI (after placing `kaggle.json` in `~/.kaggle/` or `%USERPROFILE%\.kaggle\`):
```bash
kaggle competitions download -c asl-fingerspelling -p dataset/public/google_asl_fingerspelling
```

---

### B. Kaggle ASL Alphabet Dataset (Static Baseline)
- **URL:** https://www.kaggle.com/datasets/grassknoted/asl-alphabet
- **Format:** Static RGB images (`200x200`) across 29 folders (`A–Z`, `del`, `nothing`, `space`).
- **Role in this Project:**
  - Useful for bootstrapping the **24 static classes** (`A–I, K–Y`) after extracting MediaPipe 21-hand landmarks.
  - **CRITICAL:** Static `J` and `Z` folders in this dataset MUST be excluded from dynamic training—static images cannot represent dynamic movement.
  - **Leakage Warning:** Images within each class are visually consecutive frames from very few recording conditions. Never rely solely on random splits of this dataset as proof of real-world generalization; always validate on separate signers/sessions.

---

### C. Mendeley ASL Dataset (Cross-Dataset Evaluation)
- **URL:** https://data.mendeley.com/
- **Role in this Project:** Optional multi-signer static image validation after verifying exact DOI, class names, and license.

---

### D. Custom Webcam Dataset (Built-in Streamlit Dataset Collection Page)
- Stored under `dataset/custom/static/<LETTER>/` and `dataset/custom/dynamic/<J|Z>/` with full session metadata (`dataset/metadata/recording_sessions.csv`).
- Split strictly by `session_id` / `participant_id` to prevent train/validation/test leakage.
