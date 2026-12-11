# ASL Fingerspelling Recognition System (ONNX Runtime CPU)

Real-time, offline-capable American Sign Language (ASL) fingerspelling recognition system (`A–Z`) powered by **MediaPipe Hand Landmarker**, **PyTorch MLP & GRU models exported to ONNX**, **ONNX Runtime CPU**, **OpenCV Multi-Threaded Desktop UI**, **Zero-Rerun Loopback MJPEG Streamlit Web App**, **Hybrid Bigram-Viterbi + Online NLP Word Alignment**, and **Windows SAPI5 Text-to-Speech**.

---

## Key Highlights

- **26-Letter Static + Dynamic Split:**
  - **24 Static Letters (`A–I, K–Y`):** Classified from 97-D scale-invariant geometric + coordinate hand features using a PyTorch MLP (`models/static_classifier.onnx`, `274 KB`).
  - **2 Dynamic Letters (`J, Z` + `NONE` rejection):** Classified from time-ordered `(25, 90)` trajectory tensors using a PyTorch GRU (`models/dynamic_classifier.onnx`, `460 KB`), gated by a palm-normalized motion detector and handshape clue filter.
- **Two Real-Time Application Interfaces:**
  - **Native Desktop App (`run standalone.bat`):** Multi-threaded `_AsyncFrameGrabber` + `_AsyncRecognitionWorker` + 1 ms Windows multimedia timer (`winmm.timeBeginPeriod(1)`) keeps webcam video locked at ~30 FPS while recognition executes asynchronously with instant hotkeys and pre-warmed SAPI5 speech.
  - **Streamlit Web App (`run app.bat`):** Uses a `TCP_NODELAY` loopback MJPEG + JSON HTTP preview server (`app/camera/preview_server.py`) so live video streams cleanly at 25–30 FPS without Streamlit DOM rerun stalls across Live Recognition, Dataset Collection, and Settings & Diagnostics.
- **Signing-Hand Isolation & Grace Period:**
  - Supports `Right`, `Left`, or `Auto` signing-hand tracking across up to 2 detected hands with mirror calibration and configurable hand-loss grace period (`500 ms` default).
- **6-State Automatic Letter Commitment:**
  - `WAITING -> CANDIDATE -> DWELL -> COMMITTED -> RELEASE_REQUIRED -> WAITING_AGAIN` with 1–2 frame flicker tolerance and repeated double-letter support (`HELLO`, `BOOK`, `APPLE`) via release/cosine-transition checks.
- **Hybrid Name-Safe NLP Word Alignment:**
  - Binary-cached `symspellpy` Bigram-Viterbi (`~0.60 s` warm load) + consonant-skeleton + ASL-confusion-aware edit distance locally, paired with optional non-blocking online **LanguageTool + Datamuse** proper-noun verification.

---

## Model Performance & Analytics

| Model | Evaluation Split | Samples | Accuracy | High-Conf Accuracy (`>= 0.85`) | Coverage (`>= 0.85`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Static MLP (24 classes)** | Validation | 8,238 | **99.38%** | **99.78%** | 98.94% |
| **Static MLP (24 classes)** | Held-Out Test | 678 | **94.40%** | **98.22%** | 91.30% |
| **Static MLP (24 classes)** | Controlled Real-World Eval | 4,439 | **84.41%** | **94.72%** | 79.41% |
| **Dynamic GRU (`J, Z, NONE`)** | Validation | 106 | **100.00%** | **100.00%** | 100.00% |
| **Dynamic GRU (`J, Z, NONE`)** | Held-Out Test | 72 | **100.00%** | **100.00%** | 100.00% |

### Training & Validation Accuracy vs. Epochs
![Training and Validation Accuracy vs. Epochs](analytics/01_training_validation_accuracy_vs_epochs.png)

### 26-Class Normalized Confusion Matrix
![Normalized Confusion Matrix Heatmap](analytics/03_confusion_matrix_normalized_heatmap.png)

### ONNX vs. PyTorch CPU Inference Latency
![ONNX vs Original Model Inference Latency](analytics/08_onnx_vs_original_inference_latency.png)

*(All 10 evaluation plots—including Loss Curves, Class-wise Precision/Recall/F1, Multi-Class ROC/AUC, Precision–Recall Curves, GRU Sequence Length Sensitivity, Box Plot Latency Distribution, and Ablation Study—are available in [`analytics/`](analytics/).)*

---

## Quick Start: Download ZIP, Setup & Run (Windows 10/11)

This repository includes the trained `.onnx` classifiers and MediaPipe `hand_landmarker.task` model so you can run immediately after installing Python runtime dependencies.

### Prerequisites
- **Windows 10 / 11 (64-bit)** with a webcam
- **Python 3.11 or 3.12 (64-bit)** installed on your PC  
  *(Recommended: [Python 3.12.9 Windows 64-bit](https://www.python.org/downloads/release/python-3129/) — check **"Add Python to PATH"** during setup, or install via `winget install -e --id Python.Python.3.12`)*

### Step 1: Download & Extract
- Click **Code -> Download ZIP** on GitHub (or run `git clone https://github.com/balajipriyan16/ASL-Fingerspelling-ONNX-model.git`).
- Extract the ZIP to a short local folder such as `C:\ASL-Fingerspelling\` *(avoid extracting deep inside OneDrive so paths stay short)*.

### Step 2: Run One-Time Setup
- Double-click **`setup.bat`** inside the extracted folder.
- `setup.bat` automatically:
  1. Locates Python 3.12 / 3.11 (or `uv`) and creates a local `.venv\` virtual environment.
  2. Installs all runtime packages from `requirements-runtime.txt` (`opencv-python`, `mediapipe`, `onnxruntime`, `streamlit`, `symspellpy`, `rapidfuzz`, `pyttsx3`, `pydantic`).
  3. Initializes Streamlit settings cleanly so startup never prompts for email.
  4. Verifies all imports, MediaPipe `hand_landmarker.task`, and both `.onnx` models.
- Wait for **`[SUCCESS] Setup complete!`**, then press any key to close the window.

### Step 3: Launch the Application
Choose either interface:

- **Recommended — Standalone Desktop App (Lowest Latency, 30 FPS):**  
  Double-click **`run standalone.bat`**
- **Browser Web App (Live + Dataset Collection + Settings UI):**  
  Double-click **`run app.bat`** *(opens automatically at `http://127.0.0.1:8501`)*

*(If Windows Defender SmartScreen prompts on first click, select **More info -> Run anyway**.)*

---

## Desktop Keyboard Controls (`run standalone.bat`)

| Key | Action |
| --- | --- |
| `Space` | Insert space & finalize current word for NLP alignment |
| `Backspace` | Delete last character |
| `Enter` | Finish current word & inspect NLP suggestions |
| `Tab` | Accept top NLP suggestion for last word |
| `N` | Mark last word as custom name / proper noun |
| `U` | Undo last edit or committed letter |
| `C` | Clear entire text buffer |
| `S` | Speak recognized text aloud via offline Windows SAPI5 TTS |
| `H` | Cycle Signing Hand (`Right` -> `Left` -> `Auto`) |
| `M` | Toggle webcam mirror preview (`ON` / `OFF`) |
| `Esc` / `Q` | Quit application cleanly |

---

## Repository Structure

```text
├── setup.bat                      # One-time setup: creates .venv, installs deps, verifies models
├── run standalone.bat             # Launches Native 30 FPS OpenCV Desktop App
├── run app.bat                    # Launches Streamlit Web App (http://127.0.0.1:8501)
├── .gitignore
├── pyproject.toml
├── requirements-runtime.txt       # Windows CPU runtime dependencies (no PyTorch/CUDA needed)
├── requirements-dev.txt           # Lint & test dependencies (pytest, ruff)
├── requirements-training.txt      # WSL2 PyTorch training dependencies
├── .streamlit/config.toml
├── app/                           # Core application runtime source code
│   ├── desktop_app.py             # Multi-threaded Native Desktop entry point
│   ├── streamlit_app.py           # 3-page Streamlit entry point
│   ├── camera/                    # Async capture worker, frame buffer, loopback MJPEG/JSON server
│   ├── components/                # Reusable Streamlit controls, text/status views, zero-rerun HUD
│   ├── dataset_collection/        # Static/dynamic webcam sample recording, review & export
│   ├── feature_extraction/        # Canonical normalization + 97-D geometric & (25, 90) temporal features
│   ├── hand_tracking/             # MediaPipe HandLandmarker wrapper, tracker & smoother
│   ├── pages/                     # Live Fingerspelling, Dataset Collection, Settings & Diagnostics
│   ├── recognition/               # Static MLP ONNX, Dynamic GRU ONNX, motion gate, 6-state machine
│   ├── services/                  # Config schema, logging, model manifest validation
│   ├── speech/                    # Non-blocking Windows SAPI5 TTS worker
│   ├── text_builder/              # Thread-safe text buffer, Bigram-Viterbi + online NLP advisor
│   └── utils/                     # OpenCV skeleton drawing & 1 ms Windows high-resolution timer
├── configs/                       # default_config.json, feature_config.json, labels.json
├── models/                        # Deployed ONNX models, MediaPipe .task & v1.0.0 baseline backup
├── analytics/                     # 10 model evaluation plots & latency benchmark charts
├── Papers/                        # Complete technical reference & IEEE research paper (.txt / .docx)
├── training/                      # WSL2 PyTorch models, trainers, evaluators & ONNX exporter
├── dataset/                       # Directory placeholders (.gitkeep) & dataset_manifest.json
├── scripts/                       # WSL2 setup/training shell scripts & desktop helper
├── docs/                          # Environment, dataset & WSL2 training guides
└── tests/                         # Unit & integration test suites
```

---

## Running Tests & Development Checks

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m ruff check app tests training
.\.venv\Scripts\python.exe -m pytest -q
```

For optional WSL2 PyTorch model retraining and ONNX re-export, see [`docs/training_wsl.md`](docs/training_wsl.md) and [`scripts/setup_wsl.sh`](scripts/setup_wsl.sh).

---

## Troubleshooting

- **`setup.bat` says Python 3.11/3.12 not found:** Install 64-bit Python 3.12 (`winget install -e --id Python.Python.3.12`), ensure **Add Python to PATH** is checked, open a new terminal/Explorer window, and re-run `setup.bat`.
- **Camera fails to open:** Check Windows **Settings -> Privacy & security -> Camera** permissions, close other apps using the webcam (Zoom/Teams/OBS), or adjust `device_index` under **Settings & Diagnostics** in `run app.bat`.
- **Streamlit asks for email or hangs on startup:** `setup.bat` and `run app.bat` auto-create `%USERPROFILE%\.streamlit\credentials.toml` and pass `--server.fileWatcherType none` to keep startup fast.
