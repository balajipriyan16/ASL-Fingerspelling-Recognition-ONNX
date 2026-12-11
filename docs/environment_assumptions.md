# Environment Assumptions & Hardware Notes

## Development & Runtime (Windows)
- **OS:** Windows 10 / 11 x64
- **Python Version (Runtime & Dev `.venv`):** Python **3.12.x** (managed cleanly via `uv` into `.venv`).
  - *Why 3.12 instead of 3.13?* Although global host Python is `3.13.5`, Google MediaPipe prebuilt Windows wheels target Python 3.9–3.12 (`cp312`). Using Python 3.12 inside `.venv` and inside the portable Windows bundle guarantees reliable MediaPipe Hand Landmarker support without C++/Bazel compilation.
- **CPU Inference:** ONNX Runtime (`onnxruntime`) with `CPUExecutionProvider` only — no PyTorch or CUDA required on the target demonstration laptop.
- **Offline Speech:** Windows SAPI5 via `pyttsx3` / `pywin32`, running in a non-blocking worker thread.
- **Offline NLP Word Alignment:** `symspellpy` + `rapidfuzz` using bundled English frequency lexicons and ASL-confusion-aware edit weighting (no internet or PyTorch required).

## Training Environment (WSL2 Ubuntu)
- **OS:** WSL2 Ubuntu (x86_64)
- **GPU Detected on Host:** NVIDIA GeForce RTX 5060 (8151 MiB VRAM) — PyTorch CUDA will be used in WSL2 when available, with automatic CPU fallback.
- **Training Dependencies:** Isolated in `requirements-training.txt` (PyTorch, PyArrow, Scikit-learn, Matplotlib, ONNX, ONNXScript).

## Writable User Data Separation
- During Windows portable deployment, logs, temporary state, and user-recorded datasets are stored under a writable user directory (`%LOCALAPPDATA%\ASLFingerspelling`) rather than assuming write access to the installation directory.
