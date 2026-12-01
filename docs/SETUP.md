# Current application setup

The Gradio application now lives at the repository root. Run commands from that folder. The root README was kept unchanged at the owner's request; its hosted/ paths and old Flask launcher instructions describe the earlier layout.

## Hosted app

The live Hugging Face Space continues to run independently. This package does not change it. Keep the Space's existing README metadata when deploying there. The GitHub README is not a replacement for that Space configuration.

## Local app

Use Python 3.12 and a separate virtual environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Open the URL printed in the terminal. Local inference uses your hardware; it does not borrow the Space's ZeroGPU allocation. PyTorch must support your device. First model downloads can take time.

## Trained adapters

Use WRITING_ADAPTER for Qwen, WRITING_ARM2_ADAPTER for Ministral, and WRITING_ARM2_MODEL_REVISION for its training base revision. Supply HF_TOKEN through your environment or Space Secrets if the adapter repos are private. The existing Space settings are not downloaded with source code.

The included models/ai_detector.joblib is the saved detector, not an LLM adapter. Clone with Git LFS installed and run git lfs pull.

WRITING_DEMO_SCORE=1 displays a simulated value between 28 and 33. The measured classifier score remains in the result's score field; demo_score is separate. Leave this variable unset or use 0 for measured-score mode.

## Training utilities and tests

Detector data preparation and training scripts are kept in scripts/. Their optional dependencies are in requirements/detector.txt. Existing training data and LLM adapters are not bundled here.

Install pytest, then run python -m pytest tests/test_hosted.py -q from the repo root. These tests use injected rewrite services; they do not establish LLM output quality.
