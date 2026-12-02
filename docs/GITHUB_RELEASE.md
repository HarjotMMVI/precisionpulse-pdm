# Publishing PrecisionPulse PdM to GitHub

Follow these steps from inside your `precisionpulse-pdm` folder (Windows PowerShell):

## 1. Initialize Git & Commit Cleanly
`.gitignore` is already configured to exclude `.venv/`, `__pycache__/`, `data/raw/`, and local `.db`/`.joblib` binaries.

```powershell
git init
git branch -M main
git add .
git status   # verify .venv/ is NOT listed
git commit -m "feat: PrecisionPulse PdM v3.0 — SCADA console, DSP/ONNX pipeline, PyTorch 1D-CNN Colab trainer, ESP32 edge kit"
```

## 2. Create a New Repo on GitHub & Push
1. Go to `https://github.com/new` and create a public repo named `precisionpulse-pdm` (leave README/.gitignore unchecked).
2. Connect and push:
   ```powershell
   git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/precisionpulse-pdm.git
   git push -u origin main
   ```

## 3. Make the Repo Stand Out to Recruiters
- Take 2 clean dark-mode screenshots of the bespoke SCADA console (`http://localhost:8000/`) and save them in `docs/screenshots/` (then embed them in `README.md`).
- Record a **60–90 second Loom / screen video** switching machines, toggling faults, showing the FFT spike + Swagger API + ONNX benchmark, and link it at the top of `README.md`.
- Check the **Actions** tab on GitHub—`.github/workflows/ci.yml` will automatically run `ruff` and `pytest` and show a green build badge.
