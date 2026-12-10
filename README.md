# Tissue Harmonic Imaging with k-Wave

This project implements the proposed 2D full-wave tissue harmonic imaging workflow using k-Wave-Python. The backend generates linear or nonlinear propagation data through a scattering tissue phantom, then performs RF filtering, DAS reconstruction, B-mode log compression, image quality evaluation, and pressure/B/A studies. It includes a React dashboard for parameter selection, visual comparison, signal/spectrum inspection, and JSON export. Use Python 3.11–3.13; k-Wave's current NumPy constraints do not support Python 3.14.

The reproducible analysis notebook is [US_Tissue_Harmonic_Imaging.ipynb](US_Tissue_Harmonic_Imaging.ipynb). Open it in Google Colab with a GPU runtime and run the cells from top to bottom. It contains a standalone copy of the UI's k-Wave engine and does not need the project folder or import backend code. It runs the paired linear/nonlinear control and proposal sweeps, then exports report figures, metrics, full-channel RF, and a downloadable ZIP. The notebook is designed to run in Colab; no local simulation is required. Keep the inline engine synchronized with `backend/app/kwave_engine.py` if the UI simulation is changed later.

## Run locally

In PowerShell window one:

```powershell
cd backend
py -3.13 -m venv .venv-gpu
.venv-gpu\Scripts\Activate.ps1
python -m pip install -r requirements-gpu.txt
python run.py
```

In PowerShell window two:

```powershell
cd frontend
npm install
npm run dev
```

Open http://127.0.0.1:5173. The dashboard defaults to GPU mode. This machine has an RTX 3050 GPU; the GPU requirements install CuPy plus the CUDA runtime/NVRTC components. See [backend/README.md](backend/README.md) for details.
