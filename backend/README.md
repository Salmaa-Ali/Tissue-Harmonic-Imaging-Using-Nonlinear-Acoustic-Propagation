# K-Wave full-wave simulation API

The API runs a full-wave 2D k-Wave-Python solver. It builds a reproducible heterogeneous soft-tissue phantom with speckle, point targets, and an anechoic cyst; transmits a pulsed array waveform; records element-wise RF; filters the fundamental and second-harmonic bands; performs receive DAS, Hilbert envelope detection, and 50 dB log compression; and reports cyst contrast, CNR, axial/lateral FWHM, and peak sidelobe level. The Study action sweeps pressure (0.5–2.5 MPa) and B/A (5–10).

## Install and run

```powershell
cd backend
py -3.13 -m venv .venv-gpu
.venv-gpu\Scripts\Activate.ps1
python -m pip install -r requirements-gpu.txt
python run.py
```

This installs k-Wave-Python, CuPy, and the CUDA runtime/NVRTC/cuFFT components; the project defaults to GPU mode. The local RTX 3050 has a CUDA 12.2-capable driver. CPU remains selectable in the dashboard. Jobs run asynchronously and can be polled at `GET /api/jobs/{id}`. Results are downloadable as JSON.

The grid and time step are fixed in `app/kwave_engine.py` to resolve the second harmonic over the supported frequency range. Adjust them only with a convergence and Nyquist check. Larger grids and the 10-run parameter study can take substantial time on CPU.
