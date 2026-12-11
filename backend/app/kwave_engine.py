"""Full-wave 2D tissue-harmonic imaging pipeline backed by k-Wave-Python.

The model uses a heterogeneous soft-tissue phantom, pulsed linear-array
transmission, element RF recording, matched f0/2f0 filtering, DAS, and ROI/PSF
metrics. k-Wave is the propagation engine; there is deliberately no synthetic
fallback because that would make the reported results ambiguous.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.signal.windows import tukey


@dataclass(frozen=True)
class Config:
    pressure_mpa: float = 1.5
    bona: float = 7.0
    f0_mhz: float = 2.5
    mode: str = "nonlinear"
    seed: int = 17
    elements: int = 32
    nx: int = 272
    nz: int = 400
    dx_mm: float = 0.08
    dz_mm: float = 0.08
    sound_speed: float = 1540.0
    density: float = 1050.0
    attenuation_db_cm_mhz: float = 0.5
    attenuation_power: float = 1.2
    device: str = "gpu"

    @classmethod
    def from_dict(cls, data):
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


def _db(a, dr=50.0):
    peak = max(float(np.max(a)), 1e-12)
    return np.clip(20 * np.log10(np.maximum(a / peak, 1e-6)), -dr, 0)


def _phantom(c):
    x = (np.arange(c.nx) - (c.nx - 1) / 2) * c.dx_mm
    z = np.arange(c.nz) * c.dz_mm + 3.0
    rng = np.random.default_rng(c.seed)
    # Weak pixel-scale impedance variations create fully developed speckle.
    density = np.full((c.nx, c.nz), c.density, dtype=np.float32)
    sound = np.full((c.nx, c.nz), c.sound_speed, dtype=np.float32)
    density *= (1 + rng.normal(0, 0.012, density.shape)).astype(np.float32)
    sound *= (1 + rng.normal(0, 0.002, sound.shape)).astype(np.float32)
    points = [(0.0, 13.0, 1.16), (-2.0, 18.0, 1.12), (2.0, 22.0, 1.14)]
    for px, pz, contrast in points:
        ix, iz = np.argmin(abs(x - px)), np.argmin(abs(z - pz))
        density[max(0, ix-1):ix+2, max(0, iz-1):iz+2] *= contrast
    # 5 mm anechoic inclusion: larger than the point-spread width so the
    # interior ROI is separated from the lesion boundary echoes.
    cx, cz, radius = 0.0, 16.5, 2.5
    cyst = (x[:, None] - cx)**2 + (z[None, :] - cz)**2 <= radius**2
    # Anechoic means remove the local impedance scatterers while matching the
    # surrounding mean material; a severe impedance step would create a bright
    # reflective shell instead of a dark, non-scattering lesion.
    density[cyst] = c.density
    sound[cyst] = c.sound_speed
    return x, z, density, sound, cyst, (cx, cz, radius), points


def _run_kwave(c, nonlinear):
    if c.device == "gpu":
        # Keep CuPy's compiled-kernel cache inside the project environment.
        # This also works in locked-down environments where the user profile
        # cache directory is not writable.
        os.environ.setdefault("CUPY_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".cupy_cache"))
        try:
            import cupy as cp
            count = cp.cuda.runtime.getDeviceCount()
            if count < 1:
                raise RuntimeError("CuPy is installed, but it cannot see an NVIDIA CUDA device.")
        except ImportError as exc:
            raise RuntimeError("GPU mode needs CuPy. Install backend/requirements-gpu.txt in the backend environment.") from exc
        except Exception as exc:
            if isinstance(exc, RuntimeError):
                raise
            raise RuntimeError(f"GPU initialization failed: {exc}") from exc
    try:
        from kwave.kgrid import kWaveGrid
        from kwave.kmedium import kWaveMedium
        from kwave.ksource import kSource
        from kwave.ksensor import kSensor
        from kwave.kspaceFirstOrder import kspaceFirstOrder
    except ImportError as exc:
        raise RuntimeError("k-Wave-Python is required. Install backend requirements and restart the API.") from exc

    x, z, density, sound, cyst, cyst_geometry, points = _phantom(c)
    # Grid is indexed (lateral x, depth z). At the supported 3 MHz maximum,
    # spacing 0.08 mm gives just over three samples per 2f0 wavelength.
    dx, dz = c.dx_mm * 1e-3, c.dz_mm * 1e-3
    grid = kWaveGrid([c.nx, c.nz], [dx, dz])
    cfl = 0.18
    dt = cfl * min(dx, dz) / (c.sound_speed * 1.03)
    t_end = 2 * (z[-1] * 1e-3) / c.sound_speed + 8e-6
    nt = int(np.ceil(t_end / dt)) + 1
    grid.setTime(nt, dt)

    # Array is placed near the shallow edge. The same aperture transmits and
    # receives, with per-element RF retained for subsequent DAS processing.
    array_z = 8
    aperture_width = min(c.elements * 2, c.nx - 24)
    element_ix = np.round(np.linspace((c.nx-aperture_width)/2,
                                      (c.nx+aperture_width)/2-1, c.elements)).astype(int)
    source_mask = np.zeros((c.nx, c.nz), dtype=bool)
    source_mask[element_ix, array_z] = True
    sensor = kSensor(mask=source_mask.copy())
    t = np.arange(nt) * dt
    f0 = c.f0_mhz * 1e6
    cycles = 4
    duration = cycles / f0
    pulse = np.zeros(nt, dtype=np.float32)
    nburst = min(nt, int(duration / dt))
    # A Hann taper suppresses artificial 2f0 energy from the finite source
    # burst, keeping the matched linear control a clean harmonic baseline.
    pulse[:nburst] = (c.pressure_mpa * 1e6 * np.sin(2*np.pi*f0*t[:nburst])
                      * tukey(nburst, alpha=1.0)).astype(np.float32)
    src = kSource()
    src.p_mask = source_mask
    src.p = np.tile(pulse, (c.elements, 1))
    src.p_mode = "additive"
    medium = kWaveMedium(
        sound_speed=sound, density=density,
        alpha_coeff=c.attenuation_db_cm_mhz,
        alpha_power=c.attenuation_power,
        BonA=c.bona if nonlinear else None,
    )
    output = kspaceFirstOrder(grid, medium, src, sensor,
                              backend="python", device=c.device,
                              pml_size=16, pml_inside=False, quiet=True)
    rf = np.asarray(output["p"], dtype=np.float32)
    if rf.shape[0] != c.elements and rf.shape[1] == c.elements:
        rf = rf.T
    if rf.shape[0] != c.elements:
        raise RuntimeError(f"Unexpected k-Wave RF shape {rf.shape}; expected {c.elements} channels")
    return x, z, cyst, cyst_geometry, points, element_ix, rf, dt


def _das(rf, element_x, x, z, dt, f0, dz_mm, array_z):
    fs = 1 / dt
    nyquist = fs / 2
    bands = {}
    for name, center in (("fundamental", f0), ("harmonic", 2*f0)):
        low, high = center * 0.68, center * 1.32
        if high >= nyquist:
            raise ValueError("Grid time step is too large to resolve the second harmonic")
        sos = butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
        bands[name] = sosfiltfilt(sos, rf, axis=-1).astype(np.float32)
    xx, zz = np.meshgrid(x * 1e-3, z * 1e-3, indexing="ij")
    elem_m = element_x * 1e-3
    # Grid z coordinates include the 3 mm image-origin offset. The source is
    # at the physical depth z[0] + array_z*dz, so remove the full coordinate.
    z_rel = zz - (z[0] * 1e-3 + array_z * dz_mm * 1e-3)
    # All transmit elements are fired with equal delay: broadside plane-wave
    # transmission has a depth-only transmit travel time. Receive time remains
    # element-specific below.
    tx = np.broadcast_to(z_rel, xx.shape)
    images = {}
    for name, channels in bands.items():
        image = np.zeros(xx.shape, np.float32)
        for ei, ex in enumerate(elem_m):
            rx = np.sqrt(z_rel**2 + (xx-ex)**2)
            sample = (tx + rx) / 1540.0 / dt
            lo = np.floor(sample).astype(np.int64)
            frac = sample - lo
            ok = (lo >= 0) & (lo + 1 < channels.shape[1])
            values = np.zeros(xx.shape, np.float32)
            values[ok] = channels[ei, lo[ok]] * (1-frac[ok]) + channels[ei, lo[ok]+1] * frac[ok]
            image += values
        images[name] = np.abs(hilbert(image / len(elem_m), axis=1))
    return bands, images


def _fwhm(v, spacing):
    return _main_lobe_width(v, spacing, 0.5)


def _main_lobe_width(v, spacing, fraction):
    if not v.size:
        return 0.0
    center = int(np.argmax(v))
    threshold = float(v[center]) * fraction
    left = right = center
    while left > 0 and v[left - 1] >= threshold:
        left -= 1
    while right + 1 < len(v) and v[right + 1] >= threshold:
        right += 1
    return float((right - left + 1) * spacing)


def _metrics(env, x, z, cyst, point, points):
    cx, cz, radius = (0.0, 16.5, 2.5)
    rr = (x[:, None]-cx)**2 + (z[None, :]-cz)**2
    # Use the cyst interior, excluding the bright boundary, and a depth-matched
    # annular background. Remove point targets from the background ROI.
    cyst_roi = rr <= (0.5*radius)**2
    bg = (rr >= (1.6*radius)**2) & (rr <= (1.9*radius)**2)
    for px, pz, _ in points:
        bg &= (x[:, None]-px)**2 + (z[None, :]-pz)**2 > 0.75**2
    a, b = env[cyst_roi], env[bg]
    ma, mb = float(np.mean(a)+1e-12), float(np.mean(b)+1e-12)
    ix, iz = np.argmin(abs(x-point[0])), np.argmin(abs(z-point[1]))
    # Restrict PSF profiles to the selected point target so another target
    # elsewhere in the image cannot inflate the measured width.
    ax0, ax1 = max(0,iz-30), min(len(z),iz+31)
    lx0, lx1 = max(0,ix-40), min(len(x),ix+41)
    axial = env[ix, ax0:ax1]
    lateral = env[lx0:lx1, iz]
    local = env[lx0:lx1, ax0:ax1]
    peak = max(float(np.max(local)), 1e-12)
    # Exclude the central main lobe through its nearest -6 dB samples.
    half = peak * 0.5
    main = np.flatnonzero(lateral >= half)
    side = lateral.copy()
    if main.size:
        side[max(0,int(main[0])-1):min(side.size,int(main[-1])+2)] = 0
    psl = 20*np.log10(max(float(np.max(side)),1e-12)/peak)
    return {"cr_db": round(float(20*np.log10(ma/mb)), 2),
            "cnr": round(float(abs(mb-ma)/np.sqrt(np.var(a)+np.var(b)+1e-12)), 3),
            "axial_fwhm_mm": round(_fwhm(axial, z[1]-z[0]), 3),
            "lateral_fwhm_mm": round(_fwhm(lateral, x[1]-x[0]), 3),
            "axial_width_20db_mm": round(_main_lobe_width(axial, z[1]-z[0], 0.1), 3),
            "lateral_width_20db_mm": round(_main_lobe_width(lateral, x[1]-x[0], 0.1), 3),
            "psl_db": round(float(psl),2)}


def _simulate(c):
    started = time.perf_counter()
    nonlinear = c.mode == "nonlinear"
    x, z, cyst, cg, points, elem_ix, rf, dt = _run_kwave(c, nonlinear)
    elem_x = x[elem_ix]
    filtered, env = _das(rf, elem_x, x, z, dt, c.f0_mhz*1e6, c.dz_mm, 8)
    metrics = {key: _metrics(env[key], x, z, cyst, points[0], points) for key in env}
    # Exclude the transmit burst/direct source coupling. The first useful
    # backscatter arrives after the round-trip to the shallow image boundary.
    echo_start = min(rf.shape[-1] - 1, int(2.5e-6 / dt))
    echo_rf = rf[:, echo_start:]
    band_rms = {key: float(np.sqrt(np.mean(values[:, echo_start:].astype(np.float64)**2)))
                for key, values in filtered.items()}
    spectrum = np.mean(np.abs(np.fft.rfft(echo_rf, axis=-1)), axis=0)
    freq = np.fft.rfftfreq(echo_rf.shape[-1], dt)
    # Channel RF and spectra are downsampled only for dashboard transport.
    fstep = max(1, len(freq)//900)
    return {
        "config": c.__dict__, "x_mm": x.tolist(), "z_mm": z.tolist(),
        "images_db": {k: _db(v).T.tolist() for k,v in env.items()},
        "rf": {"time_us": (np.arange(rf.shape[1])*dt*1e6).tolist(),
               "channel_positions_mm": elem_x.tolist(),
               "channels": rf.tolist()},
        "spectrum": {"frequency_mhz": (freq[::fstep]/1e6).tolist(),
                     "magnitude_db": _db(spectrum)[::fstep].tolist(),
                     "f0_mhz":c.f0_mhz,"harmonic_mhz":2*c.f0_mhz},
        "phantom":{"cyst":list(cg),"points":points},"metrics":metrics,
        "band_rms_pa": band_rms,
        "runtime_seconds":round(time.perf_counter()-started,2),
        "engine":"k-Wave-Python full-wave 2D solver",
        "rf_sample_rate_mhz":round(1/dt/1e6,3),
    }


def run_simulation(data):
    c=Config.from_dict(data)
    if c.mode not in {"linear","nonlinear"}: raise ValueError("mode must be linear or nonlinear")
    if not .5 <= c.pressure_mpa <= 2.5 or not 5 <= c.bona <= 10 or not 1.5 <= c.f0_mhz <= 3:
        raise ValueError("Parameters must be pressure 0.5–2.5 MPa, B/A 5–10, and f0 1.5–3 MHz")
    if c.device not in {"cpu","gpu"}: raise ValueError("device must be cpu or gpu")
    key=json.dumps(c.__dict__,sort_keys=True)
    return _cached(key)


@lru_cache(maxsize=4)
def _cached(key): return _simulate(Config.from_dict(json.loads(key)))


def run_experiments(data):
    base=Config.from_dict({**data,"mode":"nonlinear"})
    # The linear medium is exactly amplitude-scalable with transmit pressure.
    # Reuse one matched linear RF acquisition as the baseline for both sweeps.
    linear_base = run_simulation(Config(**{**base.__dict__, "mode":"linear"}).__dict__)
    pressures=[.5,1.,1.5,2.,2.5]
    bonas=[5.,6.25,7.5,8.75,10.]
    def sweep_row(key, value):
        c=Config(**{**base.__dict__,key:value})
        result=run_simulation(c.__dict__)
        linear_scale = c.pressure_mpa / base.pressure_mpa
        linear_rf = np.asarray(linear_base["rf"]["channels"],dtype=np.float32) * linear_scale
        linear_harmonic_rms = linear_base["band_rms_pa"]["harmonic"] * linear_scale
        excess_rms = _harmonic_excess_rms(result["rf"]["channels"], linear_rf,
                                          result["rf"]["time_us"], c.f0_mhz*1e6)
        gain_db = 20*np.log10((result["band_rms_pa"]["harmonic"]+1e-20) /
                              (linear_harmonic_rms+1e-20))
        return {"value":value,**result["metrics"]["harmonic"],
                "harmonic_rms_pa":result["band_rms_pa"]["harmonic"],
                "linear_harmonic_rms_pa":linear_harmonic_rms,
                "harmonic_gain_db":round(float(gain_db),2),
                "nonlinear_excess_rms_pa":round(float(excess_rms),3)}
    return {"pressure":[sweep_row("pressure_mpa",p) for p in pressures],
            "bona":[sweep_row("bona",b) for b in bonas]}


def run_comparison(data):
    """Matched linear/nonlinear acquisition to verify harmonic generation."""
    base = Config.from_dict(data)
    linear = run_simulation(Config(**{**base.__dict__, "mode": "linear"}).__dict__)
    nonlinear = run_simulation(Config(**{**base.__dict__, "mode": "nonlinear"}).__dict__)
    fundamental_gain = 20*np.log10((nonlinear["band_rms_pa"]["fundamental"]+1e-20) /
                                    (linear["band_rms_pa"]["fundamental"]+1e-20))
    harmonic_gain = 20*np.log10((nonlinear["band_rms_pa"]["harmonic"]+1e-20) /
                                 (linear["band_rms_pa"]["harmonic"]+1e-20))
    harmonic_excess = _harmonic_excess_rms(
        nonlinear["rf"]["channels"], linear["rf"]["channels"],
        nonlinear["rf"]["time_us"], base.f0_mhz*1e6)
    return {
        **nonlinear,
        "comparison": {
            "linear": {key: linear[key] for key in ("rf", "spectrum", "images_db", "metrics", "band_rms_pa")},
            "fundamental_gain_db": round(float(fundamental_gain), 2),
            "harmonic_gain_db": round(float(harmonic_gain), 2),
            "harmonic_excess_rms_pa": round(float(harmonic_excess), 3),
            "harmonic_excess_db_vs_linear": round(float(20*np.log10(
                (harmonic_excess+1e-20)/(linear["band_rms_pa"]["harmonic"]+1e-20))),2),
            "harmonic_rms_linear_pa": linear["band_rms_pa"]["harmonic"],
            "harmonic_rms_nonlinear_pa": nonlinear["band_rms_pa"]["harmonic"],
        },
    }


def _harmonic_excess_rms(nonlinear_rf, linear_rf, time_us, f0):
    """RMS of the matched nonlinear-minus-linear receive RF in the 2f0 band."""
    time_s = np.asarray(time_us,dtype=np.float64) * 1e-6
    dt = float(time_s[1]-time_s[0])
    fs = 1.0/dt
    center = 2.0*f0
    sos = butter(4,[center*.68,center*1.32],btype="bandpass",fs=fs,output="sos")
    nonlinear_band = sosfiltfilt(sos,np.asarray(nonlinear_rf,dtype=np.float32),axis=-1)
    linear_band = sosfiltfilt(sos,np.asarray(linear_rf,dtype=np.float32),axis=-1)
    echo_start = min(nonlinear_band.shape[-1]-1,int(2.5e-6/dt))
    residual = nonlinear_band[:,echo_start:] - linear_band[:,echo_start:]
    return float(np.sqrt(np.mean(residual.astype(np.float64)**2)))
