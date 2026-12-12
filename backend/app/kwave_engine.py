"""Full-wave 2D tissue-harmonic imaging pipeline backed by k-Wave-Python.

The model uses a heterogeneous soft-tissue phantom, pulsed linear-array
transmission, element RF recording, matched f0/2f0 filtering, DAS, and ROI/PSF
metrics. k-Wave is the propagation engine; there is deliberately no synthetic
fallback because that would make the reported results ambiguous.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import gzip
import hashlib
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
    tx_mode: str = "focused"
    focus_x_mm: float = 0.0
    focus_z_mm: float = 20.0
    phantom_mode: str = "full"
    device: str = "gpu"

    @classmethod
    def from_dict(cls, data):
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


def _db(a, dr=50.0):
    peak = max(float(np.max(a)), 1e-12)
    return np.clip(20 * np.log10(np.maximum(a / peak, 1e-6)), -dr, 0)


@lru_cache(maxsize=8)
def _reference_speckle_field(seed):
    """Fixed physical random scatterer field (sigma=0.08 mm) independent of grid spacing."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    x_ref = np.arange(-12.0, 12.001, 0.02, dtype=np.float64)
    z_ref = np.arange(2.5, 36.001, 0.02, dtype=np.float64)
    sigma_cells = 0.08 / 0.02
    d_field = gaussian_filter(rng.normal(0.0, 1.0, (len(x_ref), len(z_ref))), sigma=sigma_cells)
    c_field = gaussian_filter(rng.normal(0.0, 1.0, (len(x_ref), len(z_ref))), sigma=sigma_cells)
    d_field = (d_field / max(float(np.std(d_field)), 1e-12) * 0.012).astype(np.float32)
    c_field = (c_field / max(float(np.std(c_field)), 1e-12) * 0.002).astype(np.float32)
    return x_ref, z_ref, d_field, c_field


def _add_physical_point_target(density, x, z, px, pz, contrast, dx_mm, dz_mm, sigma_pt=0.08):
    """Add a fixed physical-size Gaussian point target conserving integrated 2D contrast."""
    r2 = (x[:, None] - px) ** 2 + (z[None, :] - pz) ** 2
    mask = r2 <= (3.5 * sigma_pt) ** 2
    w = np.exp(-0.5 * r2[mask] / (sigma_pt ** 2))
    ref_area = 0.08 * 0.08
    w_norm = w * (ref_area / (max(float(np.sum(w)), 1e-12) * dx_mm * dz_mm))
    density[mask] *= (1.0 + (contrast - 1.0) * w_norm).astype(np.float32)


@lru_cache(maxsize=8)
def _phantom_cached(nx, nz, dx_mm, dz_mm, sound_speed, density_val, seed, phantom_mode):
    from scipy.interpolate import RegularGridInterpolator
    x = (np.arange(nx) - (nx - 1) / 2) * dx_mm
    z = np.arange(nz) * dz_mm + 3.0
    density = np.full((nx, nz), density_val, dtype=np.float32)
    sound = np.full((nx, nz), sound_speed, dtype=np.float32)
    if phantom_mode == "point_only":
        points = [(0.0, 21.5, 1.25)]
        _add_physical_point_target(density, x, z, *points[0], dx_mm, dz_mm)
        cx, cz, radius = 0.0, 17.5, 2.0
        cyst = np.zeros_like(density, dtype=bool)
        return x, z, density, sound, cyst, (cx, cz, radius), points
    x_ref, z_ref, d_field, c_field = _reference_speckle_field(seed)
    xx, zz = np.meshgrid(x, z, indexing="ij")
    pts = np.column_stack([xx.ravel(), zz.ravel()])
    d_interp = RegularGridInterpolator((x_ref, z_ref), d_field, bounds_error=False, fill_value=0.0)(pts).reshape(density.shape)
    c_interp = RegularGridInterpolator((x_ref, z_ref), c_field, bounds_error=False, fill_value=0.0)(pts).reshape(sound.shape)
    density *= (1.0 + d_interp).astype(np.float32)
    sound *= (1.0 + c_interp).astype(np.float32)
    points = [(-2.0, 12.0, 1.20), (0.0, 21.5, 1.25), (2.0, 25.5, 1.20)]
    for px, pz, contrast in points:
        _add_physical_point_target(density, x, z, px, pz, contrast, dx_mm, dz_mm)
    cx, cz, radius = 0.0, 17.5, 2.0
    cyst = (x[:, None] - cx)**2 + (z[None, :] - cz)**2 <= radius**2
    density[cyst] = density_val
    sound[cyst] = sound_speed
    return x, z, density, sound, cyst, (cx, cz, radius), points


def _phantom(c):
    return _phantom_cached(c.nx, c.nz, c.dx_mm, c.dz_mm, c.sound_speed, c.density, c.seed, c.phantom_mode)


def _run_kwave(c, nonlinear):
    if c.device == "gpu":
        # Keep CuPy's compiled-kernel cache inside the project environment.
        # This also works in locked-down environments where the user profile
        # cache directory is not writable.
        cache_dir = (Path(__file__).resolve().parents[1] / ".cupy_cache") if "__file__" in globals() else Path.cwd() / ".cupy_cache"
        os.environ.setdefault("CUPY_CACHE_DIR", str(cache_dir))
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

    # Array is placed near the shallow edge at a fixed physical depth (0.64 mm
    # from the grid origin) and fixed physical aperture (7.68 mm) so grid
    # convergence tests preserve the exact physical transducer geometry.
    array_z = max(4, int(round(0.64 / c.dz_mm)))
    aperture_width = min(int(round(7.68 / c.dx_mm)), c.nx - 24)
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
    if c.tx_mode not in {"plane", "focused"}:
        raise ValueError("tx_mode must be 'plane' or 'focused'")
    if c.focus_z_mm <= z[array_z]:
        raise ValueError("focus_z_mm must be deeper than the array")
    elem_x_mm = x[element_ix]
    focus_dist = np.sqrt((elem_x_mm-c.focus_x_mm)**2 + (c.focus_z_mm-z[array_z])**2) * 1e-3
    delays = (float(np.max(focus_dist)) - focus_dist) / c.sound_speed if c.tx_mode == "focused" else np.zeros(c.elements)
    source_p = np.zeros((c.elements, nt), dtype=np.float32)
    pulse_t = np.arange(nt)
    for ei, delay in enumerate(delays):
        source_p[ei] = np.interp(pulse_t-delay/dt, pulse_t, pulse, left=0, right=0)
    # Preserve physical monopole source strength across dx for discrete 1-cell elements.
    source_p *= np.float32(0.08 / c.dx_mm)
    src = kSource()
    src.p_mask = source_mask
    src.p = source_p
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
    return x, z, cyst, cyst_geometry, points, element_ix, rf, dt, delays, array_z


def _gate_rf(rf, dt, mute_start_s=5.5e-6, echo_start_s=6.0e-6):
    """Smoothly mute direct transmit/lateral-wave coupling before echo arrival."""
    gated = rf.copy()
    i0 = max(0, int(mute_start_s / dt))
    i1 = min(gated.shape[-1], int(echo_start_s / dt))
    gated[:, :i0] = 0.0
    if i1 > i0:
        taper = 0.5 * (1.0 - np.cos(np.pi * np.arange(i1 - i0) / (i1 - i0)))
        gated[:, i0:i1] *= taper.astype(np.float32)
    return gated


def _das(rf, element_x, x, z, dt, f0, dz_mm, array_z, tx_delays, sound_speed=1540.0, cycles=4, x_indices=None):
    fs = 1 / dt
    nyquist = fs / 2
    bands = {}
    band_specs = (
        ("fundamental", f0 * 0.70, f0 * 1.30),
        ("harmonic", 2 * f0 * 0.78, 2 * f0 * 1.22),
    )
    for name, low, high in band_specs:
        if high >= nyquist:
            raise ValueError("Grid time step is too large to resolve the second harmonic")
        sos = butter(6, [low, high], btype="bandpass", fs=fs, output="sos")
        bands[name] = sosfiltfilt(sos, rf, axis=-1).astype(np.float32)
    x_eval = x if x_indices is None else x[x_indices]
    xx, zz = np.meshgrid(x_eval * 1e-3, z * 1e-3, indexing="ij")
    elem_m = element_x * 1e-3
    # Grid z coordinates include the 3 mm image-origin offset. The source is
    # at the physical depth z[0] + array_z*dz, so remove the full coordinate.
    z_rel = zz - (z[0] * 1e-3 + array_z * dz_mm * 1e-3)
    # Earliest transmit arrival (in seconds) for the configured plane or focused wavefront.
    tx = np.full(xx.shape, np.inf, dtype=np.float64)
    for ex, delay in zip(elem_m, tx_delays):
        tx = np.minimum(tx, delay + np.sqrt(z_rel**2 + (xx-ex)**2) / sound_speed)
    pulse_half_s = 0.5 * cycles / f0
    images = {}
    for name, channels in bands.items():
        image = np.zeros(xx.shape, np.float32)
        for ei, ex in enumerate(elem_m):
            rx = np.sqrt(z_rel**2 + (xx-ex)**2) / sound_speed
            sample = (tx + rx + pulse_half_s) / dt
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
    x_left = float(left)
    if left > 0 and v[left] > v[left - 1]:
        x_left -= (v[left] - threshold) / (v[left] - v[left - 1])
    x_right = float(right)
    if right + 1 < len(v) and v[right] > v[right + 1]:
        x_right += (v[right] - threshold) / (v[right] - v[right + 1])
    return float(max(0.0, x_right - x_left) * spacing)


def _psl_from_profile(lateral):
    """Compute peak sidelobe level (dB) and return main-lobe null/PSL indices."""
    from scipy.signal import find_peaks
    if not lateral.size:
        return 0.0, 0, None, None, None
    center = int(np.argmax(lateral))
    peak = max(float(lateral[center]), 1e-12)
    half = peak * 0.5
    main = np.flatnonzero(lateral >= half)
    side = lateral.copy()
    left_edge = int(main[0]) if main.size else center
    right_edge = int(main[-1]) if main.size else center
    if main.size:
        nulls, _ = find_peaks(-lateral)
        left_null = nulls[nulls < int(main[0])]
        right_null = nulls[nulls > int(main[-1])]
        if not left_null.size:
            left_null = nulls[nulls < center]
        if not right_null.size:
            right_null = nulls[nulls > center]
        if left_null.size:
            left_edge = int(left_null[-1])
        if right_null.size:
            right_edge = int(right_null[0])
        side[left_edge:right_edge + 1] = 0.0
    psl_idx = int(np.argmax(side)) if np.any(side > 0) else None
    psl_val = float(side[psl_idx]) if psl_idx is not None else 1e-12
    psl_db = float(20.0 * np.log10(max(psl_val, 1e-12) / peak))
    return psl_db, center, left_edge, right_edge, psl_idx


def _extract_psf_profiles(env, x, z, point, ax_half_mm=2.4, lat_half_mm=4.5):
    """Extract local axial and lateral PSF profiles around a point target using physical mm windows."""
    dx_mm = float(x[1] - x[0])
    dz_mm = float(z[1] - z[0])
    ix, iz = int(np.argmin(abs(x - point[0]))), int(np.argmin(abs(z - point[1])))
    half_ax = max(15, int(round(ax_half_mm / dz_mm)))
    half_lat = max(25, int(round(lat_half_mm / dx_mm)))
    ax0, ax1 = max(0, iz - half_ax), min(len(z), iz + half_ax + 1)
    lx0, lx1 = max(0, ix - half_lat), min(len(x), ix + half_lat + 1)
    local = env[lx0:lx1, ax0:ax1]
    rel_x, rel_z = np.unravel_index(int(np.argmax(local)), local.shape)
    pk_x, pk_z = lx0 + int(rel_x), ax0 + int(rel_z)
    axial = env[pk_x, ax0:ax1]
    lateral = env[lx0:lx1, pk_z]
    return x[lx0:lx1], z[ax0:ax1], lateral, axial, float(x[pk_x]), float(z[pk_z])


def _metrics(env, x, z, cyst_geometry, point, points):
    cx, cz, radius = cyst_geometry
    rr = (x[:, None]-cx)**2 + (z[None, :]-cz)**2
    # Use the cyst interior, excluding the boundary, and depth-matched lateral
    # background ROIs. Remove point targets from bg.
    cyst_roi = rr <= (0.65*radius)**2
    bg = ((np.abs(z[None, :]-cz) <= 0.65*radius)
          & (np.abs(x[:, None]-cx) >= 1.35*radius)
          & (np.abs(x[:, None]-cx) <= 2.15*radius))
    for px, pz, _ in points:
        bg &= (x[:, None]-px)**2 + (z[None, :]-pz)**2 > 0.75**2
    a, b = env[cyst_roi], env[bg]
    ma, mb = float(np.mean(a)+1e-12), float(np.mean(b)+1e-12)
    _, _, lateral, axial, _, _ = _extract_psf_profiles(env, x, z, point)
    psl, _, _, _, _ = _psl_from_profile(lateral)
    return {"cr_db": round(float(20*np.log10(ma/mb)), 2),
            "cnr": round(float(abs(mb-ma)/np.sqrt(np.var(a)+np.var(b)+1e-12)), 3),
            "axial_fwhm_mm": round(_fwhm(axial, z[1]-z[0]), 3),
            "lateral_fwhm_mm": round(_fwhm(lateral, x[1]-x[0]), 3),
            "axial_width_20db_mm": round(_main_lobe_width(axial, z[1]-z[0], 0.1), 3),
            "lateral_width_20db_mm": round(_main_lobe_width(lateral, x[1]-x[0], 0.1), 3),
            "psl_db": round(float(psl), 2)}


def _simulate(c):
    started = time.perf_counter()
    nonlinear = c.mode == "nonlinear"
    x, z, cyst, cg, points, elem_ix, rf, dt, tx_delays, array_z = _run_kwave(c, nonlinear)
    elem_x = x[elem_ix]
    rf_gated = _gate_rf(rf, dt)
    filtered, env = _das(rf_gated, elem_x, x, z, dt, c.f0_mhz*1e6, c.dz_mm, array_z, tx_delays, c.sound_speed)
    metrics = {key: _metrics(env[key], x, z, cg, points[1], points) for key in env}
    # Exclude the transmit burst/direct lateral coupling. The first useful
    # backscatter arrives after 6.0 us (approx 4.6 mm depth).
    echo_start = min(rf.shape[-1] - 1, int(6.0e-6 / dt))
    echo_rf = rf[:, echo_start:]
    band_rms = {key: float(np.sqrt(np.mean(values[:, echo_start:].astype(np.float64)**2)))
                for key, values in filtered.items()}
    # Welch PSD averaged across channels; unlike a peak-normalized FFT this
    # retains a physical power scale and reduces variance from the finite gate.
    from scipy.signal import welch
    nperseg = min(echo_rf.shape[-1], max(256, int(round(8e-6/dt))))
    freq, psd_channels = welch(echo_rf, fs=1/dt, axis=-1, nperseg=nperseg,
                               noverlap=nperseg//2, detrend="constant", scaling="density")
    psd = np.mean(psd_channels, axis=0)
    spectrum = np.sqrt(psd)
    # Exact transmitted waveform spectrum for verifying source leakage at 2f0.
    n_tx = int(round((4/(c.f0_mhz*1e6))/dt))
    tx_t = np.arange(n_tx)*dt
    tx = c.pressure_mpa*1e6*np.sin(2*np.pi*c.f0_mhz*1e6*tx_t)*tukey(n_tx, alpha=1.0)
    tx_freq = np.fft.rfftfreq(8*n_tx, dt)
    tx_psd = np.abs(np.fft.rfft(tx, n=8*n_tx))**2
    # Channel RF and spectra are downsampled only for dashboard transport.
    fstep = max(1, len(freq)//900)
    return {
        "config": c.__dict__, "x_mm": x.tolist(), "z_mm": z.tolist(),
        "images_db": {k: _db(v).T.tolist() for k,v in env.items()},
        "image_peak_pa": {k: float(np.max(v)) for k,v in env.items()},
        "rf": {"time_us": (np.arange(rf.shape[1])*dt*1e6).tolist(),
               "channel_positions_mm": elem_x.tolist(),
               "channels": rf.tolist()},
        "spectrum": {"frequency_mhz": (freq[::fstep]/1e6).tolist(),
                     "magnitude_db": _db(spectrum)[::fstep].tolist(),
                     "psd_pa2_per_hz": psd[::fstep].tolist(),
                     "transmit_frequency_mhz": (tx_freq/1e6).tolist(),
                     "transmit_psd_relative_db": _db(tx_psd, 80).tolist(),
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
    if c.phantom_mode not in {"full","point_only"}: raise ValueError("phantom_mode must be full or point_only")
    if not .5 <= c.pressure_mpa <= 2.5 or not 5 <= c.bona <= 10 or not 1.5 <= c.f0_mhz <= 3:
        raise ValueError("Parameters must be pressure 0.5–2.5 MPa, B/A 5–10, and f0 1.5–3 MHz")
    if c.device not in {"cpu","gpu"}: raise ValueError("device must be cpu or gpu")
    key=json.dumps(c.__dict__,sort_keys=True)
    return _cached(key)


_SIM_CACHE_DIR = Path(__file__).resolve().parents[1] / ".sim_cache"


def _disk_cache_path(kind, payload):
    raw = json.dumps({"kind": kind, "payload": payload}, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()[:24]
    return _SIM_CACHE_DIR / f"{kind}_{digest}.json.gz"


def _disk_cache_get(kind, payload):
    path = _disk_cache_path(kind, payload)
    if path.exists():
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def _disk_cache_set(kind, payload, result):
    try:
        _SIM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path = _disk_cache_path(kind, payload)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump(result, f)
    except Exception:
        pass


@lru_cache(maxsize=16)
def _cached(key): return _simulate(Config.from_dict(json.loads(key)))


def run_experiments(data, progress_cb=None):
    base = Config.from_dict({**data, "mode": "nonlinear"})
    cache_payload = {**base.__dict__}
    cached = _disk_cache_get("experiments", cache_payload)
    if cached is not None:
        if progress_cb:
            progress_cb(95, "Loaded cached parameter sweeps")
        return cached
    pressures = [.5, 1., 1.5, 2., 2.5]
    bonas = [5., 6.25, 7.5, 8.75, 10.]
    total_steps = len(pressures) + len(bonas)
    done_steps = 0

    def sweep_row(key, value):
        nonlocal done_steps
        c = Config(**{**base.__dict__, key: value})
        result = run_simulation(c.__dict__)
        linear_bona = base.bona if key == "bona" else c.bona
        linear = run_simulation(Config(**{**c.__dict__, "mode": "linear", "bona": linear_bona}).__dict__)
        linear_rf = np.asarray(linear["rf"]["channels"], dtype=np.float32)
        linear_harmonic_rms = linear["band_rms_pa"]["harmonic"]
        excess_rms = _harmonic_excess_rms(result["rf"]["channels"], linear_rf,
                                          result["rf"]["time_us"], c.f0_mhz * 1e6)
        gain_db = 20 * np.log10((result["band_rms_pa"]["harmonic"] + 1e-20) /
                                (linear_harmonic_rms + 1e-20))
        done_steps += 1
        if progress_cb:
            pct = 15 + int(75 * done_steps / total_steps)
            progress_cb(pct, f"Sweep {done_steps}/{total_steps} ({key}={value})")
        return {"value": value, **result["metrics"]["harmonic"],
                "harmonic_rms_pa": result["band_rms_pa"]["harmonic"],
                "linear_harmonic_rms_pa": linear_harmonic_rms,
                "harmonic_gain_db": round(float(gain_db), 2),
                "nonlinear_excess_rms_pa": round(float(excess_rms), 3)}

    out = {"pressure": [sweep_row("pressure_mpa", p) for p in pressures],
           "bona": [sweep_row("bona", b) for b in bonas]}
    _disk_cache_set("experiments", cache_payload, out)
    return out


def run_seed_repeats(data, seeds=(17, 29, 43)):
    """Paired independent-speckle repeats; report means, SDs, and t CIs."""
    from scipy.stats import t as student_t
    records=[]
    for seed in seeds:
        c=Config(**{**Config.from_dict(data).__dict__,"seed":int(seed)})
        paired=run_comparison(c.__dict__)
        records.append({"seed":int(seed),
                        "harmonic_excess_rms_pa":paired["comparison"]["harmonic_excess_rms_pa"],
                        "harmonic_gain_db":paired["comparison"]["harmonic_gain_db"],
                        "fundamental_gain_db":paired["comparison"]["fundamental_gain_db"],
                        "cr_fundamental_db":paired["metrics"]["fundamental"]["cr_db"],
                        "cr_harmonic_db":paired["metrics"]["harmonic"]["cr_db"],
                        "cnr_fundamental":paired["metrics"]["fundamental"]["cnr"],
                        "cnr_harmonic":paired["metrics"]["harmonic"]["cnr"]})
    summary={}
    for key in records[0]:
        if key=="seed": continue
        values=np.asarray([r[key] for r in records],dtype=float)
        mean=float(values.mean()); sd=float(values.std(ddof=1)) if len(values)>1 else 0.
        half=float(student_t.ppf(.975,len(values)-1)*sd/np.sqrt(len(values))) if len(values)>1 else float("nan")
        summary[key]={"mean":mean,"sd":sd,"ci95_low":mean-half,"ci95_high":mean+half}
    return {"records":records,"summary":summary,"n":len(records)}


def _smooth_grid_size(target, pml=16):
    """Smallest even integer >= target where n + 2*pml has prime factors <= 7 for fast cuFFT."""
    n = max(64, int(round(target)))
    n += n % 2
    while True:
        m = n + 2 * pml
        for p in (2, 3, 5, 7):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 2


def run_grid_convergence(data, spacings=(0.08, 0.06, 0.05, 0.04), return_images=False):
    """Paired linear/nonlinear grid study over the same physical field of view."""
    base = Config.from_dict(data)
    rows = []
    snapshots = []
    width_mm = base.nx * base.dx_mm
    depth_mm = base.nz * base.dz_mm
    lambda_2f0_mm = (base.sound_speed / (2.0 * base.f0_mhz * 1e6)) * 1e3
    for spacing in spacings:
        nx = _smooth_grid_size(width_mm / spacing)
        nz = _smooth_grid_size(depth_mm / spacing)
        c = Config(**{**base.__dict__, "nx": nx, "nz": nz, "dx_mm": spacing, "dz_mm": spacing})
        cfl = 0.18
        dt_s = cfl * (spacing * 1e-3) / (base.sound_speed * 1.03)
        try:
            paired = run_comparison(c.__dict__)
        except Exception as exc:
            message = str(exc).lower()
            if any(term in message for term in ("out of memory", "memory allocation", "cuda_error_out_of_memory")):
                rows.append({"spacing_mm": spacing, "nx": nx, "nz": nz, "status": "skipped: GPU memory limit"})
                break
            raise
        m_f0 = paired["metrics"]["fundamental"]
        m_2f0 = paired["metrics"]["harmonic"]
        rows.append({
            "spacing_mm": spacing,
            "nx": nx,
            "nz": nz,
            "cfl": cfl,
            "dt_ns": round(dt_s * 1e9, 3),
            "fs_mhz": paired["rf_sample_rate_mhz"],
            "ppw_2f0": round(lambda_2f0_mm / spacing, 2),
            "status": "completed",
            "fundamental_rms_pa": paired["band_rms_pa"]["fundamental"],
            "harmonic_rms_pa": paired["band_rms_pa"]["harmonic"],
            "linear_harmonic_rms_pa": paired["comparison"]["harmonic_rms_linear_pa"],
            "harmonic_excess_rms_pa": paired["comparison"]["harmonic_excess_rms_pa"],
            "harmonic_gain_db": paired["comparison"]["harmonic_gain_db"],
            "fundamental_axial_fwhm_mm": m_f0["axial_fwhm_mm"],
            "fundamental_lateral_fwhm_mm": m_f0["lateral_fwhm_mm"],
            "fundamental_psl_db": m_f0["psl_db"],
            "harmonic_axial_fwhm_mm": m_2f0["axial_fwhm_mm"],
            "harmonic_lateral_fwhm_mm": m_2f0["lateral_fwhm_mm"],
            "harmonic_psl_db": m_2f0["psl_db"],
            "harmonic_cr_db": m_2f0["cr_db"],
            "harmonic_cnr": m_2f0["cnr"],
        })
        if return_images:
            snapshots.append({
                "spacing_mm": spacing,
                "x_mm": paired["x_mm"],
                "z_mm": paired["z_mm"],
                "harmonic_db": paired["images_db"]["harmonic"],
                "fundamental_db": paired["images_db"]["fundamental"],
            })
    return (rows, snapshots) if return_images else rows


def run_comparison(data, progress_cb=None):
    """Matched linear/nonlinear acquisition to verify harmonic generation."""
    base = Config.from_dict(data)
    cache_payload = {**base.__dict__, "mode": "comparison"}
    cached = _disk_cache_get("comparison", cache_payload)
    if cached is not None:
        if progress_cb:
            progress_cb(95, "Loaded cached matched control")
        return cached
    if progress_cb:
        progress_cb(25, "Running linear control propagation")
    linear = run_simulation(Config(**{**base.__dict__, "mode": "linear"}).__dict__)
    if progress_cb:
        progress_cb(60, "Running nonlinear tissue propagation")
    nonlinear = run_simulation(Config(**{**base.__dict__, "mode": "nonlinear"}).__dict__)
    if progress_cb:
        progress_cb(85, "Computing harmonic residual and metrics")
    fundamental_gain = 20*np.log10((nonlinear["band_rms_pa"]["fundamental"]+1e-20) /
                                    (linear["band_rms_pa"]["fundamental"]+1e-20))
    harmonic_gain = 20*np.log10((nonlinear["band_rms_pa"]["harmonic"]+1e-20) /
                                 (linear["band_rms_pa"]["harmonic"]+1e-20))
    harmonic_excess = _harmonic_excess_rms(
        nonlinear["rf"]["channels"], linear["rf"]["channels"],
        nonlinear["rf"]["time_us"], base.f0_mhz*1e6)
    out = {
        **nonlinear,
        "comparison": {
            "linear": {key: linear[key] for key in ("rf", "spectrum", "images_db", "image_peak_pa", "metrics", "band_rms_pa")},
            "fundamental_gain_db": round(float(fundamental_gain), 2),
            "harmonic_gain_db": round(float(harmonic_gain), 2),
            "harmonic_excess_rms_pa": round(float(harmonic_excess), 3),
            "harmonic_excess_db_vs_linear": round(float(20*np.log10(
                (harmonic_excess+1e-20)/(linear["band_rms_pa"]["harmonic"]+1e-20))),2),
            "harmonic_rms_linear_pa": linear["band_rms_pa"]["harmonic"],
            "harmonic_rms_nonlinear_pa": nonlinear["band_rms_pa"]["harmonic"],
        },
    }
    _disk_cache_set("comparison", cache_payload, out)
    return out


def run_focused_scan(data, scan_x_mm=None, progress_cb=None):
    """Laterally translated focused transmissions with scan-line DAS reconstruction.

    Illuminates both the cyst interior and depth-matched lateral background ROIs
    uniformly so CR and CNR are not biased by a single narrow focused beam.
    """
    base = Config.from_dict(data)
    n_lines = int(data.get("n_lines", 23)) if scan_x_mm is None else len(scan_x_mm)
    if scan_x_mm is None:
        scan_x_mm = np.linspace(-4.4, 4.4, n_lines)
    scan_x_mm = np.asarray(scan_x_mm, dtype=np.float64)
    cache_payload = {**base.__dict__, "scan_x_mm": [round(float(v), 4) for v in scan_x_mm]}
    cached = _disk_cache_get("focused_scan", cache_payload)
    if cached is not None:
        if progress_cb:
            progress_cb(95, "Loaded cached focused scan")
        return cached
    x_ref = z_ref = cg = points = None
    nearest_line = None
    envs = {
        "linear": {"fundamental": None, "harmonic": None},
        "nonlinear": {"fundamental": None, "harmonic": None},
    }
    total_solves = len(scan_x_mm) * 2
    solve_idx = 0
    for li, fx in enumerate(scan_x_mm):
        for mode_name, is_nl in (("linear", False), ("nonlinear", True)):
            solve_idx += 1
            if progress_cb:
                pct = 10 + int(80 * (solve_idx - 1) / total_solves)
                progress_cb(pct, f"Line {li + 1}/{len(scan_x_mm)} ({mode_name})")
            cfg = Config(**{**base.__dict__, "mode": mode_name, "tx_mode": "focused", "focus_x_mm": float(fx)})
            x, z, _, cg, points, elem_ix, rf, dt, tx_delays, array_z = _run_kwave(cfg, nonlinear=is_nl)
            if nearest_line is None:
                x_ref, z_ref = x, z
                nearest_line = np.argmin(np.abs(x[:, None] - scan_x_mm[None, :]), axis=1)
                for m in envs:
                    for b in envs[m]:
                        envs[m][b] = np.zeros((len(x), len(z)), dtype=np.float32)
            col_idx = np.flatnonzero(nearest_line == li)
            if not col_idx.size:
                continue
            rf_gated = _gate_rf(rf, dt)
            _, env_cols = _das(
                rf_gated, x[elem_ix], x, z, dt, base.f0_mhz * 1e6,
                base.dz_mm, array_z, tx_delays, base.sound_speed, x_indices=col_idx,
            )
            for band in ("fundamental", "harmonic"):
                envs[mode_name][band][col_idx, :] = env_cols[band]
    if progress_cb:
        progress_cb(92, "Computing B-mode images and ROI metrics")
    metrics = {
        mode_name: {band: _metrics(envs[mode_name][band], x_ref, z_ref, cg, points[1], points)
                    for band in ("fundamental", "harmonic")}
        for mode_name in ("linear", "nonlinear")
    }
    images_db = {
        mode_name: {band: _db(envs[mode_name][band]).T.tolist()
                    for band in ("fundamental", "harmonic")}
        for mode_name in ("linear", "nonlinear")
    }
    image_peak_pa = {
        mode_name: {band: float(np.max(envs[mode_name][band]))
                    for band in ("fundamental", "harmonic")}
        for mode_name in ("linear", "nonlinear")
    }
    out = {
        "dx_mm": base.dx_mm,
        "scan_x_mm": scan_x_mm.tolist(),
        "x_mm": x_ref.tolist(),
        "z_mm": z_ref.tolist(),
        "cyst": list(cg),
        "points": points,
        "metrics": metrics,
        "images_db": images_db,
        "image_peak_pa": image_peak_pa,
    }
    _disk_cache_set("focused_scan", cache_payload, out)
    return out


def _harmonic_excess_rms(nonlinear_rf, linear_rf, time_us, f0):
    """Aligned nonlinear-minus-linear 2f0 RF RMS; no amplitude normalization."""
    time_s = np.asarray(time_us,dtype=np.float64) * 1e-6
    dt = float(time_s[1]-time_s[0])
    fs = 1.0/dt
    center = 2.0*f0
    sos = butter(6,[center*.78,center*1.22],btype="bandpass",fs=fs,output="sos")
    nonlinear_rf=np.asarray(nonlinear_rf,dtype=np.float32)
    linear_rf=np.asarray(linear_rf,dtype=np.float32)
    # Estimate one common sub-sample timing offset from the central channel's
    # fundamental band, using only the echo gate. Preserve physical amplitude.
    f0_sos=butter(6,[f0*.70,f0*1.30],btype="bandpass",fs=fs,output="sos")
    gate=max(0,int(6.0e-6/dt))
    mid=nonlinear_rf.shape[0]//2
    a=sosfiltfilt(f0_sos,nonlinear_rf[mid])[gate:]
    b=sosfiltfilt(f0_sos,linear_rf[mid])[gate:]
    corr=np.correlate(a-a.mean(),b-b.mean(),mode="full")
    lags=np.arange(-len(b)+1,len(a)); limit=max(1,int(.5e-6/dt))
    valid=np.flatnonzero(np.abs(lags)<=limit); peak=valid[np.argmax(corr[valid])]
    lag=float(lags[peak])
    if 0<peak<len(corr)-1:
        den=corr[peak-1]-2*corr[peak]+corr[peak+1]
        if abs(den)>1e-30: lag += .5*(corr[peak-1]-corr[peak+1])/den
    sample=np.arange(linear_rf.shape[-1],dtype=np.float64)-lag
    aligned=np.vstack([np.interp(sample,np.arange(linear_rf.shape[-1]),row,left=0,right=0) for row in linear_rf])
    nonlinear_band = sosfiltfilt(sos,nonlinear_rf,axis=-1)
    linear_band = sosfiltfilt(sos,aligned,axis=-1)
    echo_start = min(nonlinear_band.shape[-1]-1,gate)
    residual = nonlinear_band[:,echo_start:] - linear_band[:,echo_start:]
    return float(np.sqrt(np.mean(residual.astype(np.float64)**2)))
