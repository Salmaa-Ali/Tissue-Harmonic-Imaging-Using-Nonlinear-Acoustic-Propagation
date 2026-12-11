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
    tx_mode: str = "focused"
    focus_x_mm: float = 0.0
    focus_z_mm: float = 20.0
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
    points = [(-2.0, 12.0, 1.20), (0.0, 21.5, 1.25), (2.0, 25.5, 1.20)]
    for px, pz, contrast in points:
        ix, iz = np.argmin(abs(x - px)), np.argmin(abs(z - pz))
        # One-cell inclusions approximate compact point targets for PSF tests.
        density[ix, iz] *= contrast
    # 4 mm diameter anechoic inclusion: larger than the point-spread width so the
    # interior ROI is separated from the lesion boundary echoes.
    cx, cz, radius = 0.0, 17.5, 2.0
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


def _das(rf, element_x, x, z, dt, f0, dz_mm, array_z, tx_delays, sound_speed=1540.0, cycles=4):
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
    xx, zz = np.meshgrid(x * 1e-3, z * 1e-3, indexing="ij")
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


def _metrics(env, x, z, cyst_geometry, point, points):
    cx, cz, radius = cyst_geometry
    rr = (x[:, None]-cx)**2 + (z[None, :]-cz)**2
    # Use the cyst interior, excluding the boundary, and depth-matched lateral
    # background ROIs inside the illuminated beam. Remove point targets from bg.
    cyst_roi = rr <= (0.65*radius)**2
    bg = ((np.abs(z[None, :]-cz) <= 0.65*radius)
          & (np.abs(x[:, None]-cx) >= 1.35*radius)
          & (np.abs(x[:, None]-cx) <= 2.15*radius))
    for px, pz, _ in points:
        bg &= (x[:, None]-px)**2 + (z[None, :]-pz)**2 > 0.75**2
    a, b = env[cyst_roi], env[bg]
    ma, mb = float(np.mean(a)+1e-12), float(np.mean(b)+1e-12)
    ix, iz = np.argmin(abs(x-point[0])), np.argmin(abs(z-point[1]))
    # Restrict PSF profiles to the selected point target and locate its local peak.
    ax0, ax1 = max(0, iz-30), min(len(z), iz+31)
    lx0, lx1 = max(0, ix-40), min(len(x), ix+41)
    local = env[lx0:lx1, ax0:ax1]
    rel_x, rel_z = np.unravel_index(int(np.argmax(local)), local.shape)
    pk_x, pk_z = lx0 + int(rel_x), ax0 + int(rel_z)
    axial = env[pk_x, ax0:ax1]
    lateral = env[lx0:lx1, pk_z]
    peak = max(float(local[rel_x, rel_z]), 1e-12)
    # Exclude the central main lobe through its nearest -6 dB samples.
    half = peak * 0.5
    main = np.flatnonzero(lateral >= half)
    side = lateral.copy()
    if main.size:
        # Estimate the main-lobe extent from first local minima (null proxies).
        from scipy.signal import find_peaks
        nulls,_=find_peaks(-lateral)
        center=int(np.argmax(lateral))
        left_null=nulls[nulls<center]
        right_null=nulls[nulls>center]
        left_edge=int(left_null[-1]) if left_null.size else int(main[0])
        right_edge=int(right_null[0]) if right_null.size else int(main[-1])
        side[left_edge:right_edge+1]=0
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
    if not .5 <= c.pressure_mpa <= 2.5 or not 5 <= c.bona <= 10 or not 1.5 <= c.f0_mhz <= 3:
        raise ValueError("Parameters must be pressure 0.5–2.5 MPa, B/A 5–10, and f0 1.5–3 MHz")
    if c.device not in {"cpu","gpu"}: raise ValueError("device must be cpu or gpu")
    key=json.dumps(c.__dict__,sort_keys=True)
    return _cached(key)


@lru_cache(maxsize=4)
def _cached(key): return _simulate(Config.from_dict(json.loads(key)))


def run_experiments(data):
    base=Config.from_dict({**data,"mode":"nonlinear"})
    pressures=[.5,1.,1.5,2.,2.5]
    bonas=[5.,6.25,7.5,8.75,10.]
    def sweep_row(key, value):
        c=Config(**{**base.__dict__,key:value})
        result=run_simulation(c.__dict__)
        # Run the exact matched linear condition at every sweep point. This
        # avoids assuming perfect linear amplitude scaling across discretized runs.
        # B/A is inactive with BonA=None; canonicalize it for cache reuse on
        # the B/A sweep while retaining identical geometry and pressure.
        linear_bona=base.bona if key=="bona" else c.bona
        linear=run_simulation(Config(**{**c.__dict__,"mode":"linear","bona":linear_bona}).__dict__)
        linear_rf=np.asarray(linear["rf"]["channels"],dtype=np.float32)
        linear_harmonic_rms=linear["band_rms_pa"]["harmonic"]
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


def run_grid_convergence(data, spacings=(.08,.06,.04)):
    """Paired linear/nonlinear grid study over the same physical field of view."""
    base=Config.from_dict(data); rows=[]
    width_mm=base.nx*base.dx_mm; depth_mm=base.nz*base.dz_mm
    for spacing in spacings:
        nx=max(64,int(round(width_mm/spacing))); nz=max(64,int(round(depth_mm/spacing)))
        c=Config(**{**base.__dict__,"nx":nx,"nz":nz,"dx_mm":spacing,"dz_mm":spacing})
        try:
            paired=run_comparison(c.__dict__)
        except Exception as exc:
            message=str(exc).lower()
            if any(term in message for term in ("out of memory","memory allocation","cuda_error_out_of_memory")):
                rows.append({"spacing_mm":spacing,"nx":nx,"nz":nz,"status":"skipped: GPU memory limit"})
                break
            raise
        rows.append({"spacing_mm":spacing,"nx":nx,"nz":nz,"status":"completed",
                     "fundamental_rms_pa":paired["band_rms_pa"]["fundamental"],
                     "harmonic_rms_pa":paired["band_rms_pa"]["harmonic"],
                     "linear_harmonic_rms_pa":paired["comparison"]["harmonic_rms_linear_pa"],
                     "harmonic_excess_rms_pa":paired["comparison"]["harmonic_excess_rms_pa"],
                     "harmonic_gain_db":paired["comparison"]["harmonic_gain_db"],
                     "harmonic_cr_db":paired["metrics"]["harmonic"]["cr_db"],
                     "harmonic_cnr":paired["metrics"]["harmonic"]["cnr"]})
    return rows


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
