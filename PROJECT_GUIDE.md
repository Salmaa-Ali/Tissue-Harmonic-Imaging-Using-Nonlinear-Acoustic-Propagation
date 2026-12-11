# Tissue Harmonic Imaging: Project Guide

This guide explains the project idea, the K-Wave simulation, the equations and parameters, and how to explore the results in the UI.
## 1. The project idea

An ultrasound probe sends a short sound pulse into tissue and listens for echoes. The usual image uses echoes near the transmitted frequency, called the **fundamental frequency** (f_0).

At higher sound pressures, tissue does not behave perfectly linearly. The compressive parts of the sound wave travel slightly faster than the rarefactive parts. This changes the waveform as it travels and creates energy at multiples of the transmitted frequency. The strongest new component is often the **second harmonic**, at (2f_0).

This project models that process in two dimensions. It compares the fundamental and second-harmonic images, and it can run a matched linear-versus-nonlinear control to check whether the second-harmonic energy increases when nonlinearity is enabled.

## 2. What the simulation does

The backend uses the full-wave k-Wave-Python solver. In broad terms, one run:

1. Builds a two-dimensional tissue model with small random variations that create speckle, point targets, and a non-scattering cyst region.
2. Sends a four-cycle Hann-windowed pulse from a 32-element array. The elements transmit together in a broadside configuration. The smooth Hann taper reduces artificial energy around 2f0 in the transmitted pulse.
3. Records the received pressure over time at every array element, producing multi-channel radio-frequency (RF) data.
4. Filters the RF data around (f_0) and (2f_0).
5. Applies receive Delay-and-Sum (DAS) beamforming to each filtered data set using the same delay calculation. Travel times use the array's physical grid depth of 3.64 mm.
6. Detects the signal envelope with a Hilbert transform and converts it to a 50 dB-range B-mode image.
7. Measures cyst contrast, CNR, point-target widths, and peak sidelobe level.

The **Run simulation** button performs the propagation mode selected in the Tissue section. The **Run linear / nonlinear control** button runs matched cases with the same phantom, pulse, and pressure: a linear case with `BonA=None` and a nonlinear case with the selected B/A value. It reports total 2f0-band RMS, total-band gain, and the RMS of the filtered nonlinear-minus-linear RF residual. That residual estimates the signal added by nonlinear propagation after subtracting energy already present in the linear control. The Study view reports the same measurements across pressure and B/A sweeps.

## 3. The equations behind the project

These equations are a simplified guide to the physics and processing. The actual propagation is computed numerically by k-Wave, which solves the acoustic wave equations across the grid.

### 3.1 Nonlinearity and harmonic generation

The tissue nonlinearity parameter is (B/A). A related coefficient used in nonlinear acoustics is:

\[
\beta = 1 + \frac{B}{2A}.
\]

As a wave propagates, nonlinear distortion transfers some energy from the fundamental frequency into higher harmonics. In the weakly nonlinear regime, the second-harmonic pressure grows approximately with the square of the fundamental pressure and with propagation distance:

\[
|p_2| \propto \beta\, |p_1|^2\, z.
\]

This is an intuition for why higher transmit pressure or higher B/A can strengthen the second harmonic. It is not an exact prediction for the simulation: attenuation, diffraction, the phantom, and the finite pulse also affect the measured result.

### 3.2 Tissue attenuation

The model uses frequency-dependent, power-law attenuation:

\[
\alpha(f) = \alpha_0 f^y.
\]

Here \(\alpha_0\) is the attenuation coefficient and \(y\) is the power-law exponent. Higher frequencies are attenuated more strongly, so the (2f_0) echo may be weaker at depth even though nonlinear propagation creates harmonic energy.

### 3.3 DAS receive delays

For a pixel at lateral position (x) and depth (z), each array element receives the echo at a slightly different time. In this project, the transmit is broadside, so the transmit travel time is approximately depth divided by sound speed. The receive path depends on the element position (x_i):

\[
\tau_i(x,z) = \frac{z-z_a}{c_0} + \frac{\sqrt{(z-z_a)^2 + (x-x_i)^2}}{c_0},
\qquad z_a = 3.0\text{ mm} + 8(0.08\text{ mm}) = 3.64\text{ mm}.
\]

The DAS image adds the channel values sampled at their corresponding delays:

\[
I(x,z) = \sum_i s_i\bigl(\tau_i(x,z)\bigr).
\]

The same delay-and-sum calculation is used for both filtered bands so the comparison uses matched receive beamforming.

### 3.4 Envelope and B-mode display

The analytic signal is formed with a Hilbert transform. Its magnitude is the envelope:

\[
E(x,z) = \left| I(x,z) + j\,\mathcal{H}\{I(x,z)\} \right|.
\]

The envelope is displayed on a logarithmic scale relative to the image peak:

\[
I_{\mathrm{dB}}(x,z) = 20\log_{10}\left(\frac{E(x,z)}{E_{\max}}\right).
\]

The UI clips the display to a 50 dB range.

### 3.5 Image-quality measurements

- **Contrast ratio (CR):** the backend calculates \(20\log_{10}(\mu_{cyst}/\mu_{background})\) from the mean envelope values in the cyst interior and a depth-matched background annulus. A dark cyst should have a **negative** CR. A positive CR means the measured cyst ROI is brighter than its background.
- **Contrast-to-noise ratio (CNR):**

  \[
  \mathrm{CNR} = \frac{|\mu_{background}-\mu_{cyst}|}
  {\sqrt{\sigma^2_{background}+\sigma^2_{cyst}}}.
  \]

- **Nonlinear 2f0 residual RMS:** the backend filters the matched linear and nonlinear array RF around 2f0, subtracts the linear filtered RF from the nonlinear filtered RF, gates after 2.5 µs, and computes RMS over channels and samples:

  \[
  R_{2f0,\mathrm{excess}} = \sqrt{\operatorname{mean}\left[(B_{2f0}(s_{\mathrm{nonlinear}})-B_{2f0}(s_{\mathrm{linear}}))^2\right]}.
  \]

  This measures the component changed by nonlinear propagation. Total 2f0-band RMS also includes finite-pulse spectral energy and the linear echoes present in the control.

  For the Study sweep, one linear RF reference at the baseline pressure is reused. For other pressure values its RF is scaled in proportion to transmit pressure, which is valid for the linear solver. B/A sweeps share that same linear reference because B/A is disabled in the control.

- **Axial and lateral FWHM:** widths of the point-target main lobe at half its peak amplitude, approximately the \(-6\) dB width.
- **Axial and lateral \(-20\) dB width:** widths around the point-target peak at one tenth of peak amplitude.
- **Peak sidelobe level (PSL):** the highest lateral sidelobe outside the main lobe, in dB relative to the local point-target peak. More negative values indicate lower sidelobes.

The 5 mm cyst is centered at 16.5 mm depth. Its CR and CNR depend on the phantom and ROI locations. CNR is unsigned, so it cannot tell whether the cyst is darker or brighter; always check CR and the B-mode image too.

## 4. Parameters and what changing them does

### UI controls

| Control | Meaning | Expected effect when increased or changed |
| --- | --- | --- |
| **Peak pressure** (0.5–2.5 MPa) | Peak pressure of the transmitted pulse | Higher pressure usually produces stronger nonlinear distortion and more (2f_0) energy. It also changes total echo amplitude, so compare runs with matched settings and inspect the linear/nonlinear control. |
| **Center frequency** (1.5–3.0 MHz) | Transmitted fundamental frequency (f_0) | Moves the harmonic to (2f_0). Higher frequency can improve spatial detail, but attenuation is greater and the harmonic has less penetration. The simulation grid is set for this supported range. |
| **Nonlinearity (B/A)** (5–10) | Dimensionless tissue nonlinearity setting passed to k-Wave as `medium.BonA` | Higher B/A generally increases harmonic generation. The linear case disables it with `BonA=None`. |
| **Propagation: Linear / Nonlinear** | Selects whether the simulation uses `BonA=None` or the selected B/A value | Use each mode for a single run. Use **Run linear / nonlinear control** to see the two cases together and measure the harmonic-band gain. |
| **Compute hardware** | The UI always submits simulation, comparison, and study jobs to the GPU. | There is no CPU/GPU selector in the UI. The backend needs the GPU dependencies and a CUDA-visible NVIDIA GPU. |

### Fixed model settings

These are currently set in `backend/app/kwave_engine.py`, rather than exposed as UI controls.

| Setting | Current value | Meaning |
| --- | ---: | --- |
| Background sound speed (c_0) | 1540 m/s | Converts propagation distance into travel time; also affects wavelength. |
| Background density ρ₀ | 1050 kg/m³ | Sets tissue density and acoustic impedance. |
| Attenuation coefficient α₀ | 0.5 dB/(cm·MHzʸ) | Base strength of modeled tissue attenuation. |
| Attenuation exponent (y) | 1.2 | Determines how rapidly attenuation increases with frequency. |
| Center frequency default | 2.5 MHz | Default (f_0); its second harmonic is 5 MHz. |
| Array elements | 32 | Number of transmit/receive channels in the aperture. |
| Grid | 272 × 400 points; 0.08 mm spacing | Numerical representation of lateral position and depth. The spacing resolves the second harmonic over the supported frequency range. |
| Pulse | 4 cycles; Hann window | Smoothly tapered tone burst; its lower side-lobes reduce transmitted energy in the harmonic band for the linear control. |
| Cyst | 5 mm diameter; center depth 16.5 mm | Non-scattering inclusion; metrics use a central interior ROI and a separated background annulus. |
| Seed | 17 | Keeps the random speckle pattern repeatable between matched runs. |

Changing the grid, time step, pulse, aperture, or attenuation requires rechecking sampling, CFL stability, and convergence. The Study button varies pressure and B/A only; it does not vary these fixed settings.

## 5. How to run the UI

Use Python 3.13 and the GPU environment described in the root [README](README.md) or [backend setup guide](backend/README.md).

1. In a backend PowerShell window, activate `.venv-gpu` and run `python run.py`.
2. In a second PowerShell window, go to `frontend` and run `npm.cmd run dev`.
3. Open the Vite address shown in the terminal, usually `http://127.0.0.1:5173`.
4. Confirm the backend reports a CUDA-visible GPU. Every UI run is sent to the GPU automatically. The defaults are 1.5 MPa, 2.5 MHz, B/A 7, and nonlinear propagation.
5. Click **Run simulation**. Wait for the job to finish; a full GPU run can take tens of seconds.
6. Inspect the fundamental and second-harmonic images, the quality metrics, the RF waveform, and the spectrum. The f₀ and 2f₀ markers identify the two filter bands.
7. Click **Run linear / nonlinear control** to run matched propagation cases. Compare the 2f₀ curves and total-band gain. Also inspect the **nonlinear-minus-linear 2f₀ component**; this subtracts the matched linear baseline and is the more direct indicator of harmonic signal added by nonlinearity.
8. Open **Study**, then click **Run study**. The study runs five pressure values (0.5, 1, 1.5, 2, 2.5 MPa) and five B/A values (5, 6.25, 7.5, 8.75, 10). Its tables include total harmonic RMS, linear-baseline gain, nonlinear-minus-linear residual RMS, CR, CNR, widths, and PSL. Trend plots use a separate axis for each metric.
9. Use **Export** to download a JSON result. A comparison export contains the complete RF channels for both the nonlinear case and its linear control.

## 6. A good way to explore parameter effects

For a fair comparison, change one control at a time and keep the others fixed.

1. Run the defaults and save the result.
2. Change pressure from 1.5 MPa to 2.0 MPa. Run the linear/nonlinear control and compare nonlinear-minus-linear 2f0 residual RMS and the harmonic image.
3. Restore pressure to 1.5 MPa, change B/A from 7 to 9, and repeat.
4. Restore B/A to 7, change (f_0) from 2.5 to 3 MHz, and note that the harmonic marker moves from 5 to 6 MHz while attenuation increases.
5. Switch Propagation to Linear and run a single simulation. It is a useful control: nonlinear harmonic generation is disabled, though the finite pulse still has some spectral energy in the harmonic filter band.
6. Run the Study to see trends across the full proposal ranges instead of relying on just one slider comparison.

Do not assume every metric must improve monotonically. Pressure and B/A affect harmonic generation, while attenuation, diffraction, clutter, and the measurement ROIs also affect image quality.

## 7. What to expect in the plots and images

Use the default seed and change one parameter at a time. Compare matched runs at the same seed, phantom, pressure, and frequency. The speckle pattern is random but fixed by seed 17, so changes between matched runs should come from the parameter being changed.

### Spectrum and RF plots

- The frequency plot displays **0–10 MHz** (or the available Nyquist range if lower), enough to include f0 up to 3 MHz and 2f0 up to 6 MHz. At the default setting, the markers are at 2.5 and 5 MHz. The plotted spectrum is the echo-gated received RF, not the transmitted pulse alone.
- The image-processing filters are fourth-order Butterworth bandpasses: 0.68–1.32 × f0 for the fundamental and 0.68–1.32 × 2f0 for the harmonic. Each band has 64% fractional bandwidth, so it is not a single-frequency measurement.
- The fundamental peak should be near f0. Nonlinear propagation should add energy around 2f0, while the fundamental-band levels in the matched linear and nonlinear runs should stay relatively close.
- The Hann taper reduces source-pulse leakage near 2f0, but it does not make the linear harmonic band exactly zero. A linear, time-invariant medium does not convert f0 energy to 2f0; the remaining linear-band signal comes from the pulse's finite bandwidth and spectral tails. Use the reported **nonlinear-minus-linear 2f0 residual RMS** to measure what nonlinearity changed; total 2f0-band RMS also includes energy present in the linear control.
- In the comparison spectrum, the linear and nonlinear traces should be very similar near f0 and separate more near 2f0. A very small total-band gain can coexist with a measurable residual because the linear baseline remains in the total.
- The RF waveform includes a large early source/direct-coupling transient. The echo-gated spectrum and RMS calculation start after 2.5 µs to reduce its influence; do not interpret that initial spike as a deep tissue echo.

### B-mode images and cyst metrics

- The cyst should appear near **16.5 mm depth** with an approximate **5 mm diameter**. The point targets are near 13, 18, and 22 mm. The DAS delay now accounts for the array's position at 3.64 mm in the grid, so target echoes should map to their modeled depths instead of appearing about 3 mm too shallow.
- The cyst is intended to be non-scattering and dark. With this guide's CR definition, a dark cyst should have **negative CR**. A positive CR means the measured cyst interior is brighter than its background; do not describe that as improved anechoic contrast. CNR uses an absolute difference, so CNR alone cannot tell which region is brighter.
- Each B-mode image is normalized to its own peak and clipped to a 50 dB range. Gray-level brightness between the fundamental and harmonic panels is therefore not an absolute pressure comparison. Use the RF band RMS and nonlinear residual for amplitude comparisons.
- B-mode pixels are envelope magnitudes from DAS, then log-compressed relative to each image peak. Parameter changes can alter both echoes and the normalization peak; compare the same band and inspect numeric RF/residual metrics as well as the image.
- Higher pressure or B/A should generally increase nonlinear harmonic content. The harmonic image may gain signal and look more defined, but this broadside, single-transmit model does not guarantee that every image-quality measure improves.
- Smaller point-target FWHM means a narrower main lobe; a more negative PSL means lower sidelobes. Check the point-target location and profile as well as the number. A −20 dB width that jumps sharply while FWHM barely changes can be caused by weak sidelobes/noise crossing the threshold.

### What changing a control should do

| Change | Expected graph or image response | How to judge it |
|---|---|---|
| Increase pressure | The nonlinear-minus-linear 2f0 residual should generally rise; the linear fundamental also rises with pressure. | Compare the paired residual, not just total harmonic RMS. Do not require an exact quadratic curve in this finite, attenuating phantom. |
| Increase B/A | The nonlinear residual around 2f0 should generally rise; the fundamental should change less. | The B/A sweep holds the linear baseline fixed and reuses it, so the residual trend is the useful curve. |
| Increase f0 | f0 and 2f0 markers move to the new frequencies. Greater attenuation usually reduces deep echoes; features may look narrower while deep signal weakens. | Check the displayed markers, harmonic residual, and depth-dependent image signal together. |
| Select Linear | No tissue nonlinearity is applied. The finite-duration pulse has some spectral energy in the 2f0 filter band even in a linear simulation. | The matched nonlinear-minus-linear residual should be near zero when both cases are linear; total band RMS need not be zero. |

### Checks before using results in the report

1. Confirm the f0 and 2f0 markers are at the selected frequencies and the two traces are nearly matched in the fundamental band.
2. Confirm the nonlinear-minus-linear residual is nonzero for the nonlinear case and generally increases across pressure or B/A settings. The linear run compared with itself should have zero residual.
3. Confirm the cyst is visibly darker than its surrounding annulus and CR is negative under the stated convention. If not, report the mismatch and inspect the ROI/image before claiming improved cyst visibility.
4. Compare point-target widths at the same seed and settings. Lower FWHM and more negative PSL indicate better resolution and sidelobe suppression, respectively.
5. Use the exported run settings, metrics, and figures together. Do not treat CNR, total 2f0 RMS, or display brightness alone as proof of improved harmonic imaging.
6. Repeat a run without changing settings: the seed and configuration should give a stable speckle layout and very similar measurements. Small numerical differences can still occur across GPU models or software versions, so record the runtime versions with report figures.

## 8. What to explain during the discussion

- The fundamental pulse is transmitted; the tissue's nonlinear response generates the second harmonic as the wave propagates.
- The harmonic image is formed by filtering received RF around (2f_0), followed by the same receive DAS and envelope/log-compression steps used for the fundamental image.
- The linear/nonlinear control keeps pressure, frequency, phantom seed, pulse, and beamforming fixed; the `BonA=None` versus selected B/A propagation setting is the intended difference.
- The control reports total harmonic-band energy and the nonlinear-minus-linear residual, which separates the added nonlinear component from the linear-band baseline.
- The pressure/B/A study reports how stronger nonlinearity changes the residual harmonic signal and image-quality measurements.
- The current model uses a single broadside transmit rather than a focused or steered multi-scanline acquisition. State that scope clearly when discussing the implementation and compare it with the proposal's intended focused/steered workflow.
- This is a numerical project model for study, not a clinical ultrasound system.

## 9. Project files

- [K-Wave propagation and signal-processing code](backend/app/kwave_engine.py)
- [API and asynchronous simulation jobs](backend/app/main.py)
- [React dashboard](frontend/src/App.jsx)
- [Reproducible notebook](US_Tissue_Harmonic_Imaging.ipynb)
- [Backend installation guide](backend/README.md)

