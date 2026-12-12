# Tissue Harmonic Imaging Using Nonlinear Acoustic Propagation

**Final Project Report**  
**Course:** Medical Imaging  
**Simulation Environment:** `k-Wave-Python 0.6.2` (`CuPy 14.2.0`, NVIDIA Tesla T4 GPU, Python `3.13.18`)  
**Primary Notebook:** [US_Tissue_Harmonic_Imaging.ipynb](./US_Tissue_Harmonic_Imaging.ipynb)  
**Output Bundle:** [thi_report_outputs/](./thi_report_outputs/)

---

## 1. Project Objective & Physical Background

### 1.1 Research Aim
Tissue Harmonic Imaging (THI) exploits finite-amplitude nonlinear acoustic distortion in biological soft tissue to reconstruct B-mode ultrasound images from the second-harmonic frequency component ($2f_0$) rather than the transmitted fundamental frequency ($f_0$). The objective of this project is to build a reproducible, full-wave 2D simulation and Delay-and-Sum (DAS) beamforming pipeline in `k-Wave-Python` to:

1. Model linear and nonlinear acoustic wave propagation in a heterogeneous soft-tissue phantom parameterized by the nonlinearity ratio $B/A$.
2. Acquire multi-channel radio-frequency (RF) echo signals across a linear transducer array and verify second-harmonic ($2f_0$) spectral contributions.
3. Separate fundamental ($f_0$) and second-harmonic ($2f_0$) bands via matched zero-phase digital bandpass filtering and reconstruct B-mode images using identical DAS receive beamforming.
4. Quantitatively evaluate diagnostic image quality—Contrast Ratio ($\text{CR}$), Contrast-to-Noise Ratio ($\text{CNR}$), axial and lateral Full Width at Half Maximum ($\text{FWHM}$), and Peak Sidelobe Level ($\text{PSL}$)—and characterize sensitivity to transmit pressure ($P_0$), tissue nonlinearity ($B/A$), random scatterer seed, and spatial grid resolution ($\Delta x$).

### 1.2 Governing Equations & Mathematical Formulation

1. **Nonlinear Equation of State & Coefficient of Nonlinearity:**  
   Retaining the second-order term in the adiabatic Taylor expansion of pressure perturbation $p'$ in terms of acoustic condensation $s = \rho' / \rho_0$ yields:
   $$p' = c_0^2 \rho' + \frac{c_0^2}{2\rho_0}\left(\frac{B}{A}\right)(\rho')^2, \qquad \beta = 1 + \frac{B}{2A}$$
   where $\rho_0$ is equilibrium density, $c_0$ is small-signal sound speed, $B/A$ is the dimensionless tissue nonlinearity parameter, and $\beta$ is the coefficient of nonlinearity. In nonlinear media, compressive wave peaks travel faster ($c_0 + \beta u$) than rarefaction troughs, progressively transferring energy from $f_0$ into higher harmonics ($2f_0, 3f_0, \dots$).

2. **Power-Law Tissue Attenuation & Full-Wave Propagation:**  
   Soft tissue attenuates ultrasound according to a frequency power law:
   $$\alpha(f) = \alpha_0 f^y$$
   The balance between nonlinear harmonic buildup and absorption is characterized by the Gol'dberg number $\Gamma = 1 / [\alpha(f_0) x_s]$, where $x_s$ is the plane-wave shock-formation distance. `k-Wave-Python` solves the coupled first-order full-wave conservation equations in 2D heterogeneous media with power-law absorption (`alpha_coeff`, `alpha_power`) and quadratic nonlinearity (`BonA`), without parabolic angle restrictions. Because second-harmonic generation scales approximately with $p_1^2$, harmonic energy concentrates along the main beam axis where pressure is highest.

3. **Matched Bandpass Filtering & Delay-and-Sum (DAS) Beamforming:**  
   Multi-channel echo signals $s_i(t)$ recorded across $E = 32$ transducer elements at lateral coordinates $x_i$ are echo-gated, filtered into $f_0$ and $2f_0$ bands using zero-phase Butterworth bandpass filters (`sosfiltfilt`), and coherently summed at each pixel $(x, z)$:
   $$I_{\text{DAS}}(x, z) = \sum_{i=1}^{E} s_{i,\text{filt}}\!\left(t - \tau_i(x, z)\right)$$
   where $\tau_i(x, z)$ is the element-specific round-trip time-of-flight delay. Envelope detection is performed via the Hilbert transform followed by logarithmic compression ($50\text{ dB}$ dynamic range).

4. **Quantitative Image-Quality Metrics:**  
   Using depth-matched cyst ($\text{cyst}$) and background ($\text{bg}$) ROIs:
   $$\text{CR} = 20 \log_{10}\!\left(\frac{\mu_{\text{cyst}}}{\mu_{\text{bg}}}\right), \qquad \text{CNR} = \frac{|\mu_{\text{bg}} - \mu_{\text{cyst}}|}{\sqrt{\sigma_{\text{cyst}}^2 + \sigma_{\text{bg}}^2}}$$
   Point-target resolution is quantified by axial and lateral $\text{FWHM}$ ($-6\text{ dB}$ width) and $-20\text{ dB}$ main-lobe width, while off-axis clutter is quantified by lateral $\text{PSL}$ (highest sidelobe relative to main-lobe peak, in $\text{dB}$).

---

## 2. Simulation Methodology & Verification

### 2.1 Physical Phantom Design & Grid-Consistency Verification
- **Grid-Independent Speckle Field (`_reference_speckle_field`):** Random density (`1.2%` std) and sound-speed (`0.2%` std) perturbations are generated once on a fixed $0.02\text{ mm}$ physical reference grid ($x_{\text{ref}} \in [-12.0, 12.0]\text{ mm}$, $z_{\text{ref}} \in [2.5, 36.0]\text{ mm}$) with Gaussian correlation $\sigma = 0.08\text{ mm}$ and interpolated onto each simulation grid via `RegularGridInterpolator`.
- **Physical Point Targets (`_add_physical_point_target`):** Three point targets at $(-2.0, 12.0)\text{ mm}$, $(0.0, 21.5)\text{ mm}$, and $(2.0, 25.5)\text{ mm}$ are defined with fixed physical width $\sigma_{\text{pt}} = 0.08\text{ mm}$ and normalized to conserve integrated 2D contrast across grid spacings (`ref_area / (sum(w) * dx_mm * dz_mm)`).
- **Anechoic Cyst:** Defined analytically in physical coordinates at $(c_x, c_z) = (0.0, 17.5)\text{ mm}$ with radius $R = 2.0\text{ mm}$, setting interior density and sound speed to uniform background values ($\rho_0 = 1050\text{ kg/m}^3$, $c_0 = 1540\text{ m/s}$).
- **Verification:** Changing $\Delta x \in \{0.08, 0.06, 0.05, 0.04\}\text{ mm}$ alters only numerical discretization, preserving the exact physical tissue geometry, scatterer locations, and point-target dimensions.

### 2.2 Primary Experiment: 23-Line Focused-Scan Verification
To evaluate cyst contrast without single-beam off-axis illumination bias, the primary image-quality experiment uses a **23-line laterally translated focused scan** (`run_focused_scan`, [thi_focused_scan_results.json](./thi_report_outputs/thi_focused_scan_results.json)):
- **Matched Linear vs. Nonlinear Control:** Both linear (`BonA = None`) and nonlinear (`BonA = 7.0`) cases use identical transmit focus positions (`23` lines from $x = -4.4\text{ mm}$ to $+4.4\text{ mm}$ in $0.4\text{ mm}$ steps at $z = 20.0\text{ mm}$), identical echo gating ($t \ge 6.0\ \mu\text{s}$), identical DAS reconstruction (`_das`), and identical ROI definitions (`_metrics`).
- **Scan-Line Coverage:** All `23` scan lines contribute to the `368`-column reconstructed image ($\Delta x = 0.06\text{ mm}$): interior scan lines (`-4.0` to `+4.0 mm`) map to `6–7` grid columns each, and the two boundary lines (`±4.4 mm`) cover the outer columns (`114` columns each). Both the cyst interior ROI ($r \le 0.65R = 1.3\text{ mm}$) and depth-matched lateral background ROIs ($2.7\text{ mm} \le |x| \le 4.3\text{ mm}$, $|z - 17.5| \le 1.3\text{ mm}$, excluding point targets) lie within the `[-4.4, +4.4] mm` scan span.

---

## 3. Final Results

All numerical outputs are taken directly from [thi_report_outputs/](./thi_report_outputs/).

### 3.1 Baseline Simulation Parameters
From [run_manifest.json](./thi_report_outputs/run_manifest.json):

| Parameter | Value | Parameter | Value |
| :--- | :--- | :--- | :--- |
| Grid size (`nx × nz`) | `368 × 544` | Sound speed ($c_0$) | `1540.0 m/s` |
| Grid spacing ($\Delta x = \Delta z$) | `0.06 mm` (`5.13 PPW @ 2f0`) | Density ($\rho_0$) | `1050.0 kg/m³` |
| Array elements ($E$) | `32` | Attenuation ($\alpha_0, y$) | `0.5 dB/(cm·MHz^1.2)` |
| Center frequency ($f_0$) | `2.5 MHz` ($2f_0 = 5.0\text{ MHz}$) | Nonlinearity ($B/A$) | `7.0` (nonlinear) vs. linear |
| Transmit pressure ($P_0$) | `1.5 MPa` | RF sampling rate ($f_s$) | `146.87 MHz` ($\text{CFL} = 0.18$) |
| Focal depth (`focus_z`) | `20.0 mm` | Random seed | `17` |

---

### 3.2 Linear vs. Nonlinear RF & Frequency Spectrum *(Supporting Investigation)*
From [thi_linear_nonlinear_comparison.json](./thi_report_outputs/thi_linear_nonlinear_comparison.json) and [rf_and_spectrum.png](./thi_report_outputs/rf_and_spectrum.png) (single focused beam at $x = 0.0\text{ mm}$):
- **Fundamental-band ($f_0$) RMS:** `1127.35 Pa` (linear) vs. `1126.41 Pa` (nonlinear). The fundamental-band amplitude changes very little (**`-0.01 dB`**).
- **Second-harmonic-band ($2f_0$) RMS:** `29.972 Pa` (linear) vs. `30.524 Pa` (nonlinear), corresponding to a **`+0.16 dB`** total harmonic-band gain.
- **Nonlinear-minus-linear $2f_0$ residual RMS:** **`5.522 Pa`** (`-14.69 dB` relative to the linear $2f_0$ RMS). This non-zero difference provides evidence of a measurable nonlinear contribution in the harmonic band above the linear control; however, because linear and nonlinear fields also undergo slight phase/dispersion differences and the finite-bandwidth transmit pulse has spectral energy in the $2f_0$ window, this subtraction does not perfectly isolate only newly generated harmonic energy.
- **Multi-seed repeatability** (seeds `17, 29, 43`; [multi_seed_summary.csv](./thi_report_outputs/multi_seed_summary.csv)): harmonic excess RMS = **$5.051 \pm 0.620\text{ Pa}$** (95% CI: $[3.511, 6.591]\text{ Pa}$), harmonic gain = **$0.157 \pm 0.035\text{ dB}$**, and fundamental gain = **$-0.010 \pm 0.000\text{ dB}$**.

---

### 3.3 Fundamental vs. Second-Harmonic B-Mode Images
Qualitative and quantitative comparisons are shown in [bmode_focused_scan.png](./thi_report_outputs/bmode_focused_scan.png) (primary 23-line focused scan) and [bmode_linear_vs_nonlinear.png](./thi_report_outputs/bmode_linear_vs_nonlinear.png) (supporting single-beam scan):
- In the **23-line focused scan**, the nonlinear fundamental ($f_0$) B-mode image achieves strong cyst visibility ($\text{CR} = -25.44\text{ dB}$, $\text{CNR} = 2.122$) with point-target axial FWHM `1.212 mm`, lateral FWHM `1.822 mm`, and PSL `-7.31 dB`.
- In the **nonlinear second-harmonic ($2f_0$) B-mode image** of the same 23-line scan, axial FWHM narrows to `0.536 mm`, lateral FWHM narrows to `0.762 mm`, and PSL improves to `-8.93 dB`, while cyst contrast ($\text{CR} = -5.21\text{ dB}$, $\text{CNR} = 0.509$) is weaker than at $f_0$ due to the lower amplitude of the $2f_0$ signal relative to $f_0$.

---

### 3.4 Primary Experiment: Linear vs. Nonlinear Harmonic Image Comparison (23-Line Focused Scan)
Comparing the **harmonic ($2f_0$) band** between the linear control and nonlinear tissue in the **23-line focused scan** ([thi_focused_scan_results.json](./thi_report_outputs/thi_focused_scan_results.json), [fair_cr_metrics.csv](./thi_report_outputs/fair_cr_metrics.csv)):

| Case (23-Line Focused Scan, Harmonic $2f_0$) | CR (dB) | CNR | Axial FWHM (mm) | Lateral FWHM (mm) | Axial $-20\text{ dB}$ (mm) | Lateral $-20\text{ dB}$ (mm) | PSL (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear control (harmonic)** | +0.23 | 0.023 | 1.206 | **0.659** | 3.149 | 5.444 | -6.19 |
| **Nonlinear tissue (harmonic)** | **-5.21** | **0.509** | **0.536** | 0.762 | **0.711** | **2.713** | **-8.93** |

*Reference fundamental ($f_0$) metrics in the same 23-line focused scan:* Linear fundamental (`CR = -25.45 dB`, `CNR = 2.122`, `axial FWHM = 1.212 mm`, `lateral FWHM = 1.820 mm`, `PSL = -7.31 dB`); Nonlinear fundamental (`CR = -25.44 dB`, `CNR = 2.122`, `axial FWHM = 1.212 mm`, `lateral FWHM = 1.822 mm`, `PSL = -7.31 dB`).

**Key observations in the primary 23-line harmonic comparison:**
- **Cyst Contrast & PSL:** Nonlinear propagation produces a clear negative cyst contrast (`CR = -5.21 dB`, `CNR = 0.509`) relative to the linear harmonic control (`CR = +0.23 dB`, `CNR = 0.023`) and improves PSL from `-6.19 dB` to `-8.93 dB`.
- **Directional Resolution Trade-off:** Nonlinear harmonic **axial FWHM improves** substantially from `1.206 mm` to `0.536 mm` (and $-20\text{ dB}$ lateral width narrows from `5.444 mm` to `2.713 mm`), **whereas lateral FWHM worsens** slightly from `0.659 mm` (linear harmonic) to `0.762 mm` (nonlinear harmonic). Thus, in the 23-line focused scan, nonlinear harmonic propagation improves axial resolution and $-20\text{ dB}$ beam width, not lateral $-6\text{ dB}$ FWHM.

---

### 3.5 Cyst CR and CNR Comparison (Primary vs. Supporting Acquisitions)

| Acquisition Configuration | Band | Linear CR (dB) | Nonlinear CR (dB) | Linear CNR | Nonlinear CNR |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Primary: Focused 23-line scan** | Harmonic ($2f_0$) | +0.23 | **-5.21** | 0.023 | **0.509** |
| **Primary: Focused 23-line scan** | Fundamental ($f_0$) | -25.45 | -25.44 | 2.122 | 2.122 |
| *Supporting: Plane wave* | Harmonic ($2f_0$) | -1.32 | -0.06 | 0.150 | 0.006 |
| *Supporting: Plane wave* | Fundamental ($f_0$) | -13.05 | -13.06 | 1.468 | 1.468 |
| *Supporting: Single focused beam* | Harmonic ($2f_0$) | +11.91 | +7.90 | 0.604 | 0.421 |
| *Supporting: Single focused beam* | Fundamental ($f_0$) | -9.53 | -9.53 | 1.419 | 1.420 |

- **Primary Result (23-Line Focused Scan):** Nonlinear harmonic imaging achieves a **relative CNR improvement over the linear harmonic control** (`0.023` $\rightarrow$ `0.509`, with $\text{CR}$ shifting from `+0.23 dB` to `-5.21 dB`). However, harmonic `CNR = 0.509` **remains substantially below the fundamental `CNR = 2.122`** (`CR = -25.44 dB`), reflecting the lower signal-to-noise ratio of the weak $2f_0$ component at $1.5\text{ MPa}$.
- **Why CNR Improves in the 23-Line Scan but Decreases in the Single-Beam Simulation:** In the supporting single-beam simulation ([image_quality_metrics.csv](./thi_report_outputs/image_quality_metrics.csv)), a single narrow beam is focused at $x = 0.0\text{ mm}$ directly through the cyst, leaving the lateral background ROIs ($2.7 \le |x| \le 4.3\text{ mm}$) under-illuminated. Because the nonlinear $2f_0$ beam is narrower off-axis than the linear beam, the background ROI drops further in amplitude, producing an artificial positive CR (`+11.91 dB` linear, `+7.90 dB` nonlinear) and lowering CNR (`0.604` $\rightarrow$ `0.421`). Translating the focus across `23` scan lines removes this illumination bias.
- **Plane-Wave Supporting Comparison ([fair_cr_metrics.csv](./thi_report_outputs/fair_cr_metrics.csv)):** Unfocused plane waves generate lower peak acoustic pressure than focused beams, yielding negligible nonlinear $2f_0$ contrast (`CR = -0.06 dB`, `CNR = 0.006`).

---

### 3.6 Point-Target Resolution & PSL Comparison *(Supporting Single-Beam & Homogeneous Investigations)*
In the supporting single-beam simulation ([image_quality_metrics.csv](./thi_report_outputs/image_quality_metrics.csv)) and homogeneous-vs-speckle PSL study ([psl_investigation.csv](./thi_report_outputs/psl_investigation.csv), [psl_homogeneous_vs_speckle.png](./thi_report_outputs/psl_homogeneous_vs_speckle.png)):

- **Single-beam scattering phantom (linear vs. nonlinear harmonic):** Axial FWHM improves from `1.206 mm` to `0.536 mm`, lateral FWHM improves from `0.950 mm` to `0.792 mm`, and PSL improves from `-11.45 dB` to `-13.21 dB` (compared with nonlinear fundamental: `1.898 mm` axial, `1.754 mm` lateral, `-6.98 dB` PSL).
- **Homogeneous point target vs. scattering phantom (nonlinear tissue):**
  - *Homogeneous point target:* Lateral FWHM improves from `1.716 mm` ($f_0$) to `0.899 mm` ($2f_0$); PSL is `-15.38 dB` ($f_0$) vs. `-13.41 dB` ($2f_0$).
  - *Scattering phantom:* Lateral FWHM improves from `1.754 mm` ($f_0$) to `0.792 mm` ($2f_0$); PSL improves from `-6.98 dB` ($f_0$) to `-13.21 dB` ($2f_0$), with off-axis clutter ($>3\text{ mm}$) dropping from `-14.90 dB` to `-30.81 dB`. This confirms that the strong PSL improvement in tissue is driven primarily by harmonic suppression of off-axis speckle clutter rather than isolated point-target sidelobes alone.

---

### 3.7 Pressure and $B/A$ Parameter Sweeps *(Supporting Investigation)*
From [pressure_sweep.csv](./thi_report_outputs/pressure_sweep.csv), [bona_sweep.csv](./thi_report_outputs/bona_sweep.csv), and [proposal_parameter_sweeps.png](./thi_report_outputs/proposal_parameter_sweeps.png) (single-beam configuration):

| Sweep Variable | Value | Nonlinear $2f_0$ RMS (Pa) | Linear $2f_0$ RMS (Pa) | Total $2f_0$ Gain (dB) | Nonlinear Excess RMS (Pa) | Harm. Axial FWHM (mm) | Harm. Lateral FWHM (mm) | Harm. PSL (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pressure ($P_0$, MPa)** | 0.5 | 10.015 | 9.991 | 0.02 | **0.618** | 0.637 | 0.781 | -13.35 |
| ($B/A = 7.0$) | 1.0 | 20.154 | 19.982 | 0.07 | **2.465** | 0.557 | 0.787 | -13.24 |
| | 1.5 | 30.524 | 29.972 | 0.16 | **5.522** | 0.536 | 0.792 | -13.21 |
| | 2.0 | 41.223 | 39.963 | 0.27 | **9.759** | 0.527 | 0.794 | -13.18 |
| | 2.5 | 52.331 | 49.954 | 0.40 | **15.137** | 0.522 | 0.796 | -13.14 |
| **$B/A$** | 5.0 | 30.320 | 29.972 | 0.10 | **4.312** | 0.547 | 0.789 | -13.24 |
| ($P_0 = 1.5\text{ MPa}$) | 6.25 | 30.443 | 29.972 | 0.14 | **5.070** | 0.539 | 0.791 | -13.22 |
| | 7.5 | 30.582 | 29.972 | 0.18 | **5.823** | 0.534 | 0.792 | -13.21 |
| | 8.75 | 30.739 | 29.972 | 0.22 | **6.571** | 0.530 | 0.794 | -13.19 |
| | 10.0 | 30.912 | 29.972 | 0.27 | **7.314** | 0.527 | 0.794 | -13.18 |

- **Physical Scaling:** Nonlinear excess RMS grows monotonically with transmit pressure (`0.618 Pa` at `0.5 MPa` to `15.137 Pa` at `2.5 MPa`, consistent with quadratic pressure scaling) and linearly/monotonically with $B/A$ (`4.312 Pa` at `B/A = 5.0` to `7.314 Pa` at `B/A = 10.0`).

---

### 3.8 Grid Convergence Evidence *(Supporting Investigation)*
From [grid_convergence.csv](./thi_report_outputs/grid_convergence.csv), [grid_convergence.png](./thi_report_outputs/grid_convergence.png), and [grid_convergence_images.png](./thi_report_outputs/grid_convergence_images.png):

| `dx` (mm) | Grid (`nx × nz`) | `PPW @ 2f0` | Harmonic Excess RMS (Pa) | Harmonic Gain (dB) | Harm. Axial FWHM (mm) | Harm. Lateral FWHM (mm) | Harm. PSL (dB) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.08 | 288 × 416 | 3.85 | 7.609 | 0.29 | 0.857 | 0.366 | -6.41 |
| **0.06** | **368 × 544** | **5.13** | **5.522** | **0.16** | **0.536** | **0.792** | **-13.21** |
| 0.05 | 448 × 654 | 6.16 | 5.999 | 0.18 | 0.520 | 0.793 | -12.93 |
| 0.04 | 556 × 832 | 7.70 | 6.956 | 0.23 | 0.584 | 0.763 | -11.46 |

- **Converged vs. Grid-Sensitive Metrics:** At `dx = 0.08 mm` ($3.85\text{ PPW}$ at $2f_0$), the second harmonic is under-resolved, producing a coarse-grid artifact in lateral FWHM (`0.366 mm`) and PSL (`-6.41 dB`). For `dx <= 0.06 mm` ($5.13\text{–}7.70\text{ PPW}$ at $2f_0$), **axial and lateral FWHM are relatively stable** (`0.536 / 0.792 mm` at `0.06 mm`, `0.520 / 0.793 mm` at `0.05 mm`, and `0.584 / 0.763 mm` at `0.04 mm`), supporting `dx = 0.06 mm` as a practical resolution for PSF width measurements. However, **harmonic excess RMS (`5.522` $\to$ `6.956 Pa`) and PSL (`-13.21` $\to$ `-11.46 dB`) still vary** across `0.06`–`0.04 mm`, indicating that absolute $2f_0$ amplitude and sidelobe levels remain grid-sensitive even at $7.70\text{ PPW}$.

---

### 3.9 Limitations
1. **Linear $2f_0$ Spectral Leakage:** Because the finite-bandwidth transmit pulse contains energy within the $2f_0$ bandpass filter (`29.972 Pa` linear $2f_0$ RMS vs. `30.524 Pa` nonlinear), total $2f_0$ band gain at $1.5\text{ MPa}$ is modest (`+0.16 dB`) without pulse-inversion harmonic cancellation.
2. **Lower Harmonic SNR & CNR:** In the 23-line focused scan, nonlinear harmonic cyst contrast (`CR = -5.21 dB`, `CNR = 0.509`) improves over the linear harmonic control (`CR = +0.23 dB`, `CNR = 0.023`) but remains substantially lower than fundamental imaging (`CR = -25.44 dB`, `CNR = 2.122`) due to weak $2f_0$ signal amplitude.
3. **2D Propagation Geometry:** 2D cylindrical spreading and 2D scatterer distributions differ quantitatively from 3D clinical tissue propagation.
4. **Residual Grid Sensitivity:** While FWHM stabilizes for `dx <= 0.06 mm`, harmonic excess RMS and PSL still exhibit measurable variation between `0.06` and `0.04 mm`.

---

## 4. Conclusion
This project successfully implemented and verified a full-wave 2D `k-Wave-Python` simulation and matched DAS beamforming pipeline for Tissue Harmonic Imaging with grid-independent physical phantoms. Across matched linear and nonlinear runs, nonlinear propagation produces a measurable second-harmonic contribution (`5.522 Pa` residual RMS at $1.5\text{ MPa}$, scaling monotonically with both $P_0$ and $B/A$). In the primary **23-line focused scan**, nonlinear harmonic imaging demonstrates a clear relative improvement over the linear harmonic control in cyst contrast (`CR: +0.23 dB` $\rightarrow$ `-5.21 dB`, `CNR: 0.023` $\rightarrow$ `0.509`), axial resolution (`FWHM: 1.206 mm` $\rightarrow$ `0.536 mm`), and sidelobe suppression (`PSL: -6.19 dB` $\rightarrow$ `-8.93 dB`). At the same time, the results honestly highlight key physical and numerical limitations: lateral `-6 dB` FWHM in the 23-line harmonic scan slightly worsens (`0.659 mm` $\rightarrow$ `0.762 mm`), harmonic cyst CNR (`0.509`) remains below fundamental CNR (`2.122`) without pulse-inversion filtering, and single-beam or unfocused plane-wave acquisitions are unsuitable for unbiased lateral cyst contrast evaluation.
