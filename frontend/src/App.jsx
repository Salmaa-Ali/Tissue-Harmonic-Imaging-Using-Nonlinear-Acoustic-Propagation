import React, { useEffect, useMemo, useState } from 'react';
import { Download, Play, Waves } from 'lucide-react';

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api';
const DEFAULTS = {
  pressure_mpa: 1.5,
  bona: 7.0,
  f0_mhz: 2.5,
  mode: 'nonlinear',
  tx_mode: 'focused',
  focus_x_mm: 0,
  focus_z_mm: 20,
  dx_mm: 0.06,
  dz_mm: 0.06,
  nx: 368,
  nz: 544,
  seed: 17,
  device: 'gpu',
};

const METRICS = [
  ['Contrast ratio', 'cr_db', 'dB'],
  ['Contrast-to-noise', 'cnr', ''],
  ['Axial FWHM', 'axial_fwhm_mm', 'mm'],
  ['Lateral FWHM', 'lateral_fwhm_mm', 'mm'],
  ['Axial −20 dB', 'axial_width_20db_mm', 'mm'],
  ['Lateral −20 dB', 'lateral_width_20db_mm', 'mm'],
  ['Peak sidelobe', 'psl_db', 'dB'],
];

function Slider({ label, value, min, max, step, unit, onChange }) {
  const progress = ((value - min) / (max - min)) * 100;
  return (
    <label className="slider">
      <span className="slider-head">
        <span>{label}</span>
        <output>{Number(value).toFixed(step < 1 ? 1 : 0)}{unit && <small>{unit}</small>}</output>
      </span>
      <input
        type="range"
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={value}
        style={{ '--fill': `${progress}%` }}
        onChange={e => onChange(Number(e.target.value))}
      />
      <span className="slider-range"><span>{min}</span><span>{max}</span></span>
    </label>
  );
}

function BModeImage({ title, tone, image, pixelAspect }) {
  const raster = useMemo(() => {
    if (!image?.length) return null;
    const rows = image.length, cols = image[0].length, source = document.createElement('canvas');
    source.width = cols; source.height = rows;
    const ctx = source.getContext('2d'), pixels = ctx.createImageData(cols, rows);
    for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
      const v = Math.max(0, Math.min(1, (image[y][x] + 50) / 50)), gray = Math.round(10 + v * 235);
      pixels.data.set([gray, gray, gray, 255], (y * cols + x) * 4);
    }
    ctx.putImageData(pixels, 0, 0);
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(cols * pixelAspect)); canvas.height = rows;
    canvas.getContext('2d').drawImage(source, 0, 0, cols, rows, 0, 0, canvas.width, rows);
    return canvas.toDataURL();
  }, [image, pixelAspect]);

  return (
    <figure className="bmode">
      <figcaption><i className={`swatch ${tone}`} />{title}</figcaption>
      <div className="frame" style={image?.length ? { aspectRatio: `${image[0].length * pixelAspect} / ${image.length}` } : undefined}>
        {raster ? <img src={raster} alt={`${title} B-mode image`} /> : <div className="frame-empty"><Waves size={20} strokeWidth={1.5} /></div>}
      </div>
    </figure>
  );
}

function Chart({ title, values, labels, markers = [], secondaryValues = [], secondaryLabel = 'Linear control' }) {
  const w = 600, h = 120;
  const allValues = [...values, ...secondaryValues];
  const min = allValues.length ? Math.min(...allValues) : 0, max = allValues.length ? Math.max(...allValues) : 1;
  const pts = values.map((v, i) => [i * w / Math.max(1, values.length - 1), h - 8 - ((v - min) / (max - min || 1)) * (h - 20)]);
  const line = pts.map(p => p.map(n => n.toFixed(1)).join(',')).join(' ');
  const secondaryPts = secondaryValues.map((v, i) => [i * w / Math.max(1, secondaryValues.length - 1), h - 8 - ((v - min) / (max - min || 1)) * (h - 20)]);
  const secondaryLine = secondaryPts.map(p => p.map(n => n.toFixed(1)).join(',')).join(' ');
  return (
    <div className="chart">
      <h4>{title}</h4>
      <div className="plot">
        {pts.length ? <>
          <svg viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" role="img" aria-label={title}>
            <polygon points={`0,${h} ${line} ${w},${h}`} className="area" />
            <polyline points={line} className="trace" vectorEffect="non-scaling-stroke" />
            {secondaryPts.length > 0 && <polyline points={secondaryLine} className="trace secondary" vectorEffect="non-scaling-stroke" />}
          </svg>
          {markers.map(m => <span key={m.label} className="mark" style={{ left: `${Math.min(m.value / m.max, 1) * 100}%` }}><em>{m.label}</em></span>)}
        </> : <p>Appears after a run</p>}
      </div>
      <div className="ticks">{labels.map((label, i) => <span key={`${label}-${i}`}>{label}</span>)}</div>
      {secondaryPts.length > 0 && <div className="chart-legend"><span>{secondaryLabel}</span><span>Nonlinear</span></div>}
    </div>
  );
}

function StudyTable({ title, rows }) {
  return (
    <div className="study-table">
      <h4>{title}</h4>
      <table>
        <thead><tr><th>Value</th><th>2f₀ RMS (Pa)</th><th>Excess RMS (Pa)</th><th>Gain (dB)</th><th>CR (dB)</th><th>CNR</th><th>Ax / Lat FWHM (mm)</th><th>PSL (dB)</th></tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}><td>{r.value}</td><td>{Number(r.harmonic_rms_pa).toFixed(2)}</td><td>{Number(r.nonlinear_excess_rms_pa).toFixed(2)}</td><td>{r.harmonic_gain_db}</td><td>{r.cr_db}</td><td>{r.cnr}</td><td>{r.axial_fwhm_mm} / {r.lateral_fwhm_mm}</td><td>{r.psl_db}</td></tr>)}</tbody>
      </table>
    </div>
  );
}

export default function App() {
  const [params, setParams] = useState(DEFAULTS);
  const [acqMode, setAcqMode] = useState('single_focused'); // 'focused_scan' | 'single_focused' | 'plane'
  const [quality, setQuality] = useState('fast'); // 'fast' | 'high'
  const [scanDisplay, setScanDisplay] = useState('harmonic_compare'); // 'harmonic_compare' | 'bands'
  const [view, setView] = useState('results');
  const [job, setJob] = useState(null);
  const [result, setResult] = useState(null);
  const [experiment, setExperiment] = useState(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');

  const update = (key, value) => setParams(p => ({ ...p, [key]: value }));

  async function start(kindOverride = null) {
    setRunning(true); setError(''); setJob(null);
    const kind = kindOverride || (acqMode === 'focused_scan' ? 'focused-scan' : 'comparisons');
    if (kind === 'experiments') {
      setExperiment(null);
      setView('study');
    } else {
      setResult(null);
      setView('results');
    }
    const gridOpts = quality === 'fast'
      ? { dx_mm: 0.08, dz_mm: 0.08, nx: 288, nz: 416, n_lines: 11 }
      : { dx_mm: 0.06, dz_mm: 0.06, nx: 368, nz: 544, n_lines: 23 };
    const payload = {
      ...params,
      ...gridOpts,
      tx_mode: acqMode === 'plane' ? 'plane' : 'focused',
      device: 'gpu',
    };
    try {
      const res = await fetch(`${API}/${kind}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(`The server returned ${res.status}. Check that the backend is running.`);
      setJob(await res.json());
    } catch (e) {
      setRunning(false);
      setError(e.message || 'Could not reach the simulation server.');
    }
  }

  useEffect(() => {
    if (!job?.id || !['queued', 'running'].includes(job.status)) return;
    let live = true;
    const poll = async () => {
      try {
        const res = await fetch(`${API}/jobs/${job.id}`), data = await res.json();
        if (!live) return;
        setJob(data);
        if (data.status === 'complete') {
          setRunning(false);
          if (data.kind === 'experiment') setExperiment(data.result);
          else setResult({ ...data.result, _kind: data.kind });
        }
        if (data.status === 'failed') { setRunning(false); setError(data.error || 'The simulation failed.'); }
      } catch {
        if (live) { setRunning(false); setError('Lost connection to the simulation server.'); }
      }
    };
    const timer = setInterval(poll, 650); poll();
    return () => { live = false; clearInterval(timer); };
  }, [job?.id, job?.status]);

  const isFocusedScan = result?._kind === 'focused_scan';
  const spectrum = result?.spectrum, rf = result?.rf;
  const thin = arr => (arr || []).filter((_, i, a) => i % Math.max(1, Math.floor(a.length / 110)) === 0).slice(0, 110);
  const rfValues = thin(rf?.channels?.[0]);
  const spectrumMaxMhz = Math.min(10, spectrum?.frequency_mhz?.at(-1) || 10);
  const spectrumIndices = (spectrum?.frequency_mhz || []).reduce((indices, f, i) => {
    if (f <= spectrumMaxMhz) indices.push(i);
    return indices;
  }, []);
  const spectrumValues = thin(spectrumIndices.map(i => spectrum.magnitude_db[i]));
  const linearSpectrum = result?.comparison?.linear?.spectrum;
  const linearSpectrumValues = thin(spectrumIndices.map(i => linearSpectrum?.magnitude_db?.[i]).filter(Number.isFinite));

  const depthStart = result?.z_mm?.[0] ?? 3.0;
  const depthEnd = result?.z_mm?.at(-1) ?? 35.6;
  const lateralExtent = Math.max(Math.abs(result?.x_mm?.[0] ?? -11.0), Math.abs(result?.x_mm?.at(-1) ?? 11.0));
  const pixelAspect = (result?.config?.dx_mm ?? result?.dx_mm ?? 0.06) / (result?.config?.dz_mm ?? result?.dx_mm ?? 0.06);

  const metricRows = useMemo(() => {
    if (!result) return [];
    if (isFocusedScan) {
      return [
        ['Linear harmonic (2f₀)', 'f', result.metrics?.linear?.harmonic],
        ['Nonlinear harmonic (2f₀)', 'h', result.metrics?.nonlinear?.harmonic],
        ['Nonlinear fundamental (f₀)', 'f', result.metrics?.nonlinear?.fundamental],
      ];
    }
    return [
      ['Fundamental (f₀)', 'f', result.metrics?.fundamental],
      ['Nonlinear harmonic (2f₀)', 'h', result.metrics?.harmonic],
      ...(result.comparison?.linear?.metrics?.harmonic
        ? [['Linear harmonic (2f₀)', 'f', result.comparison.linear.metrics.harmonic]]
        : []),
    ];
  }, [result, isFocusedScan]);

  const leftImage = isFocusedScan
    ? (scanDisplay === 'harmonic_compare'
        ? { title: 'Linear harmonic (2f₀)', tone: 'f', data: result.images_db?.linear?.harmonic }
        : { title: 'Nonlinear fundamental (f₀)', tone: 'f', data: result.images_db?.nonlinear?.fundamental })
    : { title: 'Fundamental (f₀)', tone: 'f', data: result?.images_db?.fundamental };

  const rightImage = isFocusedScan
    ? { title: 'Nonlinear harmonic (2f₀)', tone: 'h', data: result.images_db?.nonlinear?.harmonic }
    : { title: 'Second harmonic (2f₀)', tone: 'h', data: result?.images_db?.harmonic };

  const studyCharts = experiment ? [
    ['Nonlinear 2f₀ excess vs pressure', experiment.pressure, 'nonlinear_excess_rms_pa'],
    ['Nonlinear 2f₀ excess vs B/A', experiment.bona, 'nonlinear_excess_rms_pa'],
    ['CNR vs pressure', experiment.pressure, 'cnr'],
    ['CNR vs B/A', experiment.bona, 'cnr'],
  ] : [];

  const fmt = v => (v ?? '—');
  const status = running ? `${job?.progress ?? 0}% · ${job?.message || 'Running'}` : result || experiment ? 'Complete' : 'Idle';
  const state = running ? 'busy' : result || experiment ? 'done' : 'idle';

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand"><Waves size={18} strokeWidth={2} /><b>THI Studio</b><span>k-Wave 2D Harmonic Imaging</span></div>
        <span className={`status ${state}`}><i />{status}</span>
        {(result || experiment) && (
          <button className="ghost" onClick={() => job?.id && (window.location.href = `${API}/jobs/${job.id}/download`)}>
            <Download size={14} />Export
          </button>
        )}
      </header>
      {running && <div className="bar"><i style={{ width: `${job?.progress ?? 5}%` }} /></div>}

      <div className="layout">
        <aside className="panel">
          <section>
            <h2>Parameters</h2>
            <Slider label="Peak pressure" value={params.pressure_mpa} min={0.5} max={2.5} step={0.1} unit="MPa" onChange={v => update('pressure_mpa', v)} />
            <Slider label="Center frequency" value={params.f0_mhz} min={1.5} max={3.0} step={0.1} unit="MHz" onChange={v => update('f0_mhz', v)} />
            <Slider label="Nonlinearity (B/A)" value={params.bona} min={5.0} max={10.0} step={0.1} unit="" onChange={v => update('bona', v)} />
          </section>

          <section>
            <h2>Acquisition</h2>
            <div className="field">
              <div className="segmented" role="group" aria-label="Acquisition mode">
                {[
                  ['single_focused', '1-Beam'],
                  ['focused_scan', 'Scan'],
                  ['plane', 'Plane'],
                ].map(([k, label]) => (
                  <button key={k} aria-pressed={acqMode === k} onClick={() => setAcqMode(k)}>{label}</button>
                ))}
              </div>
            </div>
            <div className="field" style={{ marginTop: 10 }}>
              <span>Resolution</span>
              <div className="segmented resolution-segmented" role="group" aria-label="Resolution" style={{ marginTop: 5 }}>
                <button aria-pressed={quality === 'fast'} onClick={() => setQuality('fast')}>Fast (0.08 mm)</button>
                <button aria-pressed={quality === 'high'} onClick={() => setQuality('high')}>High (0.06 mm)</button>
              </div>
            </div>
          </section>

          <section className="view-section">
            <h2>View</h2>
            <div className="segmented" role="group" aria-label="View">
              <button aria-pressed={view === 'results'} onClick={() => setView('results')}>Results</button>
              <button aria-pressed={view === 'study'} onClick={() => setView('study')}>Sweeps</button>
            </div>
          </section>

          <button className="primary" onClick={() => start()} disabled={running}>
            <Play size={14} fill="currentColor" />
            {running ? 'Running…' : acqMode === 'focused_scan' ? `Run ${quality === 'fast' ? '11' : '23'}-line scan` : 'Run matched control'}
          </button>
          {error && <p className="error" role="alert">{error}</p>}
        </aside>

        <main>
          {view === 'results' && <>
            <section className="block viewer">
              <div className="block-head">
                <div className="viewer-label">
                  <h3>B-mode</h3>
                  <p>50 dB · depth {depthStart.toFixed(1)}–{depthEnd.toFixed(1)} mm · lateral ±{lateralExtent.toFixed(1)} mm</p>
                </div>
                {isFocusedScan && (
                  <div className="segmented small" role="group" aria-label="Focused scan comparison">
                    <button aria-pressed={scanDisplay === 'harmonic_compare'} onClick={() => setScanDisplay('harmonic_compare')}>Lin vs NL 2f₀</button>
                    <button aria-pressed={scanDisplay === 'bands'} onClick={() => setScanDisplay('bands')}>f₀ vs 2f₀</button>
                  </div>
                )}
              </div>
              <div className="images two">
                <BModeImage title={leftImage.title} tone={leftImage.tone} image={leftImage.data} pixelAspect={pixelAspect} />
                <BModeImage title={rightImage.title} tone={rightImage.tone} image={rightImage.data} pixelAspect={pixelAspect} />
              </div>
              {!result && !running && <p className="hint">Select an acquisition mode and click Run to simulate linear vs. nonlinear propagation.</p>}
            </section>

            <section className="block metrics-block">
              <table className="metrics">
                <thead>
                  <tr><th>Image quality</th>{METRICS.map(([name, , unit]) => <th key={name}>{name}{unit && <small> {unit}</small>}</th>)}</tr>
                </thead>
                <tbody>
                  {metricRows.map(([label, tone, m]) => (
                    <tr key={label}><th scope="row"><i className={`swatch ${tone}`} />{label}</th>{METRICS.map(([, key]) => <td key={key}>{fmt(m?.[key])}</td>)}</tr>
                  ))}
                </tbody>
              </table>
            </section>

            {result?.comparison && (
              <section className="block comparison-summary">
                <h3>Linear / nonlinear RF verification</h3>
                <p>
                  2f₀ RMS: {result.comparison.harmonic_rms_linear_pa.toFixed(2)} Pa (linear) → {result.comparison.harmonic_rms_nonlinear_pa.toFixed(2)} Pa (nonlinear)
                  {' · '}gain: <strong>{result.comparison.harmonic_gain_db} dB</strong>
                  {' · '}residual: <strong>{result.comparison.harmonic_excess_rms_pa.toFixed(3)} Pa</strong>
                </p>
              </section>
            )}

            {rf && spectrum && (
              <section className="block signals">
                <div className="block-head">
                  <h3>Signals</h3>
                  <p>f₀ {spectrum.f0_mhz} MHz · 2f₀ {spectrum.harmonic_mhz} MHz</p>
                </div>
                <div className="charts">
                  <Chart title="RF waveform" values={rfValues} labels={['0 µs', `${rf?.time_us?.at(-1)?.toFixed(1) || '—'} µs`]} />
                  <Chart
                    title="Frequency spectrum (0–10 MHz)"
                    values={spectrumValues}
                    labels={['0 MHz', `${(spectrumMaxMhz / 2).toFixed(0)} MHz`, `${spectrumMaxMhz.toFixed(0)} MHz`]}
                    secondaryValues={linearSpectrumValues}
                    markers={[
                      { label: 'f₀', value: spectrum.f0_mhz || params.f0_mhz, max: spectrumMaxMhz },
                      { label: '2f₀', value: spectrum.harmonic_mhz || 2 * params.f0_mhz, max: spectrumMaxMhz },
                    ]}
                  />
                </div>
              </section>
            )}
          </>}

          {view === 'study' && (
            <section className="block">
              <div className="block-head">
                <p>Matched parameter sweeps: harmonic quality vs. transmit pressure and B/A.</p>
                <button className="ghost" onClick={() => start('experiments')} disabled={running}>{experiment ? 'Run again' : 'Run sweeps'}</button>
              </div>
              {experiment ? (
                <>
                  <div className="study-grid">
                    <StudyTable title="Pressure (MPa)" rows={experiment.pressure} />
                    <StudyTable title="Nonlinearity (B/A)" rows={experiment.bona} />
                  </div>
                  <div className="study-curves">
                    {studyCharts.map(([title, rows, key]) => (
                      <Chart key={title} title={title} values={rows.map(r => r[key])} labels={[String(rows[0].value), String(rows.at(-1).value)]} />
                    ))}
                  </div>
                </>
              ) : (
                <p className="hint">{running ? 'Calculating parameter sweeps…' : 'Click Run sweeps to evaluate pressure and B/A trends.'}</p>
              )}
            </section>
          )}
        </main>
      </div>
    </div>
  );
}
