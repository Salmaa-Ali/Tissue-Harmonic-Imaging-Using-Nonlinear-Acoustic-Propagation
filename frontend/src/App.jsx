import React, { useEffect, useMemo, useState } from 'react';
import { Download, Play, Waves } from 'lucide-react';

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api';
const DEFAULTS = { pressure_mpa: 1.5, bona: 7, f0_mhz: 2.5, mode: 'nonlinear', tx_mode: 'focused', focus_x_mm: 0, focus_z_mm: 20, seed: 17, device: 'gpu' };

const METRICS = [
  ['Contrast ratio', 'cr_db', 'dB'],
  ['Contrast-to-noise', 'cnr', ''],
  ['Axial FWHM', 'axial_fwhm_mm', 'mm'],
  ['Lateral FWHM', 'lateral_fwhm_mm', 'mm'],
  ['Axial −20 dB width', 'axial_width_20db_mm', 'mm'],
  ['Lateral −20 dB width', 'lateral_width_20db_mm', 'mm'],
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
      <input type="range" aria-label={label} min={min} max={max} step={step} value={value}
        style={{ '--fill': `${progress}%` }} onChange={e => onChange(Number(e.target.value))} />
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
    // Respect the grid's physical pixel spacing so lateral and depth are not stretched.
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
        <thead><tr><th>Value</th><th>Total 2f₀ RMS (Pa)</th><th>Nonlinear excess RMS (Pa)</th><th>Total gain (dB)</th><th>CR (dB)</th><th>CNR</th><th>Axial / lateral FWHM (mm)</th><th>−20 dB widths (mm)</th><th>PSL (dB)</th></tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i}><td>{r.value}</td><td>{Number(r.harmonic_rms_pa).toExponential(2)}</td><td>{Number(r.nonlinear_excess_rms_pa).toExponential(2)}</td><td>{r.harmonic_gain_db}</td><td>{r.cr_db}</td><td>{r.cnr}</td><td>{r.axial_fwhm_mm} / {r.lateral_fwhm_mm}</td><td>{r.axial_width_20db_mm} / {r.lateral_width_20db_mm}</td><td>{r.psl_db}</td></tr>)}</tbody>
      </table>
    </div>
  );
}

export default function App() {
  const [params, setParams] = useState(DEFAULTS), [imageMode, setImageMode] = useState('both'), [view, setView] = useState('results');
  const [job, setJob] = useState(null), [result, setResult] = useState(null), [experiment, setExperiment] = useState(null);
  const [running, setRunning] = useState(false), [error, setError] = useState('');
  const update = (key, value) => setParams(p => ({ ...p, [key]: value }));

  async function start(kind = 'simulation') {
    setRunning(true); setError(''); setJob(null); setResult(null); setExperiment(null);
    try {
      const endpoint = kind === 'simulation' ? 'simulations' : kind === 'comparison' ? 'comparisons' : 'experiments';
      const res = await fetch(`${API}/${endpoint}`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ...params, device: 'gpu' }) });
      if (!res.ok) throw new Error(`The server returned ${res.status}. Check that the backend is running.`);
      setJob(await res.json());
      setView(kind === 'experiments' ? 'study' : 'results');
    } catch (e) { setRunning(false); setError(e.message || 'Could not reach the simulation server.'); }
  }

  useEffect(() => {
    if (!job?.id || !['queued', 'running'].includes(job.status)) return;
    let live = true;
    const poll = async () => {
      try {
        const res = await fetch(`${API}/jobs/${job.id}`), data = await res.json();
        if (!live) return;
        setJob(data);
        if (data.status === 'complete') { setRunning(false); data.kind === 'experiment' ? setExperiment(data.result) : setResult(data.result); }
        if (data.status === 'failed') { setRunning(false); setError(data.error || 'The simulation failed.'); }
      } catch { if (live) { setRunning(false); setError('Lost connection to the simulation server.'); } }
    };
    const timer = setInterval(poll, 650); poll();
    return () => { live = false; clearInterval(timer); };
  }, [job?.id, job?.status]);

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
  const depthStart = result?.z_mm?.[0] ?? 4;
  const depthEnd = result?.z_mm?.at(-1) ?? 26.9;
  const lateralExtent = Math.max(Math.abs(result?.x_mm?.[0] ?? -11.1), Math.abs(result?.x_mm?.at(-1) ?? 11.1));
  const pixelAspect = (result?.config?.dx_mm ?? 0.2) / (result?.config?.dz_mm ?? 0.16);
  const fm = result?.metrics?.fundamental, hm = result?.metrics?.harmonic;
  const studyCharts = experiment ? [
    ['Nonlinear 2f₀ excess vs pressure', experiment.pressure, 'nonlinear_excess_rms_pa'],
    ['Nonlinear 2f₀ excess vs B/A', experiment.bona, 'nonlinear_excess_rms_pa'],
    ['CNR vs pressure', experiment.pressure, 'cnr'],
    ['CNR vs B/A', experiment.bona, 'cnr'],
    ['CR vs pressure', experiment.pressure, 'cr_db'],
    ['CR vs B/A', experiment.bona, 'cr_db'],
  ] : [];
  const fmt = v => (v ?? '—');
  const status = running ? (job?.message || 'Running') : result || experiment ? 'Complete' : 'Idle';
  const state = running ? 'busy' : result || experiment ? 'done' : 'idle';

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand"><Waves size={18} strokeWidth={2} /><b>THI Studio</b><span>Tissue harmonic imaging simulator</span></div>
        <span className={`status ${state}`}><i />{status}</span>
        {(result || experiment) && <button className="ghost" onClick={() => job?.id && (window.location.href = `${API}/jobs/${job.id}/download`)}><Download size={14} />Export</button>}
      </header>
      {running && <div className="bar"><i style={{ width: `${job?.progress ?? 5}%` }} /></div>}

      <div className="layout">
        <aside className="panel">
          <section>
            <h2>Transmit</h2>
            <Slider label="Peak pressure" value={params.pressure_mpa} min={0.5} max={2.5} step={0.1} unit="MPa" onChange={v => update('pressure_mpa', v)} />
            <Slider label="Center frequency" value={params.f0_mhz} min={1.5} max={3} step={0.1} unit="MHz" onChange={v => update('f0_mhz', v)} />
            <div className="field">
              <span>Beam mode</span>
              <div className="segmented" role="group" aria-label="Beam mode">
                {['focused', 'plane'].map(m => <button key={m} aria-pressed={params.tx_mode === m} onClick={() => update('tx_mode', m)}>{m[0].toUpperCase() + m.slice(1)}</button>)}
              </div>
            </div>
          </section>
          <section>
            <h2>Tissue</h2>
            <Slider label="Nonlinearity (B/A)" value={params.bona} min={5} max={10} step={0.1} unit="" onChange={v => update('bona', v)} />
            <div className="field">
              <span>Propagation</span>
              <div className="segmented" role="group" aria-label="Propagation">
                {['linear', 'nonlinear'].map(m => <button key={m} aria-pressed={params.mode === m} onClick={() => update('mode', m)}>{m[0].toUpperCase() + m.slice(1)}</button>)}
              </div>
            </div>
          </section>
          <section className="view-section">
            <h2>View</h2>
            <div className="segmented" role="group" aria-label="View">
              <button aria-pressed={view === 'results'} onClick={() => setView('results')}>Results</button>
              <button aria-pressed={view === 'study'} onClick={() => setView('study')}>Study</button>
            </div>
          </section>
          <button className="primary" onClick={() => start()} disabled={running}><Play size={14} fill="currentColor" />{running ? 'Running…' : 'Run simulation'}</button>
          <button className="ghost control-run" onClick={() => start('comparison')} disabled={running}>Run linear / nonlinear control</button>
          {error && <p className="error" role="alert">{error}</p>}
        </aside>

        <main>
          {view === 'results' && <>
            <section className="block viewer">
              <div className="block-head">
                <div className="viewer-label"><h3>B-mode</h3><p>50 dB range · depth {depthStart.toFixed(1)}–{depthEnd.toFixed(1)} mm · lateral ±{lateralExtent.toFixed(1)} mm</p></div>
                <div className="segmented small" role="group" aria-label="Image">
                  {[['both', 'Compare'], ['fundamental', 'Fundamental'], ['harmonic', 'Harmonic']].map(([k, l]) => <button key={k} aria-pressed={imageMode === k} onClick={() => setImageMode(k)}>{l}</button>)}
                </div>
              </div>
              <div className={`images ${imageMode === 'both' ? 'two' : ''}`}>
                {imageMode !== 'harmonic' && <BModeImage title="Fundamental (f₀)" tone="f" image={result?.images_db?.fundamental} pixelAspect={pixelAspect} />}
                {imageMode !== 'fundamental' && <BModeImage title="Second harmonic (2f₀)" tone="h" image={result?.images_db?.harmonic} pixelAspect={pixelAspect} />}
              </div>
              {!result && !running && <p className="hint">Set parameters and run a simulation to generate images.</p>}
            </section>

            <section className="block metrics-block">
              <table className="metrics">
                <thead><tr><th>Image quality</th>{METRICS.map(([name, , unit]) => <th key={name}>{name}{unit && <small> {unit}</small>}</th>)}</tr></thead>
                <tbody>{[['Fundamental', 'f', fm], ['Harmonic', 'h', hm]].map(([label, tone, m]) => (
                  <tr key={label}><th scope="row"><i className={`swatch ${tone}`} />{label}</th>{METRICS.map(([name, key]) => <td key={key}>{fmt(m?.[key])}</td>)}</tr>
                ))}</tbody>
              </table>
            </section>

            {result?.comparison && <section className="block comparison-summary">
              <h3>Linear / nonlinear verification</h3>
              <p>Second-harmonic band RMS: {result.comparison.harmonic_rms_linear_pa.toExponential(3)} Pa (linear) → {result.comparison.harmonic_rms_nonlinear_pa.toExponential(3)} Pa (nonlinear)</p>
              <p>2f₀ gain: <strong>{result.comparison.harmonic_gain_db} dB</strong> · f₀ change: {result.comparison.fundamental_gain_db} dB</p>
              <p>Nonlinear-minus-linear 2f₀ component: <strong>{result.comparison.harmonic_excess_rms_pa.toExponential(3)} Pa RMS</strong> ({result.comparison.harmonic_excess_db_vs_linear} dB relative to linear-band RMS)</p>
            </section>}

            <section className="block signals">
              <div className="block-head">
                <h3>Signals</h3>
                {spectrum && <p>f₀ {spectrum.f0_mhz} MHz · 2f₀ {spectrum.harmonic_mhz} MHz</p>}
              </div>
              <div className="charts">
                <Chart title="RF waveform" values={rfValues} labels={['0 µs', `${rf?.time_us?.at(-1)?.toFixed(1) || '—'} µs`]} />
                <Chart title="Frequency spectrum (0–10 MHz)" values={spectrumValues} labels={['0 MHz', `${(spectrumMaxMhz/2).toFixed(0)} MHz`, `${spectrumMaxMhz.toFixed(0)} MHz`]}
                  secondaryValues={linearSpectrumValues}
                  markers={spectrum ? [{ label: 'f₀', value: spectrum.f0_mhz || params.f0_mhz, max: spectrumMaxMhz }, { label: '2f₀', value: spectrum.harmonic_mhz || 2 * params.f0_mhz, max: spectrumMaxMhz }] : []} />
              </div>
            </section>
          </>}

          {view === 'study' && <section className="block">
            <div className="block-head">
              <p>Harmonic image quality as pressure and B/A vary.</p>
              <button className="ghost" onClick={() => start('experiments')} disabled={running}>{experiment ? 'Run again' : 'Run study'}</button>
            </div>
            {experiment
              ? <>
                  <div className="study-grid"><StudyTable title="Pressure (MPa)" rows={experiment.pressure} /><StudyTable title="Nonlinearity (B/A)" rows={experiment.bona} /></div>
                  <div className="study-curves">{studyCharts.map(([title, rows, key]) => <Chart key={title} title={title} values={rows.map(r => r[key])} labels={[String(rows[0].value), String(rows.at(-1).value)]} />)}</div>
                </>
              : <p className="hint">{running ? 'Calculating…' : 'Run the study to compare settings.'}</p>}
          </section>}
        </main>
      </div>
    </div>
  );
}
