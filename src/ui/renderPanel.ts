import { debugEvent } from '../gpu/diagnostics';
// Right panel — Render tab: camera, tonemap, quality, export.
import { App, el, slider, signButton, signSpacer, toast, progressToast, type EngineState } from './common';
import { flameToJSON } from '../core/flame';
import { flameToXML } from '../core/flameXML';
import { importFlameFiles } from './flameImport';
import { pickSave, saveBlob, saveText } from './saveFile';
import { renderHiRes, resolveSize, SIZE_OPTIONS, QUALITY_OPTIONS, imageFormatControls } from './hiresExport';
import { openBatchExport } from './batchExport';
import { buildSolidSection } from './solidPanel';
import { imagePut, imageNames } from '../core/libraryStore';
import { FILTER_KERNELS, normFilterKernel, type FilterKernel } from '../gpu/filters';

const SRC = 'render';

// Camera-only numeric controls: preserve exact entered values independently of range step.
function cameraSlider(o: Parameters<typeof slider>[0], mapping?: {
  toDisplay: (v: number) => number; fromDisplay: (v: number) => number;
  min: number; max: number;
}) {
  const root = el('div', 'row');
  const label = el('label', '', o.label);
  const range = el('input');
  range.type = 'range';
  range.min = String(o.min); range.max = String(o.max); range.step = String(o.step);
  range.style.minWidth = '0';
  const field = el('input');
  field.type = 'number'; field.step = 'any';
  field.setAttribute('aria-label', o.label);
  range.setAttribute('aria-label', o.label + ' slider');
  field.style.flex = '0 0 76px'; field.style.width = '76px'; field.style.minWidth = '0';
  field.min = String(mapping?.min ?? o.min);
  field.max = String(mapping?.max ?? o.max);
  let current = o.value;
  const set = (v: number) => {
    current = v;
    range.value = String(v);
    field.value = String(mapping ? mapping.toDisplay(v) : v);
  };
  range.oninput = () => { const v = Number(range.value); set(v); o.onInput(v); };
  field.onchange = () => {
    const n = field.valueAsNumber;
    if (!Number.isFinite(n) || n < Number(field.min) || n > Number(field.max)) { set(current); return; }
    const v = mapping ? mapping.fromDisplay(n) : n;
    set(v); o.onInput(v);
  };
  set(current);
  root.append(label, range);
  root.append(Number(field.min) < 0 && Number(field.max) > 0 ? signButton(field, (n) => {
    if (n < Number(field.min) || n > Number(field.max)) return;
    const v = mapping ? mapping.fromDisplay(n) : n;
    set(v); o.onInput(v);
  }) : signSpacer(), field);
  return { root, set };
}

function cameraCoordinate(label: string, value: number, onChange: (v: number) => void) {
  const root = el('div', 'row');
  const range = el('input');
  range.type = 'range'; range.step = 'any';
  range.style.minWidth = '0';
  range.setAttribute('aria-label', label + ' slider');
  const field = el('input');
  field.type = 'number'; field.step = 'any';
  field.setAttribute('aria-label', label);
  field.style.flex = '0 0 76px'; field.style.width = '76px'; field.style.minWidth = '0';
  let current = value;
  let extent = 2;
  const set = (v: number) => {
    current = v;
    // Expand symmetrically for imported, typed or canvas-panned coordinates.
    while (Math.abs(v) >= extent && extent <= Number.MAX_VALUE / 2) extent *= 2;
    if (Math.abs(v) > extent) extent = Math.abs(v);
    range.min = String(-extent); range.max = String(extent);
    range.value = String(v);
    field.value = String(v);
  };
  const apply = (v: number) => { set(v); onChange(v); };
  range.oninput = () => {
    const v = range.valueAsNumber;
    if (!Number.isFinite(v)) return;
    current = v; field.value = String(v); onChange(v);
  };
  // Rescale only after the drag commits, preserving the selected coordinate.
  range.onchange = () => { set(current); };
  field.onchange = () => {
    const v = field.valueAsNumber;
    if (!Number.isFinite(v)) { set(current); return; }
    apply(v);
  };
  set(value);
  root.append(el('label', '', label), range, signButton(field, apply), field);
  return { root, set };
}

export function buildRenderPanel(app: App, root: HTMLElement, filesRoot: HTMLElement = root) {
  const cam = el('div', 'section');
  cam.append(el('h3', '', 'Camera'));
  const centerX = cameraCoordinate('Center X', app.flame.centerX, (v) => { app.flame.centerX = v; app.commit(SRC); });
  const centerY = cameraCoordinate('Center Y', app.flame.centerY, (v) => { app.flame.centerY = v; app.commit(SRC); });
  const zoomS = cameraSlider({
    label: 'Zoom', min: Math.log2(0.02), max: 6, step: 0.01, value: Math.log2(app.flame.zoom),
    fmt: (v) => (2 ** v).toFixed(2) + '×',
    onInput: (v) => { app.flame.zoom = 2 ** v; app.commit(SRC); },
  }, { toDisplay: (v) => 2 ** v, fromDisplay: Math.log2, min: 0.02, max: 64 });
  const rotS = cameraSlider({
    label: 'Rotation', min: -180, max: 180, step: 1, value: (app.flame.rotation * 180) / Math.PI,
    fmt: (v) => v.toFixed(0) + '°',
    onInput: (v) => { app.flame.rotation = (v * Math.PI) / 180; app.commit(SRC); },
  });
  const pitchS = cameraSlider({
    label: 'Pitch', min: -180, max: 180, step: 1, value: app.flame.camPitch,
    fmt: (v) => v.toFixed(0) + '°',
    onInput: (v) => { app.flame.camPitch = v; app.commit(SRC); },
  });
  const yawS = cameraSlider({
    label: 'Yaw', min: -180, max: 180, step: 1, value: app.flame.camYaw,
    fmt: (v) => v.toFixed(0) + '°',
    onInput: (v) => { app.flame.camYaw = v; app.commit(SRC); },
  });
  const perspS = cameraSlider({
    label: 'Perspective', min: 0, max: 1, step: 0.01, value: app.flame.camPersp,
    onInput: (v) => { app.flame.camPersp = v; app.commit(SRC); },
  });
  const camZS = cameraSlider({
    label: 'Cam Z', min: -2, max: 2, step: 0.01, value: app.flame.camPosZ,
    onInput: (v) => { app.flame.camPosZ = v; app.commit(SRC); },
  });
  const pzRow = el('div', 'row');
  const pzChk = el('input') as HTMLInputElement;
  pzChk.type = 'checkbox';
  pzChk.checked = app.flame.preserveZ;
  const pzLab = el('label', 'check', ' Preserve Z');
  pzLab.prepend(pzChk);
  pzLab.title = "2D variations keep the point's depth instead of flattening it (preserve_z)";
  pzChk.onchange = () => { app.flame.preserveZ = pzChk.checked; app.commit(SRC); };
  pzRow.append(pzLab);
  cam.append(centerX.root, centerY.root, zoomS.root, rotS.root, pitchS.root, yawS.root, perspS.root, camZS.root, pzRow);
  cam.append(el('div', 'hint', 'Drag the canvas to pan · scroll to zoom · drag triangle handles to edit transforms. Pitch/yaw/perspective view the flame in 3D.'));

  // Depth of field + depth fade
  const dof = el('div', 'section');
  dof.append(el('h3', '', 'Depth of field'));
  const dofS = slider({
    label: 'Amount', min: 0, max: 2, step: 0.01, value: app.flame.camDOF ?? 0,
    onInput: (v) => { app.flame.camDOF = v; app.commit(SRC); },
  });
  const dofAreaS = slider({
    label: 'Focus area', min: 0, max: 2, step: 0.01, value: app.flame.camDOFArea ?? 0.5,
    onInput: (v) => { app.flame.camDOFArea = v; app.commit(SRC); },
  });
  const focusZS = slider({
    label: 'Focus Z', min: -2, max: 2, step: 0.01, value: app.flame.focusZ ?? 0,
    onInput: (v) => { app.flame.focusZ = v; app.flame.newDOF = true; app.commit(SRC); },
  });
  const fadeS = slider({
    label: 'Fade', min: 0, max: 1, step: 0.01, value: app.flame.camDOFFade ?? 1,
    onInput: (v) => { app.flame.camDOFFade = v; app.commit(SRC); },
  });
  const dimS = slider({
    label: 'Dimish Z', min: 0, max: 5, step: 0.05, value: app.flame.dimishZ ?? 0,
    onInput: (v) => { app.flame.dimishZ = v; app.commit(SRC); },
  });
  const dimDistS = slider({
    label: 'Dim distance', min: -2, max: 2, step: 0.01, value: app.flame.dimZDist ?? 0,
    onInput: (v) => { app.flame.dimZDist = v; app.commit(SRC); },
  });
  const dimColRow = el('div', 'row');
  dimColRow.append(el('label', '', 'Dim colour'));
  const dimColInp = el('input') as HTMLInputElement;
  dimColInp.type = 'color';
  const toHex3 = (c: number[]) => '#' + c.map((v) => Math.round(v * 255).toString(16).padStart(2, '0')).join('');
  dimColInp.value = toHex3(app.flame.dimZColor ?? [0, 0, 0]);
  dimColInp.addEventListener('input', () => {
    const h = dimColInp.value;
    app.flame.dimZColor = [parseInt(h.slice(1, 3), 16) / 255, parseInt(h.slice(3, 5), 16) / 255, parseInt(h.slice(5, 7), 16) / 255];
    app.commit(SRC);
  });
  dimColRow.append(dimColInp);
  dof.append(dofS.root, dofAreaS.root, focusZS.root, fadeS.root, dimS.root, dimDistS.root, dimColRow);
  dof.append(el('div', 'hint', 'Points away from the focus blur into discs (amount × distance); Dimish Z fades points beyond the dim distance toward the dim colour. Both need depth: use 3D variations, pitch/yaw, or a 3D affine.'));

  const tone = el('div', 'section');
  tone.append(el('h3', '', 'Tone'));
  const brS = slider({
    label: 'Brightness', min: 0.1, max: 8, step: 0.05, value: app.flame.brightness,
    onInput: (v) => { app.flame.brightness = v; app.commitTone(SRC); },
  });
  const gaS = slider({
    label: 'Gamma', min: 1, max: 6, step: 0.05, value: app.flame.gamma,
    onInput: (v) => { app.flame.gamma = v; app.commitTone(SRC); },
  });
  const gtS = slider({
    label: 'Gamma thresh', min: 0, max: 0.2, step: 0.005, value: app.flame.gammaThreshold ?? 0.04,
    fmt: (v) => v.toFixed(3),
    onInput: (v) => { app.flame.gammaThreshold = v; app.commitTone(SRC); },
  });
  const viS = slider({
    label: 'Vibrancy', min: 0, max: 1, step: 0.01, value: app.flame.vibrancy,
    onInput: (v) => { app.flame.vibrancy = v; app.commitTone(SRC); },
  });
  const ctS = slider({
    label: 'Contrast', min: 0.1, max: 3, step: 0.05, value: app.flame.contrast ?? 1,
    onInput: (v) => { app.flame.contrast = v; app.commitTone(SRC); },
  });
  const wlS = slider({
    label: 'White level', min: 100, max: 255, step: 1, value: app.flame.whiteLevel ?? 220,
    fmt: (v) => v.toFixed(0),
    onInput: (v) => { app.flame.whiteLevel = v; app.commitTone(SRC); },
  });
  const sfS = slider({
    label: 'Filter', min: 0, max: 2, step: 0.05, value: app.flame.filterRadius ?? 0,
    onInput: (v) => { app.flame.filterRadius = v; app.commitTone(SRC); },
  });
  sfS.root.title = 'Spatial filter radius (kernel below, over the log-scaled image); 0 = off';
  const fkRow = el('div', 'row');
  fkRow.append(el('label', '', 'Filter kernel'));
  const fkSel = el('select') as HTMLSelectElement;
  for (const k of FILTER_KERNELS) { if (k === 'MITCHELL_SINEPOW') continue; const o = el('option', '', k.toLowerCase().replace(/_/g, ' ')) as HTMLOptionElement; o.value = k; fkSel.append(o); }
  fkSel.title = 'Shape of the spatial filter (Mitchell-smooth is the default; the sine-power kernels are popular for crisp results)';
  fkSel.onchange = () => { app.flame.filterKernel = fkSel.value as FilterKernel; app.commitTone(SRC); };
  fkRow.append(fkSel);
  fkSel.value = normFilterKernel(app.flame.filterKernel);
  const bgRow = el('div', 'row');
  bgRow.append(el('label', '', 'Background'));
  const bgInp = el('input') as HTMLInputElement;
  bgInp.type = 'color';
  const toHex = (c: number[]) => '#' + c.map((v) => Math.round(v * 255).toString(16).padStart(2, '0')).join('');
  bgInp.value = toHex(app.flame.background);
  bgInp.addEventListener('input', () => {
    const h = bgInp.value;
    app.flame.background = [
      parseInt(h.slice(1, 3), 16) / 255,
      parseInt(h.slice(3, 5), 16) / 255,
      parseInt(h.slice(5, 7), 16) / 255,
    ];
    app.commitTone(SRC);
  });
  bgRow.append(bgInp);
  // JWildfire background_image: a picture from the browser's image store, stretched behind the flame
  const biSel = el('select') as HTMLSelectElement;
  biSel.title = 'Background image (JWildfire background_image): stretched to the full image behind the flame; pictures live in this browser\'s image store';
  const fillBi = async () => {
    const names = await imageNames();
    const cur = app.flame.bgImage ?? '';
    biSel.replaceChildren(...[['', 'no image'], ...names.map((n) => [n, n]), ...(cur && !names.includes(cur) ? [[cur, cur + ' (missing)']] : [])].map(([v, t]) => { const o = el('option', '', t) as HTMLOptionElement; o.value = v; return o; }));
    biSel.value = cur;
  };
  void fillBi();
  biSel.onchange = () => { if (biSel.value) app.flame.bgImage = biSel.value; else delete app.flame.bgImage; app.commitTone(SRC); };
  const biLoad = el('button', '', '⬆ image');
  biLoad.title = 'Load a picture (PNG/JPEG/WebP…) into the image store and use it as the background';
  const biFile = el('input') as HTMLInputElement;
  biFile.type = 'file'; biFile.accept = 'image/*'; biFile.style.display = 'none';
  biLoad.onclick = () => biFile.click();
  biFile.onchange = async () => {
    const f = biFile.files?.[0]; biFile.value = '';
    if (!f) return;
    try { await imagePut(f.name, f); app.flame.bgImage = f.name; app.renderer.invalidateBgImage(); await fillBi(); app.commitTone(SRC); }
    catch (e) { alert('Image load failed: ' + (e as Error).message); }
  };
  bgRow.append(biSel, biLoad, biFile);
  const satS = slider({
    label: 'Saturation', min: 0, max: 2, step: 0.01, value: app.flame.saturation ?? 1,
    onInput: (v) => { app.flame.saturation = v; app.commitTone(SRC); },
  });
  satS.root.title = 'JWildfire saturation: shifts the finished pixel by (value − 1) in HSL. 1 = unchanged, 0 = greyscale';
  const fgS = slider({
    label: 'Foreground', min: 0, max: 2, step: 0.01, value: app.flame.fgOpacity ?? 1,
    onInput: (v) => { app.flame.fgOpacity = v; app.commitTone(SRC); },
  });
  fgS.root.title = 'JWildfire foreground opacity: scales the alpha only, so the background shows through more (below 1) or less (above 1)';
  const btRow = el('div', 'row');
  btRow.append(el('label', '', 'Transparent bg'));
  const btChk = el('input') as HTMLInputElement;
  btChk.type = 'checkbox';
  btChk.checked = app.flame.bgTransparency ?? false;
  btChk.title = 'JWildfire bg_transparency: saved PNGs keep the background transparent (the preview always shows it)';
  btChk.onchange = () => { app.flame.bgTransparency = btChk.checked; alphaChk.checked = btChk.checked; app.commitTone(SRC); };
  btRow.append(btChk);
  tone.append(brS.root, gaS.root, gtS.root, viS.root, satS.root, fgS.root, ctS.root, wlS.root, sfS.root, fkRow, bgRow, btRow);

  const perf = el('div', 'section');
  perf.append(el('h3', '', 'Engine'));
  // Draft / Final presets over the engine knobs below (the flame's own DE/filter settings are untouched)
  const modeRow = el('div', 'row');
  modeRow.append(el('label', '', 'Mode'));
  const modeSel = el('select') as HTMLSelectElement;
  for (const [label, v] of [['Draft', 'draft'], ['Final', 'final'], ['Custom', 'custom']] as const) {
    const o = el('option', '', label) as HTMLOptionElement;
    o.value = v;
    modeSel.append(o);
  }
  modeSel.title = 'Draft: responsive editing (balanced speed, DE r ≤ 6, no oversampling, quality cap 1000 — the GPU idles once reached). Final: full quality on screen (fast speed, full DE radius, 2× oversampling, cap 4000). Custom: your own settings below.';
  modeRow.append(modeSel);
  const speedRow = el('div', 'row');
  speedRow.append(el('label', '', 'Speed'));
  const speedSel = el('select') as HTMLSelectElement;
  for (const [label, val] of [['Eco', '1'], ['Balanced', '2'], ['Fast', '4'], ['Furnace', '8']] as const) {
    const o = el('option', '', label) as HTMLOptionElement;
    o.value = val;
    if (val === '2') o.selected = true;
    speedSel.append(o);
  }
  speedSel.onchange = () => {
    app.renderer.passesPerFrame = parseInt(speedSel.value);
    app.renderer.resetAccumulation();
  };
  speedRow.append(speedSel);

  // Density estimation lives on the flame (JWildfire de_radius / de_curve); the
  // live preview caps the estimator radius for speed, exports use it in full.
  const deS = slider({
    label: 'DE radius', min: 0, max: 2, step: 0.05, value: app.flame.deRadius ?? 1,
    onInput: (v) => { app.flame.deRadius = v; app.commitTone(SRC); },
  });
  deS.root.title = 'Density estimation: sparse regions gather from up to radius×9 px of similar density (soft glow), dense structure stays sharp. 0 = off';
  const deCurveS = slider({
    label: 'DE curve', min: 0.05, max: 1, step: 0.05, value: app.flame.deCurve ?? 0.8,
    onInput: (v) => { app.flame.deCurve = v; app.commitTone(SRC); },
  });
  const holdS = slider({
    label: 'Preview hold', min: 0, max: 60, step: 1, value: app.renderer.minDisplaySpp,
    fmt: (v) => (v === 0 ? 'off' : `${v.toFixed(0)} spp`),
    onInput: (v) => { app.renderer.minDisplaySpp = v; },
  });
  holdS.root.title = 'After each edit keep the previous image on screen until the new one has accumulated this many samples per pixel (0 = show every frame). Higher = steadier while dragging, but each update takes longer.';

  const deLiveRow = el('div', 'row');
  deLiveRow.append(el('label', '', 'DE preview'));
  const deLiveSel = el('select') as HTMLSelectElement;
  for (const [label, v] of [['Fast (r ≤ 4)', '4'], ['Balanced (r ≤ 6)', '6'], ['Full', '-1']] as const) {
    const o = el('option', '', label) as HTMLOptionElement;
    o.value = v;
    if (v === '6') o.selected = true;
    deLiveSel.append(o);
  }
  deLiveSel.title = 'Cap on the DE radius while previewing (exports always use the full radius)';
  deLiveSel.onchange = () => { app.renderer.deLiveCap = parseInt(deLiveSel.value); app.renderer.invalidate(); };
  deLiveRow.append(deLiveSel);

  const osRow = el('div', 'row');
  osRow.append(el('label', '', 'Oversample'));
  const osSel = el('select') as HTMLSelectElement;
  for (const [label, v] of [['1× (fast)', '1'], ['2× (AA)', '2']] as const) {
    const o = el('option', '', label) as HTMLOptionElement;
    o.value = v;
    osSel.append(o);
  }
  osSel.title = 'Render the histogram at 2× resolution and box-downsample — smoother edges, ~4× slower convergence';
  osSel.onchange = () => {
    const applied = app.renderer.setOversample(parseInt(osSel.value));
    if (applied !== parseInt(osSel.value)) {
      osSel.value = String(applied);
      alert('Not enough GPU buffer headroom for 2× oversampling at this canvas size.');
    }
  };
  osRow.append(osSel);

  const qRow = el('div', 'row');
  qRow.append(el('label', '', 'Quality cap'));
  const qSel = el('select') as HTMLSelectElement;
  for (const q of [50, 100, 250, 500, 1000, 2000, 4000, 10000]) {
    const o = el('option', '', String(q)) as HTMLOptionElement;
    o.value = String(q);
    if (q === 1000) o.selected = true;
    qSel.append(o);
  }
  qSel.onchange = () => { app.renderer.targetQuality = parseInt(qSel.value); app.renderer.invalidate(); };
  qRow.append(qSel);

  const tRow = el('div', 'row');
  const tLab = el('label', '', 'Stop after');
  tLab.title = 'Wall-clock limit on the live render, in seconds (0 = none). Whichever comes first — this or the quality cap — stops the render, so a heavy flame does not keep the GPU at full load for minutes. Re-render restarts the clock. Exports ignore it.';
  const tIn = el('input') as HTMLInputElement;
  tIn.type = 'number'; tIn.min = '0'; tIn.max = '3600'; tIn.step = '5'; tIn.style.width = '5em';
  const LS_TIME = 'wilderfire.render.timeLimit';
  const savedT = parseFloat(localStorage.getItem(LS_TIME) ?? '');
  app.renderer.timeLimitS = Number.isFinite(savedT) && savedT >= 0 ? savedT : 0;
  tIn.value = String(app.renderer.timeLimitS);
  tIn.onchange = () => {
    const v = Math.max(0, Math.min(3600, parseFloat(tIn.value) || 0));
    tIn.value = String(v);
    app.renderer.timeLimitS = v;
    localStorage.setItem(LS_TIME, String(v));
    app.renderer.invalidate();
  };
  tRow.append(tLab, tIn, el('span', 'hint', 's'));

  const adaptRow = el('div', 'row');
  const adaptChk = el('input') as HTMLInputElement;
  adaptChk.type = 'checkbox';
  const LS_ADAPT = 'wilderfire.render.adaptive';
  adaptChk.checked = localStorage.getItem(LS_ADAPT) !== '0';
  app.renderer.adaptiveBudget = adaptChk.checked;
  const adaptLab = el('label', '', ' Adaptive budget');
  adaptLab.prepend(adaptChk);
  adaptLab.title = 'On a heavy flame (many layers × variations) shrink the work per preview frame so the editor stays responsive; scaled back up when the GPU has headroom. Exports always render at full quality. The status bar shows "budget n%" while it is active.';
  adaptChk.onchange = () => { app.renderer.adaptiveBudget = adaptChk.checked; localStorage.setItem(LS_ADAPT, adaptChk.checked ? '1' : '0'); };
  adaptRow.append(adaptLab);
  const pauseBtn = el('button', '', '⏸ Pause');
  pauseBtn.onclick = () => {
    const p = !app.renderer.isPaused();
    app.renderer.setPaused(p);
    pauseBtn.textContent = p ? '▶ Resume' : '⏸ Pause';
  };
  const restartBtn = el('button', '', '↻ Re-render');
  restartBtn.onclick = () => app.renderer.resetAccumulation();
  const resetBtn = el('button', '', '↺ Reset');
  resetBtn.title = 'Put every Engine setting back to its default: Draft mode (Balanced speed, preview hold 10, DE r ≤ 6, 1× oversampling, cap 1000), adaptive budget on, no time limit, and resume if paused';
  resetBtn.onclick = () => {
    for (const k of [LS_MODE, LS_ADAPT, LS_TIME]) localStorage.removeItem(k);
    adaptChk.checked = true; adaptChk.onchange!(new Event('change'));
    tIn.value = '0'; tIn.onchange!(new Event('change'));
    modeSel.value = 'draft'; applyMode('draft');
    app.renderer.setPaused(false); pauseBtn.textContent = '⏸ Pause';
    app.renderer.resetAccumulation();
  };
  const pRow = el('div', 'btn-row');
  pRow.append(pauseBtn, restartBtn, resetBtn);
  const walkerRow = el('div','row');
  const walkerSel = el('select') as HTMLSelectElement;
  const walkerKey = 'wilderfire.render.previewWalkers';
  for (const n of [4096,8192,16384,32768,65536]) {
    const option = el('option','',n.toLocaleString()) as HTMLOptionElement;
    option.value=String(n); walkerSel.append(option);
  }
  const savedWalkers=localStorage.getItem(walkerKey) ?? '65536';
  walkerSel.value=[...walkerSel.options].some(o=>o.value===savedWalkers)?savedWalkers:'65536';
  app.renderer.setPreviewWalkers(Number(walkerSel.value));
  walkerSel.onchange=()=>{localStorage.setItem(walkerKey,walkerSel.value);app.renderer.setPreviewWalkers(Number(walkerSel.value));};
  walkerSel.title='Live preview only; solid and multilayer flames retain 65,536 walkers. Changing population restarts accumulation.';
  walkerRow.append(el('label','','Preview walkers'),walkerSel);
  resetBtn.addEventListener('click',()=>{walkerSel.value='65536';walkerSel.onchange!(new Event('change'));});
  const fpsRow = el('div','row');
  const fpsSel = el('select') as HTMLSelectElement;
  for (const n of [0,1,2,5,10,15,30,-1]) {
    const option=el('option','',n===0?'Auto':n===-1?'Unlimited':n+' FPS') as HTMLOptionElement;
    option.value=String(n); fpsSel.append(option);
  }
  fpsSel.value='0';
  fpsSel.title='Experimental display refresh limit only; compute continues independently of the cap.';
  fpsSel.onchange=()=>app.renderer.setPreviewFPS(Number(fpsSel.value));
  resetBtn.addEventListener('click',()=>{fpsSel.value='0';app.renderer.setPreviewFPS(0);});
  fpsRow.append(el('label','','Preview FPS (test)'),fpsSel);
  perf.append(modeRow, speedRow, walkerRow, fpsRow, holdS.root, deS.root, deCurveS.root, deLiveRow, osRow, qRow, tRow, adaptRow, pRow);

  const LS_MODE = 'wilderfire.render.mode';
  const MODES: Record<string, { speed: string; hold: number; deLive: string; os: string; q: string }> = {
    draft: { speed: '2', hold: 10, deLive: '6', os: '1', q: '1000' }, // 1000 spp is plenty for the live view and lets the GPU cool down
    final: { speed: '4', hold: 10, deLive: '-1', os: '2', q: '4000' },
  };
  let applyingMode = false;
  const applyMode = (mode: string) => {
    const m = MODES[mode];
    localStorage.setItem(LS_MODE, mode);
    if (!m) return;
    applyingMode = true;
    speedSel.value = m.speed; speedSel.onchange!(new Event('change'));
    holdS.set(m.hold); app.renderer.minDisplaySpp = m.hold;
    deLiveSel.value = m.deLive; deLiveSel.onchange!(new Event('change'));
    osSel.value = String(app.renderer.setOversample(parseInt(m.os))); // silently falls back to 1× without buffer headroom
    qSel.value = m.q; qSel.onchange!(new Event('change'));
    applyingMode = false;
  };
  modeSel.onchange = () => applyMode(modeSel.value);
  // touching any knob by hand switches the mode to Custom
  const toCustom = () => { if (!applyingMode && modeSel.value !== 'custom') { modeSel.value = 'custom'; localStorage.setItem(LS_MODE, 'custom'); } };

  // The assistant's view of the engine: reads and drives these very controls, so the panel and the renderer stay in step.
  const SPEEDS: Record<string, string> = { eco: '1', balanced: '2', fast: '4', furnace: '8' };
  const DE: Record<string, string> = { fast: '4', balanced: '6', full: '-1' };
  const inv = (m: Record<string, string>, v: string, dflt: string) => (Object.entries(m).find(([, x]) => x === v)?.[0] ?? dflt);
  const engineState = (): EngineState => ({
    mode: (modeSel.value === 'draft' || modeSel.value === 'final') ? modeSel.value : 'custom',
    qualityCap: app.renderer.targetQuality, stopAfterS: app.renderer.timeLimitS,
    speed: inv(SPEEDS, speedSel.value, 'balanced') as EngineState['speed'], oversample: app.renderer.oversample === 2 ? 2 : 1,
    dePreview: inv(DE, deLiveSel.value, 'balanced') as EngineState['dePreview'], previewHold: app.renderer.minDisplaySpp,
    adaptiveBudget: adaptChk.checked, paused: app.renderer.isPaused(),
  });
  app.engine = {
    get: engineState,
    set: (p) => {
      const changed: string[] = [];
      if (p.reset) { resetBtn.click(); changed.push('reset'); }
      if (p.mode && p.mode !== 'custom' && MODES[p.mode]) { modeSel.value = p.mode; applyMode(p.mode); changed.push('mode'); }
      if (p.speed && SPEEDS[p.speed]) { speedSel.value = SPEEDS[p.speed]; speedSel.onchange!(new Event('change')); changed.push('speed'); }
      if (p.dePreview && DE[p.dePreview]) { deLiveSel.value = DE[p.dePreview]; deLiveSel.onchange!(new Event('change')); changed.push('dePreview'); }
      if (p.oversample === 1 || p.oversample === 2) { osSel.value = String(p.oversample); osSel.onchange!(new Event('change')); changed.push('oversample'); }
      if (typeof p.qualityCap === 'number' && p.qualityCap > 0) {
        const caps = [...qSel.options].map((o) => parseInt(o.value));
        const cap = caps.reduce((best, c) => (Math.abs(c - p.qualityCap!) < Math.abs(best - p.qualityCap!) ? c : best), caps[0]);
        qSel.value = String(cap); qSel.onchange!(new Event('change')); changed.push('qualityCap');
      }
      if (typeof p.stopAfterS === 'number' && p.stopAfterS >= 0) { tIn.value = String(p.stopAfterS); tIn.onchange!(new Event('change')); changed.push('stopAfterS'); }
      if (typeof p.previewHold === 'number' && p.previewHold >= 0) { const v = Math.min(60, Math.round(p.previewHold)); holdS.set(v); app.renderer.minDisplaySpp = v; toCustom(); changed.push('previewHold'); }
      if (typeof p.adaptiveBudget === 'boolean') { adaptChk.checked = p.adaptiveBudget; adaptChk.onchange!(new Event('change')); changed.push('adaptiveBudget'); }
      if (typeof p.paused === 'boolean' && p.paused !== app.renderer.isPaused()) { pauseBtn.click(); changed.push(p.paused ? 'paused' : 'resumed'); }
      if (p.rerender) { restartBtn.click(); changed.push('rerender'); }
      for (const s of [speedSel, deLiveSel, osSel, qSel]) if (changed.length && changed.some((c) => ['speed', 'dePreview', 'oversample', 'qualityCap'].includes(c)) && !p.mode) { s.dispatchEvent(new Event('change')); break; }
      return { changed, state: engineState() };
    },
  };
  for (const sel of [speedSel, deLiveSel, osSel, qSel]) sel.addEventListener('change', toCustom);
  holdS.root.addEventListener('input', toCustom);
  {
    const saved = localStorage.getItem(LS_MODE) ?? 'draft';
    modeSel.value = saved in MODES || saved === 'custom' ? saved : 'draft';
    if (saved !== 'custom') applyMode(modeSel.value);
  }

  const io = el('div', 'section');
  io.append(el('h3', '', 'Export / Import'));
  const ioRow = el('div', 'btn-row');
  const baseName = () => (app.flame.name || 'wilderfire').replace(/[\\/:*?"<>|]+/g, '_');
  const jsonBtn = el('button', '', '⬇ JSON');
  jsonBtn.onclick = () =>
    saveText(flameToJSON(app.flame), { suggestedName: `${baseName()}.json`, description: 'WilderFire flame (JSON)', mime: 'application/json', ext: '.json' });
  const xmlBtn = el('button', '', '⬇ .flame');
  xmlBtn.title = 'Export as .flame XML (flam3 / Apophysis compatible)';
  xmlBtn.onclick = () =>
    saveText(flameToXML(app.flame, { curves: app.getCurves() }), { suggestedName: `${baseName()}.flame`, description: 'JWildfire flame', mime: 'application/octet-stream', ext: '.flame' });
  const loadBtn = el('button', '', '⬆ Load');
  loadBtn.title = 'Load WilderFire JSON, .flame XML (flam3 / Apophysis / JWildfire), .zip files or PNGs saved by WilderFire/flam3 (the flame is inside) — pick several at once; more than one flame opens a chooser';
  const fileInp = el('input') as HTMLInputElement;
  fileInp.type = 'file';
  fileInp.multiple = true;
  fileInp.accept = '.json,.flame,.flames,.xml,.zip,.png,.jpg,.jpeg,.webp,application/json,application/xml,text/xml,application/zip,image/*';
  fileInp.style.display = 'none';
  fileInp.onchange = async () => {
    const files = Array.from(fileInp.files ?? []);
    if (files.length) await importFlameFiles(app, files);
    fileInp.value = '';
  };
  loadBtn.onclick = () => fileInp.click();
  ioRow.append(jsonBtn, xmlBtn, loadBtn, fileInp);
  io.append(ioRow);

  // Hi-res tiled export (src/ui/hiresExport.ts) + batch queue (src/ui/batchExport.ts)
  const hiRow = el('div', 'btn-row');
  const hiScale = el('select') as HTMLSelectElement;
  hiScale.title = 'Output resolution preset';
  for (const so of [...SIZE_OPTIONS, { label: '720p', value: '1280x720' }, { label: '8K', value: '7680x4320' }, { label: 'Square 2048', value: '2048x2048' }, { label: 'Portrait 1080p', value: '1080x1920' }, { label: 'Custom', value: 'custom' }]) {
    const o = el('option', '', so.label) as HTMLOptionElement;
    o.value = so.value;
    hiScale.append(o);
  }
  const resolution = el('div', 'section');
  resolution.append(el('h3', '', 'Render Resolution'));
  const presetRow = el('div', 'row');
  presetRow.append(el('label', '', 'Preset'), hiScale);
  resolution.append(presetRow);
  const widthField = el('input'), heightField = el('input');
  for (const field of [widthField, heightField]) {
    field.type = 'number'; field.min = '1'; field.max = '16384'; field.step = '1';
    field.style.flex = '1'; field.style.minWidth = '0';
  }
  widthField.setAttribute('aria-label', 'Output width');
  heightField.setAttribute('aria-label', 'Output height');
  for (const [label, field] of [['Width (px)', widthField], ['Height (px)', heightField]] as const) {
    const row = el('div', 'row'); row.append(el('label', '', label), field); resolution.append(row);
  }
  const lock = el('input'); lock.type = 'checkbox';
  const lockLabel = el('label'); lockLabel.append(lock, ' Lock aspect ratio');
  const sizeHint = el('div', 'hint');
  resolution.append(lockLabel, sizeHint);
  let selected = { w: 1920, h: 1080 };
  let ratio = selected.w / selected.h;
  const valid = (n: number) => Number.isInteger(n) && n >= 1 && n <= 16384;
  const applySize = (w: number, h: number) => {
    if (!valid(w) || !valid(h) || w * h > 67108864) {
      widthField.value = String(selected.w); heightField.value = String(selected.h);
      toast('Resolution must be 1–16384 px per side and at most 64 Mi pixels.', 'error'); return false;
    }
    selected = { w, h };
    widthField.value = String(w); heightField.value = String(h);
    sizeHint.textContent = (w * h / 1e6).toFixed(2) + ' MP · ' + (w / h).toFixed(3) + ':1';
    app.setOutputSize(w, h); return true;
  };
  const resolutionKey = 'wilderfire.outputResolution';
  const saveResolution = () => {
    try { localStorage.setItem(resolutionKey, JSON.stringify({ ...selected, preset: hiScale.value, locked: lock.checked, ratio })); } catch { /* storage unavailable */ }
  };
  const editSize = (axis: 'w' | 'h') => {
    let w = widthField.valueAsNumber, h = heightField.valueAsNumber;
    if (lock.checked) {
      if (axis === 'w') h = Math.max(1, Math.round(w / ratio));
      else w = Math.max(1, Math.round(h * ratio));
    }
    if (applySize(w, h)) { hiScale.value = 'custom'; saveResolution(); }
  };
  widthField.onchange = () => editSize('w');
  heightField.onchange = () => editSize('h');
  lock.onchange = () => { ratio = selected.w / selected.h; saveResolution(); };
  hiScale.onchange = () => {
    if (hiScale.value === 'custom') { saveResolution(); return; }
    const { w, h } = resolveSize(hiScale.value, app.renderer.width, app.renderer.height);
    if (applySize(w, h)) ratio = w / h;
    else hiScale.value = 'custom';
    saveResolution();
  };
  hiScale.value = '1920x1080';
  let restored = false;
  try {
    const saved = JSON.parse(localStorage.getItem(resolutionKey) ?? 'null');
    if (saved && valid(saved.w) && valid(saved.h) && saved.w * saved.h <= 67108864) {
      hiScale.value = Array.from(hiScale.options).some(o => o.value === saved.preset) ? saved.preset : 'custom';
      lock.checked = saved.locked === true;
      ratio = lock.checked && Number.isFinite(saved.ratio) && saved.ratio > 0 ? saved.ratio : saved.w / saved.h;
      restored = applySize(saved.w, saved.h);
    }
  } catch { /* invalid or unavailable storage: use default */ }
  if (!restored) applySize(1920, 1080);
  const hiQ = el('select') as HTMLSelectElement;
  for (const q of QUALITY_OPTIONS) {
    const o = el('option', '', q.label) as HTMLOptionElement;
    o.value = q.value;
    if (q.value === '700') o.selected = true;
    hiQ.append(o);
  }
  const sppField = el('input') as HTMLInputElement;
  sppField.type = 'number'; sppField.min = '1'; sppField.max = '100000'; sppField.step = '1'; sppField.value = hiQ.value; sppField.style.width = '76px'; sppField.title = 'Samples per pixel';
  const customQ = el('option', '', 'Custom') as HTMLOptionElement; customQ.value = 'custom'; hiQ.append(customQ);
  hiQ.onchange = () => { if (hiQ.value !== 'custom') sppField.value = hiQ.value; };
  sppField.onchange = () => { hiQ.value = QUALITY_OPTIONS.some(q => q.value === sppField.value) ? sppField.value : 'custom'; };
  const alphaChk = el('input') as HTMLInputElement;
  alphaChk.type = 'checkbox';
  const alphaLab = el('label', '', ' alpha');
  alphaLab.prepend(alphaChk);
  alphaLab.title = 'Transparent background';
  alphaLab.style.color = 'var(--fg-dim)';
  const hiBtn = el('button', 'primary', '⬇ Save PNG');
  const batchBtn = el('button', '', '⬇ Batch…');
  batchBtn.title = 'Export several flames (current + library) at several sizes in one go';
  const encoding = imageFormatControls(alphaChk, () => { hiBtn.textContent = '⬇ Save ' + encoding.info().label; });
  hiBtn.textContent = '⬇ Save ' + encoding.info().label;
  const saveSplit = el('div', 'save-format-split');
  encoding.select.classList.add('save-format-arrow');
  encoding.select.title = 'Choose image format';
  saveSplit.append(hiBtn, encoding.select);
  io.append(encoding.root);
  hiRow.append(saveSplit, hiQ, alphaLab, batchBtn);
  hiRow.style.flexWrap = 'wrap'; io.append(hiRow);
  const exportSettings = el('div', 'row'); exportSettings.style.flexWrap = 'wrap'; exportSettings.append(el('label', '', 'SPP'), sppField); io.append(exportSettings);

  batchBtn.onclick = () => openBatchExport(app);

  hiBtn.onclick = async () => {
    const r = app.renderer;
    const spp = sppField.valueAsNumber;
    if (!Number.isInteger(spp) || spp < 1 || spp > 100000) { toast('Enter a valid SPP (1–100000)', 'error'); return; }
    const format = encoding.format(), info = encoding.info(), compression = encoding.compression();
    const transparent = format !== 'jpeg' && alphaChk.checked;
    const { w: fullW, h: fullH } = selected;
    const target = await pickSave({ suggestedName: `${baseName()}-${fullW}x${fullH}${info.ext}`, description: info.label + ' image', mime: info.mime, ext: info.ext });
    if (!target) return;
    hiBtn.disabled = true;
    encoding.select.disabled = true;
    const controller = new AbortController();
    const started = performance.now();
    let lastUpdate = 0;
    if (app.solo) app.setSolo(false); // exports always render the whole flame
    debugEvent('image export start',{output:app.outputSize});
    r.exporting = true;
    // the file exists (empty) from the moment the dialog closed: say so while the tiles render and the PNG is written
    const busy = progressToast(`Rendering ${fullW}×${fullH} ${info.label} for ${target.name}… (file stays empty until written)`, () => controller.abort());
    let etaRate = 0, etaTime = performance.now(), etaFraction = 0, tileCount = 1, tileDone = 0;
    let stage: 'shared' | 'tiles' | 'finalize' | 'encoding' = 'tiles';
    try {
      const tl = app.flame.motionBlur ? app.timeline() : null;
      const blob = await renderHiRes(r, app.flame, {
        w: fullW, h: fullH, spp, transparent, format, compression, signal: controller.signal, curves: app.getCurves(),
        ...(tl ? { motionBlur: { evalAt: tl.evalAt, t: tl.t0, fps: 25 } } : {}),
        onStage: (next) => { stage = next; if(next==='encoding') busy.set('Encoding image…',1); },
        onPlan: (plan) => { tileCount = plan.count; },
        onTile: (n, total) => {
          tileDone = n;
          busy.set(total > 1 ? `Hi-res: tile ${n}/${total} (${fullW}×${fullH})…` : `Hi-res: rendered ${fullW}×${fullH}, encoding…`);
        },
        onProgress: (f) => {
          const now = performance.now();
          if (f < 1 && now - lastUpdate < 250) return;
          lastUpdate = now;
          const pct = Math.round(f * 100);
          const elapsed = (performance.now() - started) / 1000;
          if (now - etaTime >= 5000 && f > etaFraction) {
            const rate = (f-etaFraction)/((now-etaTime)/1000);
            etaRate = etaRate ? 0.8*etaRate+0.2*rate : rate;
            etaTime=now; etaFraction=f;
          }
          const eta = etaRate > 0 && f > 0.005 ? Math.ceil((1-f)/etaRate) : 0;
          const timing = ` — ${Math.floor(elapsed/60)}m ${Math.floor(elapsed%60)}s elapsed${eta ? `, ~${Math.floor(eta/60)}m ${eta%60}s left` : ''}`;
          const phase = stage === 'shared' ? `Computing ${tileCount} shared tiles` : `${stage === 'finalize' ? 'Finalizing' : 'Rendering'} tile ${Math.min(tileDone+1,tileCount)}/${tileCount}`;
          busy.set(`Hi-res: ${fullW}×${fullH} · ${phase} · ${pct}%${timing}`, f);
        },
      });
      busy.set('Saving ' + info.label + '…', 1);
      await target.write(blob);
      toast(`Saved ${fullW}×${fullH} ${info.label} (${(blob.size / 1e6).toFixed(1)} MB).`);
    } catch (e) {
      toast(controller.signal.aborted ? 'Export cancelled.' : '⚠ ' + (e as Error).message + (/device.*lost/i.test((e as Error).message) ? ' — Reload WilderFire before retrying.' : ''), controller.signal.aborted ? 'info' : 'error');
    } finally {
      debugEvent('image export end',{deviceLost:r.deviceLost});
      r.exporting = false;
      r.setFlame(app.flame);
      busy.close(); hiBtn.disabled = false; encoding.select.disabled = false;
    }
  };

  const solidSec = buildSolidSection(app);
  root.append(cam, dof, solidSec, tone, perf);
  filesRoot.append(resolution, io);

  app.on('flame', (src) => {
    if (src === SRC) return;
    centerX.set(app.flame.centerX); centerY.set(app.flame.centerY);
    zoomS.set(Math.log2(app.flame.zoom));
    rotS.set((app.flame.rotation * 180) / Math.PI);
    pitchS.set(app.flame.camPitch); yawS.set(app.flame.camYaw); perspS.set(app.flame.camPersp); camZS.set(app.flame.camPosZ);
    pzChk.checked = app.flame.preserveZ;
    dofS.set(app.flame.camDOF ?? 0); dofAreaS.set(app.flame.camDOFArea ?? 0.5); focusZS.set(app.flame.focusZ ?? 0); fadeS.set(app.flame.camDOFFade ?? 1);
    dimS.set(app.flame.dimishZ ?? 0); dimDistS.set(app.flame.dimZDist ?? 0); dimColInp.value = toHex3(app.flame.dimZColor ?? [0, 0, 0]);
    brS.set(app.flame.brightness);
    gaS.set(app.flame.gamma);
    gtS.set(app.flame.gammaThreshold ?? 0.04);
    viS.set(app.flame.vibrancy);
    ctS.set(app.flame.contrast ?? 1); wlS.set(app.flame.whiteLevel ?? 220); sfS.set(app.flame.filterRadius ?? 0); fkSel.value = normFilterKernel(app.flame.filterKernel);
    deS.set(app.flame.deRadius ?? 1); deCurveS.set(app.flame.deCurve ?? 0.8);
    satS.set(app.flame.saturation ?? 1); fgS.set(app.flame.fgOpacity ?? 1);
    btChk.checked = alphaChk.checked = app.flame.bgTransparency ?? false;
    // A loaded flame carries JWildfire's own oversampling; apply it (the select still overrides).
    const wantOs = app.flame.oversample ?? 1;
    if (wantOs !== app.renderer.oversample) osSel.value = String(app.renderer.setOversample(wantOs));
    bgInp.value = toHex(app.flame.background);
  });
}
