import { debugEvent } from '../gpu/diagnostics';
// MutaGen: a 3×3 grid around the current flame (the centre), each neighbour a mutated copy rendered offscreen —
// JWildfire's MutaGenController, with its typed mutations (core/mutations.ts), the "trend" (mutation type) and
// strength controls, and its probe-based acceptance: a candidate must cover ≥ 32 % of a small render and differ
// from the base on ≥ 18 % of it (up to 10 tries, else the best seen). Click a tile to adopt it.
import { App, el, openModal, toast } from './common';
import { cloneFlame, type Flame } from '../core/flame';
import { applyMutation, coverage, diffCoverage, pixelize, MUTATION_TYPES, type MutationType } from '../core/mutations';

const LS_TREND = 'wilderfire.mutationTrend';
const LS_STRENGTH = 'wilderfire.mutationStrength';

/** One mutated copy of `base`: `n` mutations of `type` (MutaGenController.createMutationTypes for the inner ring:
 *  an edge cell gets one, a corner cell one horizontal and one vertical). */
export function mutateFlameWith(base: Flame, type: MutationType = 'all', strength = 1, n = 1): { flame: Flame; applied: MutationType[] } {
  const f = cloneFlame(base);
  const applied: MutationType[] = [];
  for (let i = 0; i < n; i++) applied.push(applyMutation(f, type, strength));
  f.name = base.name.replace(/-m\d+$/, '') + '-m' + Math.floor(Math.random() * 100);
  return { flame: f, applied };
}
export const mutateFlame = (base: Flame, type: MutationType = 'all', strength = 1, n = 1): Flame => mutateFlameWith(base, type, strength, n).flame;

export function buildMutate(app: App) {
  const qualities = [
    { id: 'fast', label: 'Fast (160² / 80 SPP)', size: 160, spp: 80 },
    { id: 'balanced', label: 'Balanced (192² / 120 SPP)', size: 192, spp: 120 },
    { id: 'detailed', label: 'Detailed (240² / 220 SPP)', size: 240, spp: 220 },
  ];
  const qualityKey = 'wilderfire.mutationPreviewQuality';
  const PROBE_W = 80, PROBE_H = 60, PROBE_SPP = 40; // MutaGenController's probeSize (80×60) — a quick render for the acceptance test
  const MAX_ITER = 10, MIN_RENDER_COVERAGE = 0.32, MIN_DIFF_COVERAGE = 0.18;

  async function render(flame: Flame, w: number, h: number, spp: number): Promise<Uint8ClampedArray<ArrayBuffer>> {
    const r = app.renderer;
    r.setFlame(flame);
    return r.renderRegion({ fullW: w, fullH: h, tileX: 0, tileY: 0, tileW: w, tileH: h, spp, transparent: false, probe: w === PROBE_W && h === PROBE_H && spp === PROBE_SPP, mutationWalkers: w === PROBE_W && h === PROBE_H ? 4096 : w >= 240 ? 16384 : 8192 });
  }

  // Keep just the latest grid (canvases and their captured flame copies) for this app session.
  // A new modal gets the existing elements, not a new GPU render.
  let cachedContent: HTMLElement[] | undefined;
  let activeBody: HTMLElement | undefined;
  let closeModal: (() => void) | undefined;

  function open() {
    if (activeBody?.isConnected) return;
    const { body, close } = openModal('Mutations — click one to adopt it');
    body.closest('.modal-box')?.classList.add('mutation-modal');
    activeBody = body;
    closeModal = close;
    if (cachedContent) { body.append(...cachedContent); return; }
    const tools = el('div', 'btn-row');
    const trendSel = el('select') as HTMLSelectElement;
    trendSel.title = 'Mutation trend — the kind of change every tile gets (JWildfire MutaGen\'s mutation types); All draws one at random per tile';
    for (const t of MUTATION_TYPES) { const o = el('option', '', t.name) as HTMLOptionElement; o.value = t.id; o.title = t.hint; trendSel.append(o); }
    trendSel.value = localStorage.getItem(LS_TREND) ?? 'all';
    if (!trendSel.value) trendSel.value = 'all';
    const strengthInp = el('input') as HTMLInputElement;
    strengthInp.type = 'range'; strengthInp.min = '0.1'; strengthInp.max = '3'; strengthInp.step = '0.1';
    strengthInp.value = localStorage.getItem(LS_STRENGTH) ?? '1';
    strengthInp.title = 'Mutation strength (1 = JWildfire\'s default; scales the size of the changes)';
    const strengthLbl = el('span', 'hint', `strength ${(+strengthInp.value).toFixed(1)}`);
    strengthInp.oninput = () => { strengthLbl.textContent = `strength ${(+strengthInp.value).toFixed(1)}`; localStorage.setItem(LS_STRENGTH, strengthInp.value); };
    trendSel.onchange = () => localStorage.setItem(LS_TREND, trendSel.value);
    const refreshBtn = el('button', 'primary', '↻ New mutations');
    const qualitySel = el('select') as HTMLSelectElement;
    qualitySel.setAttribute('aria-label', 'Mutation preview quality');
    for (const q of qualities) {
      const option = el('option', '', q.label) as HTMLOptionElement;
      option.value = q.id; qualitySel.append(option);
    }
    try { qualitySel.value = localStorage.getItem(qualityKey) ?? 'balanced'; } catch { qualitySel.value = 'balanced'; }
    if (!qualitySel.value) qualitySel.value = 'balanced';
    qualitySel.onchange = () => { try { localStorage.setItem(qualityKey, qualitySel.value); } catch { /* unavailable */ } };
    tools.append(el('span', 'hint', 'Trend'), trendSel, strengthInp, strengthLbl, el('span', 'hint', 'Preview'), qualitySel, refreshBtn);
    const grid = el('div', 'mut-grid');
    const hint = el('div', 'hint', 'Press New mutations to generate eight mutations of the current flame.');
    cachedContent = [tools, grid, hint];
    body.append(...cachedContent);

    let filling = false;
    async function fill() {
      const renderBody = activeBody;
      if (filling || !renderBody?.isConnected || app.renderer.exporting) return;
      // Capture the main flame at the explicit request, not when the window opens.
      const base = cloneFlame(app.flame);
      filling = true;
      refreshBtn.disabled = true;
      qualitySel.disabled = true;
      const q = qualities.find(q => q.id === qualitySel.value) ?? qualities[1];
      const CELL = q.size, SPP = q.spp;
      const started = performance.now();
      hint.textContent = 'Rendering…';
      grid.textContent = '';
      let done = 0;
      let failed = false;
      const type = trendSel.value as MutationType, strength = +strengthInp.value || 1;
      const cells: { item: HTMLElement; canvas: HTMLCanvasElement; tag: HTMLElement; flame: Flame | null; n: number }[] = [];
      for (let i = 0; i < 9; i++) {
        const isCenter = i === 4;
        const dx = (i % 3) - 1, dy = Math.floor(i / 3) - 1;
        const item = el('div', 'mut-item' + (isCenter ? ' center' : ''));
        const cv = el('canvas') as HTMLCanvasElement;
        cv.width = CELL; cv.height = CELL;
        const tag = el('span', 'mut-tag', isCenter ? 'source' : '…');
        item.append(cv, tag);
        grid.append(item);
        cells.push({ item, canvas: cv, tag, flame: isCenter ? base : null, n: isCenter ? 0 : Math.abs(dx) + Math.abs(dy) });
      }
      const adopt = (flame: Flame) => {
        if (filling || !activeBody?.isConnected || app.renderer.exporting) return;
        closeModal?.();
        app.setFlame(cloneFlame(flame));
      };
      const r = app.renderer;
      debugEvent('mutation start',{quality:q.id,size:CELL,spp:SPP,type,strength});
      r.exporting = true;
      try {
        await r.releaseOffscreenBuffers();
        if (!renderBody.isConnected) return;
        // The base picture and reference probe belong to this batch's captured source.
        const basePx = await render(base, CELL, CELL, SPP);
        if (!renderBody.isConnected) return;
        cells[4].canvas.getContext('2d')!.putImageData(new ImageData(basePx, CELL, CELL), 0, 0);
        cells[4].item.onclick = () => adopt(base);
        const baseRef = pixelize(await render(base, PROBE_W, PROBE_H, PROBE_SPP), PROBE_W, PROBE_H);
        for (const cell of cells) {
          if (cell.n === 0) continue;
          if (!renderBody.isConnected) break; // modal was closed mid-render
          type Cand = { flame: Flame; applied: MutationType[] };
          let best: Cand | null = null, bestCov = -1, accepted: Cand | null = null;
          for (let iter = 0; iter < MAX_ITER && !accepted; iter++) {
            if (!renderBody.isConnected) break;
            const cand = mutateFlameWith(base, type, strength, cell.n);
            let px: Uint8ClampedArray<ArrayBuffer>;
            try { px = await render(cand.flame, PROBE_W, PROBE_H, PROBE_SPP); } catch (e) { if (r.deviceLost) throw e; continue; } // skip invalid candidates, not device loss
            let cov = coverage(px, PROBE_W, PROBE_H, base.background, true);
            if (cov > MIN_RENDER_COVERAGE) cov = diffCoverage(px, baseRef, PROBE_W, PROBE_H);
            if (cov > MIN_DIFF_COVERAGE) accepted = cand;
            else if (cov > bestCov) { bestCov = cov; best = cand; }
          }
          if (!renderBody.isConnected) break;
          const chosen = accepted ?? best;
          if (!chosen) continue;
          const flame = chosen.flame;
          cell.flame = flame;
          const px = await render(flame, CELL, CELL, SPP);
          if (!renderBody.isConnected) break;
          cell.canvas.getContext('2d')!.putImageData(new ImageData(px, CELL, CELL), 0, 0);
          const names = chosen.applied.map((id) => MUTATION_TYPES.find((t) => t.id === id)?.name ?? id);
          cell.tag.textContent = names.join(' + ');
          cell.item.title = names.join(' + ');
          cell.item.onclick = () => adopt(flame);
          done++;
          hint.textContent = `Rendering ${done}/8…`;
        }
        hint.textContent = `${done}/8 mutations · ${((performance.now() - started) / 1000).toFixed(1)} s · ${CELL}×${CELL} · ${SPP} SPP. Click a tile to adopt it.`;
      } catch (e) {
        failed = true;
        debugEvent('mutation error',String(e));
        const message = r.deviceLost ? 'GPU device lost. Reload WilderFire to recover.' : 'Mutation render failed: ' + String(e);
        hint.textContent = message;
        toast(message, 'error');
      } finally {
        try { await r.releaseOffscreenBuffers(); } catch (e) { console.warn('Mutation cleanup:', e); }
        if (!failed && !renderBody.isConnected && done < 8) hint.textContent = `${done}/8 mutations · Rendering stopped. Press New mutations to try again.`;
        filling = false;
        refreshBtn.disabled = false;
        qualitySel.disabled = false;
        debugEvent('mutation end',{elapsedMs:performance.now()-started,deviceLost:r.deviceLost});
        r.exporting = false;
        if (!r.deviceLost) r.setFlame(app.flame);
      }
    }

    refreshBtn.onclick = fill;
  }

  return { open };
}
