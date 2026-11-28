// Tiny DOM helpers + the shared App context that panels talk to.
import type { Flame, Layer, XForm, RGB } from '../core/flame';
import type { FlameRenderer } from '../gpu/renderer';
import type { MotionCurve } from '../core/motion';

export function el<K extends keyof HTMLElementTagNameMap>(
  tag: K, cls?: string, text?: string,
): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

// Mobile keyboards may omit the minus key even for signed number inputs.
export function signButton(field: HTMLInputElement, apply: (v: number) => void): HTMLButtonElement {
  const btn = el('button', '', '±');
  btn.type = 'button';
  btn.title = 'Reverse numeric sign';
  btn.setAttribute('aria-label', 'Reverse sign of ' + (field.getAttribute('aria-label') ?? 'value'));
  btn.style.flex = '0 0 26px';
  btn.style.padding = '0';
  btn.style.width = '26px';
  btn.style.minWidth = '0';
  btn.style.boxSizing = 'border-box';
  btn.onclick = () => {
    const v = field.valueAsNumber;
    if (Number.isFinite(v)) apply(-v);
  };
  return btn;
}

export function signSpacer(): HTMLElement {
  const spacer = el('span');
  spacer.style.flex = '0 0 26px';
  spacer.style.width = '26px';
  spacer.setAttribute('aria-hidden', 'true');
  return spacer;
}

export interface SliderOpts {
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  fmt?: (v: number) => string;
  onInput: (v: number) => void;
}

export function slider(o: SliderOpts): { root: HTMLElement; set: (v: number) => void } {
  const root = el('div', 'row');
  const lab = el('label', '', o.label);
  const inp = el('input') as HTMLInputElement;
  inp.type = 'range';
  inp.min = String(o.min);
  inp.max = String(o.max);
  inp.step = String(o.step);
  inp.value = String(o.value);
  inp.style.minWidth = '0';
  inp.setAttribute('aria-label', o.label + ' slider');
  const val = el('input');
  val.type = 'number';
  val.step = 'any';
  val.min = String(o.min);
  val.max = String(o.max);
  val.setAttribute('aria-label', o.label);
  val.style.flex = '0 0 76px';
  val.style.width = '76px';
  val.style.minWidth = '0';
  let current = o.value;
  const set = (v: number) => {
    current = v;
    inp.value = String(v);
    val.value = String(v);
    val.title = o.fmt ? o.fmt(v) : String(v);
  };
  inp.addEventListener('input', () => {
    const v = inp.valueAsNumber;
    set(v);
    o.onInput(v);
  });
  val.addEventListener('change', () => {
    const v = val.valueAsNumber;
    if (!Number.isFinite(v) || v < o.min || v > o.max) {
      set(current);
      return;
    }
    // Preserve integer-only controls; fractional controls accept direct precision.
    if (Number.isInteger(o.step) && !Number.isInteger(v)) {
      set(current);
      return;
    }
    set(v);
    o.onInput(v);
  });
  set(current);
  root.append(lab, inp);
  root.append(o.min < 0 && o.max > 0 ? signButton(val, (v) => {
    if (v < o.min || v > o.max) return;
    set(v); o.onInput(v);
  }) : signSpacer(), val);
  return { root, set };
}

export function numberInput(value: number, step: number, onChange: (v: number) => void): HTMLInputElement {
  const inp = el('input') as HTMLInputElement;
  inp.type = 'number';
  inp.step = String(step);
  inp.value = formatNum(value);
  inp.addEventListener('change', () => {
    const v = parseFloat(inp.value);
    if (isFinite(v)) onChange(v);
  });
  return inp;
}

export function formatNum(v: number): string {
  return String(Math.round(v * 10000) / 10000);
}

export type AppEvent = 'flame' | 'select' | 'tone' | 'history' | 'preview' | 'solo' | 'resolution';

const HISTORY_MAX = 100;
const COALESCE_MS = 700;

/** Central app state; panels mutate app.flame then call commit(). */
/** The live-render engine settings as the Render tab exposes them (values as the UI shows them). */
export interface EngineState {
  mode: 'draft' | 'final' | 'custom';
  /** samples per pixel at which the live view stops */
  qualityCap: number;
  /** wall-clock limit in seconds, 0 = none */
  stopAfterS: number;
  speed: 'eco' | 'balanced' | 'fast' | 'furnace';
  oversample: 1 | 2;
  dePreview: 'fast' | 'balanced' | 'full';
  /** samples per pixel before a fresh render replaces the previous image (0 = every frame) */
  previewHold: number;
  adaptiveBudget: boolean;
  paused: boolean;
}
export interface EngineAPI {
  get(): EngineState;
  /** apply any subset; returns what changed (keys) and the resulting state */
  set(patch: Partial<EngineState> & { rerender?: boolean; reset?: boolean }): { changed: string[]; state: EngineState };
}

export class App {
  flame!: Flame;
  renderer!: FlameRenderer;
  outputSize: { w: number; h: number } | null = null;
  setOutputSize(w: number, h: number) { this.outputSize = { w, h }; this.emit('resolution'); }
  layerIdx = 0; // active layer
  selected = 0; // xform index within the active layer; -1 => final xform
  xformClipboard: XForm | null = null; // survives flame switches
  /** Provenance of the loaded flame (dropped file / zip entry / library entry's source); 💾 Save records it. */
  flameSource: string | undefined;
  /** Replace the active layer's gradient (registered by the Gradient tab, which owns the stop editor state). */
  applyPalette: (pal: RGB[]) => void = (pal) => { this.activeLayer.palette = pal; this.commit('palette'); };
  /** Motion-curve bridge, registered by the Anim panel (used by .flame export/import). */
  getCurves: () => MotionCurve[] = () => [];
  /** Engine settings bridge, registered by the Render tab (the assistant's get_engine / set_engine drive the same controls). */
  engine: EngineAPI | null = null;
  setCurves: (curves: MotionCurve[]) => void = () => {};
  /** Animation transport (registered by the Anim panel): keyframe the current flame, play / stop. */
  anim: { addKey(): void; play(): void; stop(): void; keyCount(): number } | null = null;
  /** Theme bridge (registered by main): dark / light, persisted. */
  theme: { get(): 'dark' | 'light'; set(t: 'dark' | 'light'): void } | null = null;
  /** The animation timeline (registered by the Anim panel) for offscreen video renders — null when nothing is animated. */
  timeline: () => { t0: number; total: number; evalAt: (t: number) => Flame } | null = () => null;
  private listeners: { ev: AppEvent; fn: (source: string) => void }[] = [];

  // Undo/redo: JSON snapshots with slider-gesture coalescing.
  private hist: string[] = [];
  private hp = -1;
  private lastSnapSrc = '';
  private lastSnapTime = 0;

  on(ev: AppEvent, fn: (source: string) => void) {
    this.listeners.push({ ev, fn });
  }

  emit(ev: AppEvent, source = '') {
    for (const l of this.listeners) if (l.ev === ev) l.fn(source);
  }

  private snapshot(source: string) {
    const json = JSON.stringify(this.flame);
    if (json === this.hist[this.hp]) return;
    const now = performance.now();
    const coalesce =
      source !== '' &&
      source === this.lastSnapSrc &&
      now - this.lastSnapTime < COALESCE_MS &&
      this.hp >= 1; // keep the gesture's starting state one step back
    if (coalesce) {
      this.hist[this.hp] = json;
    } else {
      this.hist.splice(this.hp + 1);
      this.hist.push(json);
      if (this.hist.length > HISTORY_MAX) this.hist.shift();
      this.hp = this.hist.length - 1;
    }
    this.lastSnapSrc = source;
    this.lastSnapTime = now;
    this.emit('history');
  }

  canUndo() { return this.hp > 0; }
  canRedo() { return this.hp < this.hist.length - 1; }

  undo() {
    if (!this.canUndo()) return;
    this.hp--;
    this.restore();
  }

  redo() {
    if (!this.canRedo()) return;
    this.hp++;
    this.restore();
  }

  get activeLayer(): Layer {
    return this.flame.layers[this.layerIdx] ?? this.flame.layers[0];
  }

  private clampSelection() {
    if (this.layerIdx >= this.flame.layers.length) this.layerIdx = 0;
    const ly = this.activeLayer;
    if (this.selected >= ly.xforms.length) this.selected = 0;
    if (this.selected === -1 && !ly.final) this.selected = 0;
  }

  selectLayer(i: number, source = '') {
    this.layerIdx = Math.max(0, Math.min(i, this.flame.layers.length - 1));
    this.selected = 0;
    this.emit('select', source);
  }

  /** Solo preview: only the selected transform's points are plotted (its dynamics still run through all
   *  transforms — every other transform gets opacity 0 in the render copy). Not part of the flame/history. */
  solo = false;
  private renderFlame(): Flame {
    if (!this.solo || this.selected < 0) return this.flame;
    const f: Flame = { ...this.flame, layers: this.flame.layers.map((ly, li) => li !== this.layerIdx ? ly : { ...ly, xforms: ly.xforms.map((x, i) => (i === this.selected ? x : { ...x, opacity: 0 })) }) };
    return f;
  }
  setSolo(on: boolean) { this.solo = on; this.renderer.setFlame(this.renderFlame()); this.emit('solo'); }

  /** Re-arm the renderer with the current flame after an offscreen render borrowed it (pack thumbnails). */
  resumeRender() { this.renderer.setFlame(this.renderFlame()); }

  private restore() {
    this.flame = JSON.parse(this.hist[this.hp]);
    this.clampSelection();
    this.lastSnapSrc = '';
    this.renderer.setFlame(this.renderFlame());
    this.emit('flame');
    this.emit('select');
    this.emit('history');
  }

  /** Structural or numeric flame change — restarts accumulation. */
  commit(source = '') {
    this.renderer.setFlame(this.renderFlame());
    this.emit('flame', source);
    this.snapshot(source);
  }

  /** Tonemap-only change — no accumulation reset. */
  commitTone(source = '') {
    this.renderer.invalidate();
    this.emit('tone', source);
    this.snapshot(source);
  }

  /** Replace the whole flame (AI / load / randomize / preset). */
  setFlame(f: Flame, source = '') {
    this.flame = f;
    this.layerIdx = 0;
    this.selected = 0;
    this.renderer.setFlame(this.renderFlame());
    this.emit('flame', source);
    this.emit('select', source);
    this.snapshot(''); // never coalesce whole-flame replacements
  }

  select(i: number, source = '') {
    this.selected = i;
    if (this.solo) this.renderer.setFlame(this.renderFlame()); // solo follows the selection
    this.emit('select', source);
  }

  /** Transient flame (animation playback/scrub): renders + overlay only —
   *  no history entry, no panel rebuilds. */
  applyPreview(f: Flame) {
    this.flame = f;
    this.clampSelection();
    this.renderer.setFlame(f);
    this.emit('preview');
  }
}

/** Simple modal dialog; returns the body container and a close function. */
export function openModal(title: string): { body: HTMLElement; close: () => void } {
  const backdrop = el('div', 'modal-backdrop');
  const box = el('div', 'modal-box');
  const head = el('div', 'modal-head');
  head.append(el('span', 'modal-title', title));
  const x = el('button', 'icon', '✕');
  head.append(x);
  const body = el('div', 'modal-body');
  box.append(head, body);
  backdrop.append(box);
  document.body.append(backdrop);
  const close = () => backdrop.remove();
  x.onclick = close;
  backdrop.addEventListener('pointerdown', (e) => { if (e.target === backdrop) close(); });
  return { body, close };
}

export const XFORM_COLORS = [
  '#ff5470', '#3cd070', '#4ba3ff', '#ffb454', '#c792ea',
  '#2ee6d6', '#ff8f40', '#7dd35f', '#ff6ac1', '#8892ff',
  '#e6d735', '#54d7ff', '#ff7070', '#70ffb0', '#d0a0ff', '#ffd070',
];

type StatusEntry = { text: string; fraction?: number; cancel?: () => void; error?: boolean };
let previewEntry: StatusEntry = { text: '—', fraction: 0 };
let notice: StatusEntry | null = null;
let noticeTimer: ReturnType<typeof setTimeout> | undefined;
const activeStatuses = new Map<symbol, StatusEntry>();
let drawStatus = () => {};
export function mountStatus(root: HTMLElement) {
  const line = el('div', 'shared-status-line');
  const message = el('span', 'shared-status-message');
  const cancel = el('button', '', 'Cancel');
  const bar = el('progress'); bar.max = 1;
  bar.setAttribute('aria-label', 'Operation progress');
  line.append(message, cancel); root.append(line, bar);
  drawStatus = () => {
    const entries = Array.from(activeStatuses.values());
    const entry = entries[entries.length - 1] ?? notice ?? previewEntry;
    message.textContent = entry.text; message.title = entry.text;
    root.classList.toggle('error', !!entry.error);
    cancel.hidden = !entry.cancel; cancel.onclick = entry.cancel ?? null;
    if (entry.fraction === undefined) {
      if (entries.length) bar.removeAttribute('value'); else bar.value = 0;
    } else bar.value = Math.min(1, Math.max(0, entry.fraction));
  };
  drawStatus();
}
export function setPreviewStatus(text: string, fraction = 0) {
  previewEntry = { text, fraction }; drawStatus();
}
export function toast(message: string, kind: 'info' | 'error' = 'info', ms = kind === 'error' ? 9000 : 4500): void {
  clearTimeout(noticeTimer);
  notice = { text: message, error: kind === 'error' };
  drawStatus();
  noticeTimer = setTimeout(() => { notice = null; drawStatus(); }, ms);
}
export function progressToast(message: string, cancel?: () => void) {
  const key = Symbol();
  const entry: StatusEntry = { text: message, cancel };
  activeStatuses.set(key, entry); drawStatus();
  return {
    set: (text: string, fraction?: number) => { entry.text = text; entry.fraction = fraction; drawStatus(); },
    close: () => { activeStatuses.delete(key); drawStatus(); },
  };
}

// Standard disclosure controls for direct section headings, including rebuilt transform editors.
export function installSectionDisclosures(root: HTMLElement, key: string) {
  const states: Record<string, boolean> = (() => {
    try { return JSON.parse(localStorage.getItem('wilderfire.sections.' + key) || '{}') || {}; }
    catch { return {}; }
  })();
  const save = () => { try { localStorage.setItem('wilderfire.sections.' + key, JSON.stringify(states)); } catch {} };
  const controls = new Map<HTMLElement, (open: boolean) => void>();
  const scan = () => {
    for (const h of controls.keys()) if (!root.contains(h)) controls.delete(h);
    for (const sec of root.querySelectorAll<HTMLElement>('.section')) {
      for (const head of Array.from(sec.children).filter((n): n is HTMLElement => n instanceof HTMLElement && n.tagName === 'H3')) {
        if (controls.has(head)) continue;
        const nodes: HTMLElement[] = [];
        for (let n = head.nextElementSibling; n && n.tagName !== 'H3'; n = n.nextElementSibling) {
          if (n instanceof HTMLElement) nodes.push(n);
        }
        if (!nodes.length) continue;
        const label = (head.textContent || '').trim();
        const id = label.replace(/Transform T\d+/, 'Transform').replace(/\s*\([^)]*\)\s*$/, '').trim();
        const legacy = head.onclick;
        const defaultOpen = !legacy || nodes[0].style.display !== 'none';
        const body = el('div', 'disclosure-body');
        head.after(body);
        body.append(...nodes);
        head.onclick = null;
        // Legacy sections hide their own single content node; normalize it before wrapping.
        if (legacy && nodes[0].style.display === 'none') nodes[0].style.display = nodes[0].classList.contains('affine-grid') ? 'grid' : 'block';
        head.classList.add('disclosure-heading');
        const button = el('button', 'disclosure-toggle', label);
        button.type = 'button';
        head.replaceChildren(button);
        const apply = (open: boolean) => {
          body.hidden = !open;
          button.setAttribute('aria-expanded', String(open));
          states[id] = open;
          save();
        };
        button.onclick = () => apply(body.hidden);
        controls.set(head, apply);
        apply(states[id] ?? defaultOpen);
      }
    }
  };
  const bar = el('div', 'disclosure-actions');
  for (const [label, open] of [['Expand all', true], ['Collapse all', false]] as const) {
    const b = el('button', '', label);
    b.type = 'button';
    b.onclick = () => { scan(); controls.forEach(apply => apply(open)); };
    bar.append(b);
  }
  root.prepend(bar);
  scan();
  new MutationObserver(scan).observe(root, { childList: true, subtree: true });
}
