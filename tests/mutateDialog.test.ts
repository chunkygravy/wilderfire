import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { cloneFlame, defaultFlame, type Flame } from '../src/core/flame';
import type { App } from '../src/ui/common';
import { buildMutate } from '../src/ui/mutate';
import { GREY } from './helpers';

// Exercise the actual dialog and its DOM lifecycle without requiring a WebGPU device.
vi.mock('../src/core/mutations', () => ({
  MUTATION_TYPES: [{ id: 'all', name: 'All', hint: '' }, { id: 'affine', name: 'Affine', hint: '' }],
  applyMutation: (f: Flame) => { f.brightness += 1; return 'affine'; },
  coverage: () => 1,
  diffCoverage: () => 1,
  pixelize: (px: Uint8ClampedArray) => px,
}));

function makeApp() {
  const flame = defaultFlame(GREY);
  flame.name = 'Source';
  let current = flame;
  const rendered: Flame[] = [];
  const renderer = {
    exporting: false,
    deviceLost: false,
    releaseOffscreenBuffers: vi.fn(async () => {}),
    setFlame: vi.fn((f: Flame) => { current = f; }),
    renderRegion: vi.fn(async (region: { fullW: number; fullH: number }) => {
      rendered.push(cloneFlame(current));
      return new Uint8ClampedArray(region.fullW * region.fullH * 4);
    }),
  };
  const app = {
    flame,
    renderer,
    setFlame: vi.fn((f: Flame) => { app.flame = f; }),
  };
  return { app, renderer, rendered, dialog: buildMutate(app as unknown as App) };
}
const refresh = () => document.querySelector<HTMLButtonElement>('.mutation-modal button.primary')!;
const tiles = () => Array.from(document.querySelectorAll<HTMLElement>('.mut-item'));
const close = () => document.querySelector<HTMLButtonElement>('.mutation-modal .modal-head button')!.click();

beforeEach(() => {
  localStorage.clear();
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({ putImageData: vi.fn() } as never);
  vi.stubGlobal('ImageData', class {});
});
afterEach(() => {
  document.body.replaceChildren();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('mutation dialog lifecycle', () => {
  it('renders only on request, preserves all previews and adopts multiple siblings without rerendering', async () => {
    const { app, renderer, rendered, dialog } = makeApp();
    dialog.open();
    expect(tiles()).toHaveLength(0);
    expect(renderer.renderRegion).not.toHaveBeenCalled();
    refresh().click();
    await vi.waitFor(() => expect(refresh().disabled).toBe(false));
    const batch = tiles();
    expect(batch).toHaveLength(9);
    expect(batch.every(tile => !!tile.onclick)).toBe(true);
    const count = renderer.renderRegion.mock.calls.length;
    const first = rendered[3], second = rendered[5];
    batch[0].click();
    expect(app.flame).toEqual(first);
    expect(document.querySelector('.mutation-modal')).toBeNull();
    // Changes to the main flame must also leave the cached mutation untouched.
    app.flame.brightness = 999;
    dialog.open();
    expect(tiles()[0]).toBe(batch[0]);
    expect(tiles()[1]).toBe(batch[1]);
    expect(renderer.renderRegion).toHaveBeenCalledTimes(count);
    tiles()[1].click();
    expect(app.flame).toEqual(second);
    dialog.open();
    tiles()[0].click();
    expect(app.flame).toEqual(first);
    dialog.open();
    const start = rendered.length;
    const source = cloneFlame(app.flame);
    refresh().click();
    await vi.waitFor(() => expect(refresh().disabled).toBe(false));
    expect(rendered[start]).toEqual(source);
    expect(tiles()[0]).not.toBe(batch[0]);
    expect(tiles()).toHaveLength(9);
  });

  it('does not restart or overlap GPU work when reopened during cancellation', async () => {
    const { renderer, dialog } = makeApp();
    let resolveRender!: (px: Uint8ClampedArray<ArrayBuffer>) => void;
    renderer.renderRegion.mockImplementationOnce(() => new Promise(resolve => { resolveRender = resolve; }));
    dialog.open();
    refresh().click();
    await vi.waitFor(() => expect(renderer.renderRegion).toHaveBeenCalledTimes(1));
    close();
    dialog.open();
    expect(refresh().disabled).toBe(true);
    expect(renderer.renderRegion).toHaveBeenCalledTimes(1);
    resolveRender(new Uint8ClampedArray(192 * 192 * 4));
    await vi.waitFor(() => expect(refresh().disabled).toBe(false));
    expect(renderer.renderRegion).toHaveBeenCalledTimes(1);
    expect(renderer.exporting).toBe(false);
    refresh().click();
    await vi.waitFor(() => expect(refresh().disabled).toBe(false));
    expect(tiles().every(tile => !!tile.onclick)).toBe(true);
  });
});
