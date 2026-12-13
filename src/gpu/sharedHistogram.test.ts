import { describe, expect, it } from 'vitest';
import { routeBatch, sharedHistogramCost } from './sharedHistogram';
describe('shared histogram reference', () => {
  it('duplicates boundary samples into padding without duplicating core pixels', () => {
    const tiles = [{x:0,y:0,w:2,h:2,pad:1},{x:2,y:0,w:2,h:2,pad:1}];
    const hist = tiles.map(() => new Uint32Array(64));
    const sample = {x:2,y:0,r:3,g:5,b:7,density:256};
    routeBatch([sample],tiles,hist);
    routeBatch([sample],tiles,hist);
    expect(Array.from(hist[0].slice(28,32))).toEqual([6,10,14,512]);
    expect(Array.from(hist[1].slice(20,24))).toEqual([6,10,14,512]);
  });
  it('models 4K allocation and repeated workload', () => {
    const c = sharedHistogramCost(3840,2160,700,6);
    expect(c.samples).toBe(5806080000);
    expect(c.repeatedSamples).toBe(34836480000);
    expect(c.histogramBytes).toBe(132710400);
  });
});
