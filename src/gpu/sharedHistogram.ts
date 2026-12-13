// Reference implementation for shared sample routing. Not wired into the renderer.
// Records use the existing histogram's four unsigned fixed-point contributions.
export interface SampleRecord { x: number; y: number; r: number; g: number; b: number; density: number }
export interface HistogramTile { x: number; y: number; w: number; h: number; pad: number }
export function accumulateTile(records: Iterable<SampleRecord>, tile: HistogramTile, hist: Uint32Array) {
  const stride = tile.w + 2 * tile.pad, height = tile.h + 2 * tile.pad;
  if (hist.length !== stride * height * 4) throw new Error('Histogram size mismatch');
  for (const s of records) {
    const x = s.x - tile.x + tile.pad, y = s.y - tile.y + tile.pad;
    if (x < 0 || y < 0 || x >= stride || y >= height) continue;
    const i = (y * stride + x) * 4;
    hist[i] += s.r; hist[i+1] += s.g; hist[i+2] += s.b; hist[i+3] += s.density;
  }
}
// Host-backed reference: route each batch to all intersecting padded tiles.
// A production GPU implementation needs bounded staging and a measured transfer budget.
export function routeBatch(records: readonly SampleRecord[], tiles: readonly HistogramTile[], histograms: readonly Uint32Array[]) {
  if (tiles.length !== histograms.length) throw new Error('Tile count mismatch');
  for (let i = 0; i < tiles.length; i++) accumulateTile(records, tiles[i], histograms[i]);
}
export function sharedHistogramCost(w: number, h: number, spp: number, tiles: number, recordBytes = 20) {
  const samples = w*h*spp;
  return { samples, repeatedSamples: samples*tiles, histogramBytes: w*h*16,
    worstCaseRecordBytes: samples*recordBytes };
}
