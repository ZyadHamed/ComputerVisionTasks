import type { ClusterResult, RGB } from './segmentation.models';

export type ClusterView = 'mean' | 'colors' | 'labels';
const BASE_COLORS: RGB[] = [
  [59,130,246], [245,158,11], [22,163,74], [168,85,247],
  [225,72,101], [8,145,178], [234,88,12], [100,116,139],
  [132,204,22], [219,39,119], [14,165,233], [161,98,7],
];

// Stable, distinct display RGB values for all supported cluster counts.
// Many colors will not be perceptually distinguishable in a large legend.
export function clusterPalette(count: number): RGB[] {
  const colors = BASE_COLORS.slice(0, count);
  const used = new Set(colors.map(c => (c[0] << 16) | (c[1] << 8) | c[2]));
  let i = 1;
  while (colors.length < count) {
    // Multiplication by an odd integer permutes the 24-bit integers.
    const code = Math.imul(i++, 0x9e3779) & 0xffffff;
    if (used.has(code) || code === 0 || code === 0xffffff) continue;
    used.add(code);
    colors.push([(code >> 16) & 255, (code >> 8) & 255, code & 255]);
  }
  return colors;
}

export function validateClusterResult(result: ClusterResult): void {
  const {width, height, cluster_count, labels, clusters} = result;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1 ||
      !Number.isInteger(cluster_count) || cluster_count < 1 || cluster_count > width * height ||
      !Array.isArray(labels) || labels.length !== width * height ||
      !Array.isArray(clusters) || clusters.length !== cluster_count) {
    throw new Error('Invalid cluster response. Check that the updated backend is running.');
  }
  const counts = new Uint32Array(cluster_count);
  for (const id of labels) {
    if (!Number.isInteger(id) || id < 0 || id >= cluster_count) throw new Error('Invalid cluster label.');
    counts[id]++;
  }
  for (let id = 0; id < cluster_count; id++) {
    const c = clusters[id];
    if (c.id !== id || c.pixel_count !== counts[id] || !counts[id] ||
        !Array.isArray(c.mean_color) || c.mean_color.length !== 3 ||
        c.mean_color.some(v => !Number.isInteger(v) || v < 0 || v > 255) ||
        !c.anchor || !Number.isInteger(c.anchor.x) || !Number.isInteger(c.anchor.y) ||
        c.anchor.x < 0 || c.anchor.x >= width || c.anchor.y < 0 || c.anchor.y >= height ||
        labels[c.anchor.y * width + c.anchor.x] !== id) throw new Error('Invalid cluster metadata.');
  }
}

export function renderClusterPixels(result: ClusterResult, palette: RGB[], view: ClusterView,
                                    selected: number | null): Uint8ClampedArray {
  const pixels = new Uint8ClampedArray(result.labels.length * 4);
  for (let i = 0; i < result.labels.length; i++) {
    const id = result.labels[i];
    const rgb = view === 'mean' ? result.clusters[id].mean_color : palette[id];
    const offset = i * 4;
    // Keep other regions visible as context when isolating a cluster.
    const opacity = selected === null || selected === id ? 1 : 0.12;
    for (let channel = 0; channel < 3; channel++) {
      pixels[offset + channel] = rgb[channel] * opacity + 245 * (1 - opacity);
    }
    pixels[offset + 3] = 255;
  }
  return pixels;
}

export function renderClusterMask(result: ClusterResult, selected: number): Uint8ClampedArray {
  const pixels = new Uint8ClampedArray(result.labels.length * 4);
  for (let i = 0; i < result.labels.length; i++) {
    const v = result.labels[i] === selected ? 255 : 0;
    pixels.set([v, v, v, 255], i * 4);
  }
  return pixels;
}

export function clusterAt(result: ClusterResult, xFraction: number, yFraction: number): number | null {
  if (!Number.isFinite(xFraction) || !Number.isFinite(yFraction) ||
      xFraction < 0 || yFraction < 0 || xFraction >= 1 || yFraction >= 1) return null;
  const x = Math.floor(xFraction * result.width);
  const y = Math.floor(yFraction * result.height);
  return result.labels[y * result.width + x];
}
