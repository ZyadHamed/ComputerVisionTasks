export type MethodId = 'thresholding' | 'spectral' | 'kmeans' | 'region-growing' | 'agglomerative' | 'mean-shift';
export type RunAction = 'segment' | 'spectral-analysis' | 'dendrogram-png' | 'dendrogram-json';
export type ParamValue = string | number | boolean | null;
export type Params = Record<string, ParamValue>;
export type Option = { value: string | number; label: string };
export interface Field {
  key: string;
  label: string;
  kind: 'number' | 'select' | 'boolean';
  initial: ParamValue;
  min?: number;
  max?: number;
  step?: number;
  options?: Option[];
  hint?: string;
  optional?: boolean;
  visible?: (values: Params) => boolean;
}
export interface Method {
  id: MethodId;
  name: string;
  short: string;
  category: string;
  description: string;
  path: string;
  fields: Field[];
  maxPixels?: number;
}
const number = (key: string, label: string, initial: number | null, min: number, step = 1, extra: Partial<Field> = {}): Field => ({ key, label, initial, min, step, kind: 'number', ...extra });
const select = (key: string, label: string, initial: string | number, options: Option[], hint?: string): Field => ({ key, label, initial, options, hint, kind: 'select' });
const flag = (key: string, label: string, initial: boolean, hint?: string): Field => ({ key, label, initial, hint, kind: 'boolean' });
const choices = (...values: string[]): Option[] => values.map(value => ({value, label: value.charAt(0).toUpperCase() + value.slice(1)}));
const resizeFields = (size: number): Field[] => [
  flag('grayscale', 'Convert to grayscale', true, 'Uncheck to use RGB colors.'),
  flag('resize', 'Resize before processing', true, 'Original upload is preserved.'),
  number('resize_width', 'Resize width (px)', size, 1, 1, { visible: v => v['resize'] === true }),
  number('resize_height', 'Resize height (px)', size, 1, 1, { visible: v => v['resize'] === true }),
];
export const METHODS: Method[] = [
  { id: 'thresholding', name: 'Binary thresholding', short: 'Otsu / iterative', category: 'Thresholding', path: '/thresholding', description: 'Separate foreground and background using a global or local intensity threshold.', fields: [
    select('method', 'Threshold method', 'otsu', [{value: 'otsu', label: 'Otsu'}, {value: 'iterative', label: 'Iterative'}]),
    select('mode', 'Processing mode', 'global', choices('global', 'local')),
    flag('ignore_black', 'Ignore black pixels', false), flag('invert', 'Invert binary mask', false),
    number('window_size', 'Window size', 31, 1, 1, {hint: 'Local thresholding window.'}),
    number('step', 'Window step', 8, 1), flag('smooth', 'Smooth image', false), number('std_min', 'Minimum standard deviation', 5, 0, 0.1),
  ]},
  { id: 'spectral', name: 'Spectral thresholding', short: 'Multi-level histogram', category: 'Thresholding', path: '/thresholding/spectral', description: 'Segment intensity classes and inspect histogram peaks, thresholds and class means.', fields: [
    number('n_classes', 'Number of classes', null, 2, 1, {optional: true, hint: 'Leave blank for automatic detection.'}),
    number('max_keep', 'Number of smoothing levels', 40, 1),
    number('min_height_frac', 'Minimum peak height fraction', 0.005, 0, 0.001, {max: 1}),
    flag('drop_spikes', 'Drop spikes', true), select('output', 'Initial visualization', 'labels', [{value: 'labels', label: 'Cluster colors'}, {value: 'means', label: 'Mean color'}], 'Switch views after segmentation without rerunning.'),
  ]},
  { id: 'kmeans', name: 'K-Means', short: 'Fixed cluster count', category: 'Segmentation', path: '/segmentation/kmeans', description: 'Partition image colors into a specified number of clusters in RGB or HSV space.', fields: [
    number('k', 'Number of clusters', 3, 1), select('color_space', 'Color space', 'rgb', [{value: 'rgb', label: 'RGB'}, {value: 'hsv', label: 'HSV'}]),
  ]},
  { id: 'region-growing', name: 'Region growing', short: 'Seed-based region', category: 'Segmentation', path: '/segmentation/region-growing', description: 'Grow a connected region from a seed. Click the original image to set the seed coordinates.', fields: [
    number('seed_x', 'Seed X (column)', 150, 0), number('seed_y', 'Seed Y (row)', 150, 0),
    number('threshold', 'Similarity threshold', 0.10, 0, 0.01),
    select('connectivity', 'Connectivity', 4, [{value: 4, label: '4 neighbors'}, {value: 8, label: '8 neighbors'}]),
    flag('gaussian', 'Gaussian smoothing', true), number('gaussian_kernel_size', 'Gaussian kernel size', 5, 1, 2, {hint: 'Positive odd integer.'}),
  ]},
  { id: 'agglomerative', name: 'Agglomerative', short: 'Hierarchical clustering', category: 'Segmentation', path: '/segmentation/agglomerative', maxPixels: 4096, description: 'Merge closest clusters by linkage; inspect the complete hierarchy with a dendrogram.', fields: [
    select('metric', 'Distance metric', 'euclidean', [{value: 'euclidean', label: 'Euclidean'}, {value: 'cosine_similarity', label: 'Cosine distance'}]),
    select('linkage', 'Linkage method', 'mean', [{value:'single',label:'Single'}, {value:'complete',label:'Complete'}, {value:'mean',label:'Mean / average'}, {value:'centroid',label:'Centroid'}, {value:'ward',label:'Ward (SSE)'}]),
    number('num_clusters', 'Number of clusters', 3, 1), ...resizeFields(32),
    number('max_leaves', 'Dendrogram max leaves', 30, 1, 1, {hint: 'Visual truncation only.'}),
  ]},
  { id: 'mean-shift', name: 'Mean Shift', short: 'Density-based clustering', category: 'Segmentation', path: '/segmentation/mean-shift', maxPixels: 65536, description: 'Discover density modes in spatial/color space without choosing a cluster count.', fields: [
    number('spatial_bandwidth', 'Spatial bandwidth (px)', 5, 0.0001, 0.5),
    number('range_bandwidth', 'Range bandwidth', 20, 0.0001, 1),
    number('tolerance', 'Convergence tolerance', 0.01, 0.000001, 0.001),
    number('max_iterations', 'Maximum iterations', 30, 1),
    number('merge_fraction', 'Mode merge fraction', 0.5, 0.0001, 0.05), ...resizeFields(64),
  ]},
];
export function defaults(method: Method): Params {
  return Object.fromEntries(method.fields.map(field => [field.key, field.initial]));
}
export const API_BASE_URL = 'http://localhost:8000';
export interface UploadResponse { message: string; width: number; height: number; channels: number; }
export interface MergeHistory {
  width: number; height: number; pixel_count: number; metric: string; linkage: string; merge_history: number[][];
}
export interface ImageResult { blob: Blob; headers: Record<string, string>; }

// Membership data returned by all segmentation methods.
export type RGB = [number, number, number];
export interface ClusterInfo {
  id: number;
  source_label?: number; // Original algorithm label, before compacting empty classes.
  pixel_count: number;
  mean_color: RGB;
  anchor: {x: number; y: number};
}
export interface ClusterResult {
  width: number;
  height: number;
  cluster_count: number;
  labels: number[]; // row-major: labels[y * width + x]
  clusters: ClusterInfo[]; // contiguous IDs from 0 through cluster_count - 1
}
