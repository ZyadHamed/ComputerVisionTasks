import { Component, OnDestroy, OnInit } from '@angular/core';
import { MethodControlsComponent } from './method-controls.component';
import { ImagePanelComponent } from './image-panel.component';
import { AnalysisPanelComponent } from './analysis-panel.component';
import { ClusterResultComponent } from './cluster-result.component';
import { validateClusterResult } from './cluster-visualization';
import { ClusterResult, defaults, Method, MethodId, METHODS, Params, ParamValue, RunAction, UploadResponse } from './segmentation.models';
import { describeError, SegmentationApiService } from './segmentation-api.service';

@Component({
  selector: 'app-segmentation-workspace',
  standalone: true,
  imports: [MethodControlsComponent, ImagePanelComponent, AnalysisPanelComponent, ClusterResultComponent],
  templateUrl: './segmentation-workspace.component.html',
  styleUrl: './segmentation-workspace.component.css',
})
export class SegmentationWorkspaceComponent implements OnInit, OnDestroy {
  readonly methods = METHODS;
  readonly settings = Object.fromEntries(METHODS.map(m => [m.id, defaults(m)])) as Record<MethodId, Params>;
  activeMethod: MethodId = 'thresholding';
  source: Blob | undefined;
  sourceName = '';
  sourceUrl = '';
  sourceWidth = 0;
  sourceHeight = 0;
  sourceChannels: number | null = null;
  resultUrl = '';
  resultName = '';
  resultTitle = '';
  clusterResult: ClusterResult | null = null;
  resultParams: Params | null = null;
  resultHeaders: Record<string, string> = {};
  analysis: Record<string, unknown> | null = null;
  analysisKind: 'spectral-analysis' | 'dendrogram-json' = 'spectral-analysis';
  elapsedMs: number | null = null;
  busy = false;
  busyLabel = '';
  notice = '';
  noticeType: 'info' | 'success' | 'error' = 'info';
  healthState: 'checking' | 'online' | 'offline' = 'checking';
  healthMessage = '';
  dragging = false;
  private destroyed = false;

  constructor(public readonly api: SegmentationApiService) {}
  get method(): Method { return this.methods.find(m => m.id === this.activeMethod)!; }
  get values(): Params { return this.settings[this.activeMethod]; }
  get sourcePixels(): number | null { return this.sourceWidth && this.sourceHeight ? this.sourceWidth * this.sourceHeight : null; }
  get seedX(): number { return Number(this.settings['region-growing']['seed_x']); }
  get seedY(): number { return Number(this.settings['region-growing']['seed_y']); }
  get resultStats(): {label: string; value: string}[] {
    const names: Record<string, string> = {'X-Threshold':'Threshold', 'X-Thresholds':'Thresholds', 'X-Class-Count':'Classes', 'X-Uniformity':'Uniformity', 'X-Cluster-Count':'Clusters'};
    const stats = Object.entries(this.resultHeaders).map(([key, value]) => ({label: names[key] ?? key, value}));
    if (this.elapsedMs !== null) stats.push({label: 'Request time', value: this.elapsedMs >= 1000 ? `${(this.elapsedMs/1000).toFixed(2)} s` : `${Math.round(this.elapsedMs)} ms`});
    return stats;
  }
  get initialClusterView(): 'mean' | 'colors' { return this.activeMethod === 'spectral' && this.resultParams?.['output'] === 'means' ? 'mean' : 'colors'; }
  get runDetails(): {key: string; value: string}[] { return Object.entries(this.resultParams ?? {}).filter(([, value]) => value !== null).map(([key, value]) => ({key, value: String(value)})); }
  ngOnInit(): void { void this.checkHealth(); }
  ngOnDestroy(): void { this.destroyed = true; this.release(this.sourceUrl); this.release(this.resultUrl); }
  private release(url: string): void { if (url) URL.revokeObjectURL(url); }
  private message(text: string, type: 'info' | 'success' | 'error' = 'info'): void { this.notice = text; this.noticeType = type; }
  async checkHealth(): Promise<void> {
    this.healthState = 'checking';
    try { const data = await this.api.health(); this.healthState = 'online'; this.healthMessage = data.message; }
    catch (error) { this.healthState = 'offline'; this.healthMessage = await describeError(error); }
  }
  selectMethod(id: MethodId): void { if (!this.busy && this.activeMethod !== id) { this.activeMethod = id; this.clearResult(); this.notice = ''; } }
  updateValue(event: {key: string; value: ParamValue}): void {
    this.values[event.key] = event.value;
    if (this.activeMethod === 'agglomerative' && this.values['linkage'] === 'ward') this.values['metric'] = 'euclidean';
  }
  reset(): void { this.settings[this.activeMethod] = defaults(this.method); this.adjustSeed(); }
  pickSeed(seed: {x: number; y: number}): void { this.settings['region-growing']['seed_x'] = seed.x; this.settings['region-growing']['seed_y'] = seed.y; }
  private adjustSeed(): void {
    if (this.sourceWidth && this.sourceHeight && (this.seedX >= this.sourceWidth || this.seedY >= this.sourceHeight)) this.pickSeed({x: Math.floor(this.sourceWidth/2), y: Math.floor(this.sourceHeight/2)});
  }
  clearResult(): void {
    this.clusterResult = null;
    this.release(this.resultUrl); this.resultUrl = ''; this.resultName = ''; this.resultTitle = ''; this.analysis = null; this.resultParams = null; this.resultHeaders = {}; this.elapsedMs = null;
  }
  private begin(label: string): void { this.busy = true; this.busyLabel = label; this.message(label + '…'); }
  private end(): void { this.busy = false; this.busyLabel = ''; }
  async onFile(event: Event): Promise<void> {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0]; input.value = '';
    if (file) await this.upload(file);
  }
  onDrag(event: DragEvent): void { event.preventDefault(); if (!this.busy) this.dragging = true; }
  onDrop(event: DragEvent): void { event.preventDefault(); this.dragging = false; const file = event.dataTransfer?.files[0]; if (file && !this.busy) void this.upload(file); }
  async upload(file: File): Promise<void> {
    if (this.busy) return;
    this.begin('Uploading image');
    try {
      const metadata = await this.api.upload(file, file.name);
      // Retrieve the saved PNG for consistent decoding and preview (including TIFF etc.).
      const blob = await this.api.latest();
      await this.setSource(blob, file.name, metadata);
      this.healthState = 'online'; this.message('Image uploaded and saved. Ready for segmentation.', 'success');
    } catch (error) { this.message(await describeError(error), 'error'); }
    finally { this.end(); }
  }
  async loadLatest(): Promise<void> {
    if (this.busy) return;
    this.begin('Loading latest image');
    try { await this.setSource(await this.api.latest(), 'latest-image.png'); this.healthState = 'online'; this.message('Latest saved image loaded.', 'success'); }
    catch (error) { this.message(await describeError(error), 'error'); }
    finally { this.end(); }
  }
  private async setSource(blob: Blob, name: string, metadata?: UploadResponse): Promise<void> {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    try {
      await new Promise<void>((resolve, reject) => { img.onload = () => resolve(); img.onerror = () => reject(new Error('The saved image could not be displayed.')); img.src = url; });
    } catch (error) { this.release(url); throw error; }
    if (this.destroyed) { this.release(url); return; }
    this.release(this.sourceUrl); this.sourceUrl = url; this.source = blob; this.sourceName = name;
    this.sourceWidth = img.naturalWidth; this.sourceHeight = img.naturalHeight; this.sourceChannels = metadata?.channels ?? null;
    this.adjustSeed(); this.clearResult();
  }
  private validate(action: RunAction): void {
    if (!this.source) throw new Error('Upload or load an image first.');
    const v = this.values;
    for (const f of this.method.fields) {
      if (f.kind !== 'number' || (f.visible && !f.visible(v)) || (f.key === 'max_leaves' && action !== 'dendrogram-png') || (f.key === 'num_clusters' && action !== 'segment')) continue;
      const x = v[f.key];
      if (x === null && f.optional) continue;
      if (typeof x !== 'number' || !Number.isFinite(x)) throw new Error(`${f.label} must be a number.`);
      if ((f.min !== undefined && x < f.min) || (f.max !== undefined && x > f.max)) throw new Error(`${f.label} is outside the allowed range.`);
      if ((f.step ?? 1) >= 1 && !Number.isInteger(x) && !['range_bandwidth'].includes(f.key)) throw new Error(`${f.label} must be an integer.`);
    }
    if (this.activeMethod === 'region-growing') {
      if (this.seedX >= this.sourceWidth || this.seedY >= this.sourceHeight) throw new Error('The seed must be inside the original image.');
      if (v['gaussian'] === true && Number(v['gaussian_kernel_size']) % 2 !== 1) throw new Error('Gaussian kernel size must be odd.');
    }
    if (this.method.maxPixels) {
      const pixels = v['resize'] === true ? Number(v['resize_width']) * Number(v['resize_height']) : this.sourceWidth * this.sourceHeight;
      if (pixels > this.method.maxPixels) throw new Error(`Resize the image to at most ${this.method.maxPixels.toLocaleString()} pixels.`);
      if (this.activeMethod === 'agglomerative') {
        if (action === 'segment' && Number(v['num_clusters']) > pixels) throw new Error('Cluster count cannot exceed the number of processing pixels.');
        if (action !== 'segment' && pixels < 2) throw new Error('A dendrogram requires at least two pixels.');
      }
    }
    if (this.activeMethod === 'kmeans' && Number(v['k']) > this.sourceWidth * this.sourceHeight) throw new Error('Cluster count cannot exceed the number of pixels.');
  }
  async run(action: RunAction): Promise<void> {
    if (this.busy) return;
    try { this.validate(action); } catch (error) { this.message(await describeError(error), 'error'); return; }
    const method = this.method, params = {...this.values}, source = this.source;
    // A saved PNG is sent as a file for each operation to keep the preview and
    // the processed image identical even when another client changes latest.
    const title = action === 'segment' ? `${method.name} result` : action === 'spectral-analysis' ? 'Spectral analysis' : action === 'dendrogram-json' ? 'Dendrogram merge history' : 'Agglomerative dendrogram';
    this.clearResult(); this.begin(action === 'segment' ? 'Segmenting' : 'Analyzing');
    const start = performance.now();
    try {
      if (action === 'spectral-analysis' || action === 'dendrogram-json') {
        const data = await this.api.json(method, action, params, source);
        this.analysis = data as unknown as Record<string, unknown>; this.analysisKind = action;
      } else if (action === 'segment') {
        const {result: data, headers} = await this.api.clusterResult(method, params, source);
        if (this.destroyed) return;
        validateClusterResult(data);
        this.clusterResult = data;
        this.resultHeaders = {...headers, 'X-Cluster-Count': String(data.cluster_count)};
        this.resultName = `${method.id}-segmented.png`;
      } else {
        const data = await this.api.image(method, action, params, source);
        if (this.destroyed) return;
        this.resultUrl = URL.createObjectURL(data.blob); this.resultHeaders = data.headers;
        this.resultName = 'dendrogram.png';
      }
      this.resultTitle = title; this.resultParams = params; this.elapsedMs = performance.now() - start; this.healthState = 'online';
      this.message(`${title} received successfully.`, 'success');
    } catch (error) { this.message(await describeError(error), 'error'); }
    finally { this.end(); }
  }
}
