import { Component, OnDestroy, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import {
  FaceLabService, Detector, DetectionMethod, RecognitionMode, OutputFormat,
  DetectionResult, RecognitionResult, Metrics, Parameters, errorMessage
} from './face-lab.service';
import { loadImage, renderOverlay } from './face-overlay';

type Workspace = 'detection' | 'recognition' | 'performance';
type Preview = { title: string; url: string; method?: Detector; count: number | null; elapsed: number | null; format: OutputFormat };
type MetricCard = { key: string; label: string; value: string };
const DETECTOR_NAMES: Record<DetectionMethod, string> = {
  custom: 'Custom cascade', haar: 'Haar Cascade', yunet: 'YuNet', compare: 'Compare all'
};
const DETECTORS: Detector[] = ['custom', 'haar', 'yunet'];
const METRIC_LABELS: Record<string, string> = {
  accuracy: 'Accuracy', validation_accuracy: 'Validation accuracy', test_accuracy: 'Test accuracy',
  roc_auc: 'ROC-AUC', auc: 'ROC-AUC', best_k: 'Principal components (K)',
  best_alpha: 'Whitening alpha', number_of_identities: 'Identities', gallery_images: 'Gallery images',
  evaluation_images: 'Evaluation images', correct_predictions: 'Correct predictions',
  wrong_predictions: 'Wrong predictions', similarity_threshold: 'Similarity threshold',
  precision: 'Precision', recall: 'Recall', f1_score: 'F1 score', eer: 'Equal error rate',
  train_accuracy: 'Training accuracy'
};
const RATE_KEYS = new Set(['accuracy', 'validation_accuracy', 'test_accuracy', 'train_accuracy', 'precision', 'recall', 'f1', 'f1_score', 'eer', 'fpr', 'tpr']);

@Component({
  selector: 'app-face-workspace', standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './face-workspace.component.html',
  styleUrl: './face-workspace.component.css'
})
export class FaceWorkspaceComponent implements OnInit, OnDestroy {
  workspace: Workspace = 'detection';
  detector: DetectionMethod = 'yunet';
  recognitionMode: RecognitionMode = 'group';
  reportMode: RecognitionMode = 'dataset';
  outputFormat: OutputFormat = 'json';
  readonly detectorNames = DETECTOR_NAMES;
  readonly detectors = DETECTORS;
  readonly tabs: { value: Workspace; icon: string; title: string; desc: string }[] = [
    { value: 'detection', icon: '◎', title: 'Face detection', desc: 'Custom cascade, Haar and YuNet' },
    { value: 'recognition', icon: '⌗', title: 'Face recognition', desc: 'Dataset and group PCA' },
    { value: 'performance', icon: '▥', title: 'Model performance', desc: 'Metrics and ROC evaluation' }
  ];
  custom = { min_neighbors: 3, min_face: 60, step: 1, scale: 1.25 };
  haar = { min_neighbors: 5, min_face: 20, scale_factor: 1.05 };
  yunet = { score_threshold: 0.60, nms_threshold: 0.30, top_k: 5000 };
  group = { score_threshold: 0.60, nms_threshold: 0.30, top_k: 5000 };
  similarityThreshold: number | null = null;
  showLandmarks = true;
  source: Blob | null = null;
  sourceUrl = '';
  sourceName = '';
  width = 0;
  height = 0;
  busy = false;
  busyLabel = '';
  dragging = false;
  status: 'checking' | 'online' | 'offline' = 'checking';
  notice = '';
  noticeType: 'success' | 'error' | 'info' = 'info';
  previews: Preview[] = [];
  detections: DetectionResult[] = [];
  recognition: RecognitionResult | null = null;
  resultFormat: OutputFormat | null = null;
  resultMethod = '';
  count: number | null = null;
  recognizedCount: number | null = null;
  elapsed: number | null = null;
  metrics: Metrics | null = null;
  metricCards: MetricCard[] = [];
  reportBusy = false;
  reportError = '';
  rocError = '';
  rocUrl = '';
  private reportGeneration = 0;
  private destroyed = false;

  constructor(public readonly api: FaceLabService) {}

  ngOnInit(): void {
    void this.checkConnection();
    void this.restoreLatest(true);
  }
  ngOnDestroy(): void {
    this.destroyed = true;
    this.reportGeneration++;
    if (this.sourceUrl) URL.revokeObjectURL(this.sourceUrl);
    if (this.rocUrl) URL.revokeObjectURL(this.rocUrl);
    this.clearResults();
  }
  get heading(): string { return this.tabs.find(t => t.value === this.workspace)!.title; }
  get description(): string {
    if (this.workspace === 'detection') return 'Inspect face locations and compare three detection pipelines.';
    if (this.workspace === 'recognition') return 'Recognize enrolled faces using the two pretrained Eigenfaces models.';
    return 'Inspect saved evaluation metrics and the ROC curve without retraining.';
  }
  get activeMethod(): string {
    return this.workspace === 'recognition'
      ? (this.recognitionMode === 'dataset' ? 'Olivetti PCA' : 'LFW PCA')
      : DETECTOR_NAMES[this.detector];
  }
  get pipeline(): string[] {
    if (this.workspace === 'performance') return ['Saved reports', 'Metrics + ROC'];
    if (this.workspace === 'recognition') return this.recognitionMode === 'dataset'
      ? ['Cropped face', 'PCA + whitening', 'Similarity'] : ['YuNet', 'Align eyes', 'PCA + similarity'];
    return this.detector === 'compare' ? ['Same source', '3 detectors', 'Compare'] : ['Input', this.activeMethod, 'Bounding boxes'];
  }
  get runLabel(): string {
    return this.workspace === 'recognition' ? 'Recognize faces' : this.detector === 'compare' ? 'Compare detectors' : 'Detect faces';
  }
  get resultReady(): boolean { return this.resultFormat !== null; }
  get totalCompared(): number | null { return this.detections.length ? this.detections.length : null; }
  get mainMetricLabel(): string { return this.detector === 'compare' && this.workspace === 'detection' ? 'DETECTORS' : 'FACES'; }
  get mainMetricValue(): number | null {
    return this.workspace === 'detection' && this.detector === 'compare' ? (this.resultReady ? 3 : null) : this.count;
  }
  get primaryMetricCards(): MetricCard[] {
    const order = ['validation_accuracy', 'accuracy', 'test_accuracy', 'roc_auc', 'auc', 'best_k', 'number_of_identities'];
    return [...this.metricCards].sort((a,b) => {
      const rank = (key: string) => order.includes(key) ? order.indexOf(key) : order.length;
      return rank(a.key) - rank(b.key);
    }).slice(0, 4);
  }
  get otherMetricCards(): MetricCard[] {
    const primary = new Set(this.primaryMetricCards.map(item => item.key));
    return this.metricCards.filter(item => !primary.has(item.key));
  }

  async checkConnection(): Promise<void> {
    this.status = 'checking';
    try { await this.api.getStatus(); if (!this.destroyed) this.status = 'online'; }
    catch { if (!this.destroyed) this.status = 'offline'; }
  }
  setWorkspace(workspace: Workspace): void {
    if (this.busy || this.workspace === workspace) return;
    this.workspace = workspace;
    this.notice = '';
    this.clearResults();
    if (workspace === 'performance') void this.loadReport();
  }
  setDetector(detector: DetectionMethod): void {
    if (this.detector === detector || this.busy) return;
    this.detector = detector; this.clearResults(); this.notice = '';
  }
  setRecognitionMode(mode: RecognitionMode): void {
    if (this.recognitionMode === mode || this.busy) return;
    this.recognitionMode = mode; this.similarityThreshold = null;
    this.clearResults(); this.notice = '';
  }
  setReportMode(mode: RecognitionMode): void {
    if (this.reportMode === mode) return;
    this.reportMode = mode;
    void this.loadReport();
  }
  resetParameters(): void {
    if (this.workspace === 'detection') {
      if (this.detector === 'custom') this.custom = { min_neighbors: 3, min_face: 60, step: 1, scale: 1.25 };
      if (this.detector === 'haar') this.haar = { min_neighbors: 5, min_face: 20, scale_factor: 1.05 };
      if (this.detector === 'yunet') this.yunet = { score_threshold: 0.60, nms_threshold: 0.30, top_k: 5000 };
    } else {
      this.group = { score_threshold: 0.60, nms_threshold: 0.30, top_k: 5000 };
      this.similarityThreshold = null;
    }
    this.showLandmarks = true;
    this.setNotice('Default parameters restored. Run the operation to apply them.', 'info');
  }
  setNotice(text: string, type: 'info' | 'success' | 'error' = 'info'): void {
    this.notice = text; this.noticeType = type;
  }
  private clearResults(): void {
    this.previews.forEach(preview => URL.revokeObjectURL(preview.url));
    this.previews = []; this.detections = []; this.recognition = null;
    this.resultFormat = null; this.resultMethod = ''; this.count = null; this.recognizedCount = null; this.elapsed = null;
  }
  private async setSource(blob: Blob, name: string): Promise<void> {
    const image = await loadImage(blob);
    if (this.destroyed) return;
    if (this.sourceUrl) URL.revokeObjectURL(this.sourceUrl);
    this.source = blob;
    this.sourceUrl = URL.createObjectURL(blob);
    this.sourceName = name;
    this.width = image.naturalWidth; this.height = image.naturalHeight;
    this.clearResults();
  }
  async restoreLatest(silent = false): Promise<void> {
    if (this.busy) return;
    this.busy = true; this.busyLabel = 'Loading saved image…';
    try {
      const blob = await this.api.getLatestImage();
      await this.setSource(blob, 'Latest saved image.png');
      this.status = 'online';
      if (!silent) this.setNotice('Latest saved image restored.', 'success');
    } catch (err) {
      if (!silent) this.setNotice(await errorMessage(err), 'error');
    } finally { this.busy = false; this.busyLabel = ''; }
  }
  onFile(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0]; input.value = '';
    if (file) void this.upload(file);
  }
  onDragOver(event: DragEvent): void { event.preventDefault(); if (!this.busy) this.dragging = true; }
  onDrop(event: DragEvent): void {
    event.preventDefault(); this.dragging = false;
    const file = event.dataTransfer?.files[0];
    if (!this.busy && file) void this.upload(file);
  }
  async upload(file: File): Promise<void> {
    if (this.busy) return;
    this.busy = true; this.busyLabel = 'Uploading image…'; this.notice = '';
    try {
      await this.api.uploadImage(file);
      // Display the lossless image returned by the server, not an independently decoded upload.
      const blob = await this.api.getLatestImage();
      await this.setSource(blob, file.name);
      this.status = 'online';
      this.setNotice('Image saved successfully. Both workspaces reuse this source.', 'success');
    } catch (err) {
      // The server may have accepted a new image even if the subsequent preview failed.
      // Clear stale local state instead of running an operation on a mismatched source.
      this.clearResults();
      if (this.sourceUrl) URL.revokeObjectURL(this.sourceUrl);
      this.source = null; this.sourceUrl = ''; this.sourceName = ''; this.width = 0; this.height = 0;
      this.setNotice(await errorMessage(err), 'error');
    } finally { this.busy = false; this.busyLabel = ''; }
  }
  private validateNumber(value: number | null, label: string, min: number, max = Infinity, integer = false): void {
    if (value === null || !Number.isFinite(value) || value < min || value > max || (integer && !Number.isInteger(value))) {
      throw new Error(`${label} must be ${integer ? 'an integer' : 'a number'} ${max === Infinity ? `at least ${min}` : `between ${min} and ${max}`}.`);
    }
  }
  private validateYuNet(p: typeof this.yunet): void {
    this.validateNumber(p.score_threshold, 'Score threshold', 0, 1);
    this.validateNumber(p.nms_threshold, 'NMS threshold', 0, 1);
    this.validateNumber(p.top_k, 'Top K', 1, 10000, true);
  }
  private operation(): {path: string; parameters: Parameters} {
    if (this.workspace === 'recognition') {
      if (this.similarityThreshold !== null) this.validateNumber(this.similarityThreshold, 'Similarity threshold', -1, 1);
      if (this.recognitionMode === 'group') this.validateYuNet(this.group);
      return {
        path: '/face-recognition/pca',
        parameters: { mode: this.recognitionMode, similarity_threshold: this.similarityThreshold,
          ...(this.recognitionMode === 'group' ? this.group : {}) }
      };
    }
    if (this.detector === 'custom') {
      this.validateNumber(this.custom.min_neighbors, 'Minimum neighbors', 1, Infinity, true);
      this.validateNumber(this.custom.min_face, 'Minimum face size', 1, Infinity, true);
      this.validateNumber(this.custom.step, 'Sliding-window step', 1, Infinity, true);
      this.validateNumber(this.custom.scale, 'Scale', 1.01);
    } else if (this.detector === 'haar') {
      this.validateNumber(this.haar.scale_factor, 'Scale factor', 1.000000001);
      this.validateNumber(this.haar.min_neighbors, 'Minimum neighbors', 0, Infinity, true);
      this.validateNumber(this.haar.min_face, 'Minimum face size', 1, Infinity, true);
    } else if (this.detector === 'yunet') this.validateYuNet(this.yunet);
    const parameters = this.detector === 'custom' ? this.custom : this.detector === 'haar' ? this.haar : this.detector === 'yunet' ? this.yunet : {};
    return { path: `/face-detection/${this.detector}`, parameters };
  }
  async run(): Promise<void> {
    if (this.busy || !this.source || this.workspace === 'performance') return;
    let request: {path: string; parameters: Parameters};
    try { request = this.operation(); } catch (err) { this.setNotice(await errorMessage(err), 'error'); return; }
    this.busy = true; this.busyLabel = this.detector === 'compare' && this.workspace === 'detection' ? 'Comparing detectors…' : 'Processing image…';
    this.notice = '';
    const format = this.outputFormat;
    try {
      // The latest image is shared on the backend. Refresh the exact source before each operation.
      const source = await this.api.getLatestImage();
      // PNG bytes may differ after another client uploads; the source is refreshed accordingly.
      await this.setSource(source, this.sourceName || 'Latest saved image.png');
      this.resultMethod = this.activeMethod;
      if (format === 'json') {
        const result = await this.api.runJson(request.path, request.parameters);
        if ('results' in result) {
          this.detections = DETECTORS.map(method => result.results[method]);
          this.elapsed = this.detections.reduce((sum, item) => sum + item.elapsed_ms, 0);
          for (const item of this.detections) {
            const blob = await renderOverlay(source, item.faces, this.showLandmarks);
            this.previews.push({title: DETECTOR_NAMES[item.method], method: item.method, url: URL.createObjectURL(blob), count: item.face_count, elapsed: item.elapsed_ms, format});
          }
        } else if ('mode' in result) {
          this.recognition = result; this.count = result.face_count; this.recognizedCount = result.recognized_face_count;
          this.elapsed = result.elapsed_ms;
          const blob = await renderOverlay(source, result.faces, false);
          this.previews.push({title: 'Recognized faces', url: URL.createObjectURL(blob), count: result.face_count, elapsed: result.elapsed_ms, format});
        } else {
          this.detections = [result]; this.count = result.face_count; this.elapsed = result.elapsed_ms;
          const blob = await renderOverlay(source, result.faces, this.showLandmarks);
          this.previews.push({title: 'Detected faces', method: result.method, url: URL.createObjectURL(blob), count: result.face_count, elapsed: result.elapsed_ms, format});
        }
      } else {
        const response = await this.api.runPng(request.path, request.parameters);
        if (!response.body) throw new Error('The backend did not return an image.');
        await loadImage(response.body);
        const header = (name: string): number | null => {
          const value = response.headers.get(name); return value !== null && Number.isFinite(Number(value)) ? Number(value) : null;
        };
        this.count = header('X-Face-Count');
        this.recognizedCount = header('X-Recognized-Face-Count');
        this.elapsed = header('X-Execution-Time-Ms');
        this.previews.push({ title: this.detector === 'compare' && this.workspace === 'detection' ? 'Detector comparison' : 'Processed image',
          url: URL.createObjectURL(response.body), count: this.count, elapsed: this.elapsed, format });
      }
      this.resultFormat = format;
      this.status = 'online';
      this.setNotice('Operation completed successfully.', 'success');
    } catch (err) {
      this.clearResults(); this.setNotice(await errorMessage(err), 'error');
    } finally { this.busy = false; this.busyLabel = ''; }
  }
  formatNumber(value: number | null, digits = 0): string {
    return value === null || !Number.isFinite(value) ? '—' : value.toFixed(digits);
  }
  download(url: string, filename: string): void {
    if (!url) return;
    const anchor = document.createElement('a'); anchor.href = url; anchor.download = filename; anchor.click();
  }
  downloadMetrics(): void {
    if (!this.metrics) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(this.metrics, null, 2)], {type: 'application/json'}));
    this.download(url, `${this.reportMode}-metrics.json`);
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  private makeMetricCards(metrics: Metrics): MetricCard[] {
    return Object.entries(metrics).filter(([, value]) => value === null || ['number', 'string', 'boolean'].includes(typeof value)).map(([key, value]) => {
      let formatted: string;
      if (value === null) formatted = '—';
      else if (typeof value === 'number') {
        formatted = RATE_KEYS.has(key) && value >= 0 && value <= 1 ? `${(value * 100).toFixed(2)}%`
          : (key === 'roc_auc' || key === 'auc') ? value.toFixed(4)
          : Number.isInteger(value) ? value.toLocaleString() : value.toFixed(4).replace(/0+$/, '').replace(/\.$/, '');
      } else formatted = String(value);
      return { key, label: METRIC_LABELS[key] || key.replace(/_/g, ' ').replace(/^./, c => c.toUpperCase()), value: formatted };
    });
  }
  async loadReport(): Promise<void> {
    const generation = ++this.reportGeneration;
    const mode = this.reportMode;
    this.reportBusy = true; this.reportError = ''; this.rocError = ''; this.metrics = null; this.metricCards = [];
    if (this.rocUrl) { URL.revokeObjectURL(this.rocUrl); this.rocUrl = ''; }
    // Fetch independent resources separately: a missing report does not hide a valid ROC.
    await Promise.all([
      this.api.getMetrics(mode).then(metrics => {
        if (this.destroyed || generation !== this.reportGeneration) return;
        this.metrics = metrics; this.metricCards = this.makeMetricCards(metrics);
      }).catch(async err => {
        const message = await errorMessage(err);
        if (!this.destroyed && generation === this.reportGeneration) this.reportError = message;
      }),
      this.api.getRoc().then(async blob => {
        await loadImage(blob);
        if (!this.destroyed && generation === this.reportGeneration) this.rocUrl = URL.createObjectURL(blob);
      }).catch(async err => {
        const message = await errorMessage(err);
        if (!this.destroyed && generation === this.reportGeneration) this.rocError = message;
      })
    ]);
    if (!this.destroyed && generation === this.reportGeneration) this.reportBusy = false;
  }
}
