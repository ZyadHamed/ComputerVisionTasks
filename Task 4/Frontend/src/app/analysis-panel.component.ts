import { Component, Input } from '@angular/core';
import { JsonPipe } from '@angular/common';

@Component({
  selector: 'app-analysis-panel',
  standalone: true,
  imports: [JsonPipe],
  templateUrl: './analysis-panel.component.html',
  styleUrl: './analysis-panel.component.css',
})
export class AnalysisPanelComponent {
  readonly Math = Math;
  @Input({required: true}) data!: Record<string, unknown>;
  @Input() kind: 'spectral-analysis' | 'dendrogram-json' = 'spectral-analysis';
  get histogram(): number[] { return this.numericArray(this.data['histogram'] ?? this.data['hist']); }
  get smoothed(): number[] { return this.numericArray(this.data['smoothed_histogram'] ?? this.data['smoothed_hist'] ?? this.data['hist_smoothed']); }
  get thresholds(): number[] { return this.numericArray(this.data['thresholds']); }
  get peaks(): number[] { return this.numericArray(this.data['peaks']); }
  get means(): number[] { return this.numericArray(this.data['class_means'] ?? this.data['means']); }
  get merges(): number[][] {
    const rows = this.data['merge_history'];
    return Array.isArray(rows) ? rows.filter((row): row is number[] => Array.isArray(row) && row.length >= 4 && row.every(value => typeof value === 'number')) : [];
  }
  get topRows(): number[][] { return this.merges.slice(0, 100); }
  get lastRows(): number[][] { return this.merges.length > 100 ? this.merges.slice(Math.max(100, this.merges.length - 5)) : []; }
  get histogramMax(): number { return Math.max(1, ...this.histogram, ...this.smoothed); }
  get bins(): number { return Math.max(this.histogram.length, this.smoothed.length, 1); }
  get smoothedLine(): string { const max = this.histogramMax, values = this.smoothed; return values.map((v,i) => `${(40+i*720/Math.max(1, values.length-1)).toFixed(2)},${(195-v/max*165).toFixed(2)}`).join(' '); }
  numericArray(value: unknown): number[] { return Array.isArray(value) && value.every(v => typeof v === 'number' && Number.isFinite(v)) ? value : []; }
  scalar(key: string): string { const value = this.data[key]; return typeof value === 'number' || typeof value === 'string' ? String(value) : '—'; }
  format(value: number): string { return Number.isInteger(value) ? String(value) : value.toFixed(4).replace(/0+$/, '').replace(/\.$/, ''); }
  download(): void {
    const url = URL.createObjectURL(new Blob([JSON.stringify(this.data, null, 2)], {type:'application/json'}));
    const anchor = document.createElement('a'); anchor.href = url; anchor.download = this.kind === 'spectral-analysis' ? 'spectral-analysis.json' : 'merge-history.json'; anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}
