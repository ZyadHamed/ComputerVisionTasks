import { AfterViewInit, Component, ElementRef, Input, OnChanges, ViewChild } from '@angular/core';
import type { ClusterInfo, ClusterResult, RGB } from './segmentation.models';
import { ClusterView, clusterAt, clusterPalette, renderClusterMask, renderClusterPixels } from './cluster-visualization';

@Component({
  selector: 'app-cluster-result',
  standalone: true,
  templateUrl: './cluster-result.component.html',
  styleUrl: './cluster-result.component.css',
})
export class ClusterResultComponent implements OnChanges, AfterViewInit {
  @Input({required: true}) result!: ClusterResult;
  @Input() title = 'Segmented image';
  @Input() initialView: ClusterView = 'colors';
  @Input() downloadName = 'segmented.png';
  @ViewChild('picture', {static: true}) picture!: ElementRef<HTMLCanvasElement>;
  view: ClusterView = 'colors';
  selected: number | null = null;
  palette: RGB[] = [];
  page = 0;
  readonly pageSize = 24;
  private largest: ClusterInfo[] = [];
  private ready = false;

  ngOnChanges(): void {
    if (!this.result) return;
    this.palette = clusterPalette(this.result.cluster_count);
    this.largest = [...this.result.clusters].sort((a, b) => b.pixel_count - a.pixel_count).slice(0, 30);
    this.view = this.initialView; this.selected = null; this.page = 0;
    if (this.ready) this.draw();
  }
  ngAfterViewInit(): void { this.ready = true; this.draw(); }
  get totalPages(): number { return Math.ceil(this.result.cluster_count / this.pageSize); }
  get visibleClusters(): ClusterInfo[] { return this.result.clusters.slice(this.page * this.pageSize, (this.page + 1) * this.pageSize); }
  get selectedCluster(): ClusterInfo | null { return this.selected === null ? null : this.result.clusters[this.selected]; }
  get visibleLabels(): ClusterInfo[] {
    if (this.view !== 'labels') return [];
    if (this.selected !== null) return [this.result.clusters[this.selected]];
    return this.largest;
  }
  rgb(color: RGB): string { return `rgb(${color.join(',')})`; }
  percentage(cluster: ClusterInfo): string { return (100 * cluster.pixel_count / this.result.labels.length).toFixed(1); }
  setView(view: ClusterView): void { this.view = view; this.draw(); }
  select(id: number | null): void {
    this.selected = id === this.selected ? null : id;
    if (this.selected !== null) this.page = Math.floor(this.selected / this.pageSize);
    this.draw();
  }
  choosePixel(event: MouseEvent): void {
    const rect = this.picture.nativeElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const id = clusterAt(this.result, (event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height);
    if (id !== null) this.select(id);
  }
  private draw(): void {
    const canvas = this.picture.nativeElement;
    canvas.width = this.result.width;
    canvas.height = this.result.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const image = ctx.createImageData(canvas.width, canvas.height);
    image.data.set(renderClusterPixels(this.result, this.palette, this.view, this.selected));
    ctx.putImageData(image, 0, 0);
  }
  private save(canvas: HTMLCanvasElement, name: string): void {
    canvas.toBlob(blob => {
      if (!blob) return;
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url; link.download = name; link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }, 'image/png');
  }
  download(): void { this.save(this.picture.nativeElement, this.downloadName); }
  downloadMask(): void {
    if (this.selected === null) return;
    const canvas = document.createElement('canvas');
    canvas.width = this.result.width; canvas.height = this.result.height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const image = ctx.createImageData(canvas.width, canvas.height);
    image.data.set(renderClusterMask(this.result, this.selected));
    ctx.putImageData(image, 0, 0);
    this.save(canvas, `cluster-${this.selected}-mask.png`);
  }
}
