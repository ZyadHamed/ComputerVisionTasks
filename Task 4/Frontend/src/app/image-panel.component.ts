import { Component, EventEmitter, Input, Output } from '@angular/core';

@Component({
  selector: 'app-image-panel',
  standalone: true,
  templateUrl: './image-panel.component.html',
  styleUrl: './image-panel.component.css',
})
export class ImagePanelComponent {
  @Input() title = '';
  @Input() subtitle = '';
  @Input() url = '';
  @Input() emptyMessage = 'No image yet.';
  @Input() pickSeed = false;
  @Input() seedX = 0;
  @Input() seedY = 0;
  @Input() busy = false;
  @Input() downloadName = '';
  @Output() seed = new EventEmitter<{x: number; y: number}>();
  width = 0;
  height = 0;
  get markerVisible(): boolean { return this.pickSeed && this.width > 0 && this.height > 0 && this.seedX >= 0 && this.seedY >= 0 && this.seedX < this.width && this.seedY < this.height; }
  loaded(event: Event): void {
    const img = event.target as HTMLImageElement;
    this.width = img.naturalWidth;
    this.height = img.naturalHeight;
  }
  choose(event: MouseEvent, img: HTMLImageElement): void {
    if (!this.pickSeed || this.busy || !img.naturalWidth || !img.naturalHeight) return;
    const rect = img.getBoundingClientRect();
    const x = Math.min(img.naturalWidth - 1, Math.max(0, Math.floor((event.clientX - rect.left) * img.naturalWidth / rect.width)));
    const y = Math.min(img.naturalHeight - 1, Math.max(0, Math.floor((event.clientY - rect.top) * img.naturalHeight / rect.height)));
    this.seed.emit({x, y});
  }
}
