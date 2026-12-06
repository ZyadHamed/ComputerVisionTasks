import { Component, EventEmitter, Input, Output } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { Field, Method, MethodId, METHODS, Params, ParamValue, RunAction } from './segmentation.models';

@Component({
  selector: 'app-method-controls',
  standalone: true,
  imports: [FormsModule],
  templateUrl: './method-controls.component.html',
  styleUrl: './method-controls.component.css',
})
export class MethodControlsComponent {
  @Input({required: true}) method!: Method;
  @Input({required: true}) values!: Params;
  @Input() busy = false;
  @Input() busyLabel = '';
  @Input() hasImage = false;
  @Input() sourcePixels: number | null = null;
  @Output() selectMethod = new EventEmitter<MethodId>();
  @Output() changeValue = new EventEmitter<{key: string; value: ParamValue}>();
  @Output() run = new EventEmitter<RunAction>();
  @Output() reset = new EventEmitter<void>();
  readonly methods = METHODS;
  readonly categories = ['Thresholding', 'Segmentation'];
  get pixelCount(): number | null {
    if (!this.method.maxPixels) return null;
    if (this.values['resize'] === true) {
      const width = this.values['resize_width'], height = this.values['resize_height'];
      return typeof width === 'number' && typeof height === 'number' && width > 0 && height > 0 ? width * height : null;
    }
    return this.sourcePixels;
  }
  get tooLarge(): boolean {
    return this.pixelCount !== null && !!this.method.maxPixels && this.pixelCount > this.method.maxPixels;
  }
  isVisible(field: Field): boolean { return !field.visible || field.visible(this.values); }
  isDisabled(field: Field): boolean { return this.busy || (field.key === 'metric' && this.values['linkage'] === 'ward'); }
  update(key: string, value: ParamValue): void { this.changeValue.emit({key, value}); }
}
