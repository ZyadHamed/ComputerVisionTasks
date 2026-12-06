import { Component } from '@angular/core';
import { SegmentationWorkspaceComponent } from './segmentation-workspace.component';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [SegmentationWorkspaceComponent],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
})
export class AppComponent {}
