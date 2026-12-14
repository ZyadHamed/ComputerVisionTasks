import { Injectable } from '@angular/core';
import { HttpClient, HttpErrorResponse, HttpParams, HttpResponse } from '@angular/common/http';
import { firstValueFrom } from 'rxjs';

export type Detector = 'custom' | 'haar' | 'yunet';
export type DetectionMethod = Detector | 'compare';
export type RecognitionMode = 'dataset' | 'group';
export type OutputFormat = 'json' | 'png';
export type Box = [number, number, number, number];
export type Point = [number, number];
export type Parameters = Record<string, string | number | boolean | null | undefined>;

export interface DetectedFace {
  bbox: Box;
  confidence: number | null;
  neighbors: number | null;
  landmarks: Point[] | null;
}

export interface ClosestMatch {
  index: number;
  name: string;
  image: string | null;
}

export interface RecognizedFace {
  bbox: Box | null;
  name: string;
  similarity: number;
  recognized: boolean;
  closest_match?: ClosestMatch;
}

export interface DetectionResult {
  method: Detector;
  face_count: number;
  faces: DetectedFace[];
  elapsed_ms: number;
}
export interface ComparisonResult { results: Record<Detector, DetectionResult>; }
export interface RecognitionResult {
  method: 'pca';
  mode: RecognitionMode;
  face_count: number;
  recognized_face_count: number;
  detected_face_count: number | null;
  skipped_face_count: number;
  faces: RecognizedFace[];
  elapsed_ms: number;
}
export interface ImageInfo { message: string; width: number; height: number; channels: number; }
export type Metrics = Record<string, unknown>;
export type JsonResult = DetectionResult | ComparisonResult | RecognitionResult;

@Injectable({ providedIn: 'root' })
export class FaceLabService {
  // Update this one value for a different FastAPI host or port.
  readonly apiUrl = 'http://localhost:8000';
  constructor(private readonly http: HttpClient) {}

  getStatus(): Promise<{message: string}> {
    return firstValueFrom(this.http.get<{message: string}>(`${this.apiUrl}/`));
  }
  uploadImage(file: File): Promise<ImageInfo> {
    const body = new FormData();
    body.append('file', file, file.name);
    return firstValueFrom(this.http.post<ImageInfo>(`${this.apiUrl}/images/upload`, body));
  }
  getLatestImage(): Promise<Blob> {
    return firstValueFrom(this.http.get(`${this.apiUrl}/images/latest`, { responseType: 'blob' }));
  }
  // FastAPI declares algorithm parameters as QUERY parameters, not form fields.
  private params(values: Parameters): HttpParams {
    let params = new HttpParams();
    for (const [key, value] of Object.entries(values)) {
      if (value !== null && value !== undefined && value !== '') params = params.set(key, String(value));
    }
    return params;
  }
  runJson(path: string, parameters: Parameters): Promise<JsonResult> {
    return firstValueFrom(this.http.post<JsonResult>(`${this.apiUrl}${path}`, null, {
      params: this.params({ ...parameters, response_format: 'json' })
    }));
  }
  runPng(path: string, parameters: Parameters): Promise<HttpResponse<Blob>> {
    return firstValueFrom(this.http.post(`${this.apiUrl}${path}`, null, {
      params: this.params({ ...parameters, response_format: 'png' }), observe: 'response', responseType: 'blob'
    }));
  }
  getMetrics(mode: RecognitionMode): Promise<Metrics> {
    return firstValueFrom(this.http.get<Metrics>(`${this.apiUrl}/face-recognition/performance`));
  }
  getRoc(): Promise<Blob> {
    // The supplied API has ONE shared roc.png, with no mode argument.
    return firstValueFrom(this.http.get(`${this.apiUrl}/face-recognition/performance/roc`, { responseType: 'blob' }));
  }
}

export async function errorMessage(error: unknown): Promise<string> {
  if (error instanceof HttpErrorResponse) {
    if (error.status === 0) return 'Cannot reach FastAPI. Check the backend URL, server and CORS settings.';
    let body: unknown = error.error;
    if (body instanceof Blob) {
      try { body = JSON.parse(await body.text()); } catch { body = undefined; }
    }
    if (typeof body === 'object' && body !== null && 'detail' in body) {
      const detail = (body as {detail: unknown}).detail;
      if (typeof detail === 'string') return detail;
      if (Array.isArray(detail)) return detail.map(item => `${(item.loc || []).join('.')}: ${item.msg || 'Invalid value'}`).join('; ');
    }
    return `API request failed (HTTP ${error.status}).`;
  }
  return error instanceof Error ? error.message : 'An unexpected error occurred.';
}
