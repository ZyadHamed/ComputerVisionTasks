import { Injectable } from '@angular/core';
import { HttpClient, HttpErrorResponse, HttpParams } from '@angular/common/http';
import { firstValueFrom } from 'rxjs';
import { API_BASE_URL, ClusterResult, ImageResult, MergeHistory, Method, Params, RunAction, UploadResponse } from './segmentation.models';

@Injectable({ providedIn: 'root' })
export class SegmentationApiService {
  readonly baseUrl = API_BASE_URL.replace(/\/$/, '');
  constructor(private readonly http: HttpClient) {}

  health(): Promise<{message: string}> {
    return firstValueFrom(this.http.get<{message: string}>(`${this.baseUrl}/`));
  }
  upload(file: Blob, name: string): Promise<UploadResponse> {
    return firstValueFrom(this.http.post<UploadResponse>(`${this.baseUrl}/images/upload`, this.body(file, name)));
  }
  latest(): Promise<Blob> {
    return firstValueFrom(this.http.get(`${this.baseUrl}/images/latest`, {responseType: 'blob'}));
  }
  private body(file?: Blob, name = 'source.png'): FormData {
    const body = new FormData();
    if (file) body.append('file', file, name);
    return body;
  }
  private query(values: Params): HttpParams {
    let params = new HttpParams();
    for (const [key, value] of Object.entries(values)) {
      if (value !== null && value !== '') params = params.set(key, String(value));
    }
    return params;
  }
  // FastAPI scalar parameters are query parameters, NOT multipart form fields.
  request(method: Method, action: RunAction, values: Params): {path: string; params: HttpParams} {
    const options = {...values};
    let path = method.path;
    if (method.id === 'agglomerative') {
      if (action === 'dendrogram-png' || action === 'dendrogram-json') {
        path += '/dendrogram';
        delete options['num_clusters'];
        options['output'] = action === 'dendrogram-json' ? 'json' : 'png';
      } else delete options['max_leaves'];
    }
    if (method.id === 'spectral' && action === 'spectral-analysis') {
      path += '/analysis';
      delete options['output'];
    }
    return {path, params: this.query(options)};
  }
  async image(method: Method, action: RunAction, values: Params, file?: Blob, name?: string): Promise<ImageResult> {
    const {path, params} = this.request(method, action, values);
    const response = await firstValueFrom(this.http.post(`${this.baseUrl}${path}`, this.body(file, name), {params, observe: 'response', responseType: 'blob'}));
    if (!response.body) throw new Error('The server returned an empty image.');
    const headers: Record<string, string> = {};
    for (const key of ['X-Threshold', 'X-Thresholds', 'X-Class-Count', 'X-Uniformity', 'X-Cluster-Count']) {
      const value = response.headers.get(key);
      if (value !== null) headers[key] = value;
    }
    return {blob: response.body, headers};
  }
  async clusterResult(method: Method, values: Params, file?: Blob, name?: string): Promise<{result: ClusterResult; headers: Record<string, string>}> {
    // Older clustering endpoints already use output=json. The other four
    // use response_format=json, preserving spectral output=labels/means.
    const options = {...values};
    if (method.id === 'agglomerative' || method.id === 'mean-shift') {
      options['output'] = 'json';
    } else {
      options['response_format'] = 'json';
    }
    const {path, params} = this.request(method, 'segment', options);
    const response = await firstValueFrom(this.http.post<ClusterResult>(`${this.baseUrl}${path}`, this.body(file, name), {params, observe: 'response'}));
    if (!response.body) throw new Error('The server returned an empty cluster result.');
    const headers: Record<string, string> = {};
    for (const key of ['X-Threshold', 'X-Thresholds', 'X-Class-Count', 'X-Uniformity', 'X-Cluster-Count']) {
      const value = response.headers.get(key);
      if (value !== null) headers[key] = value;
    }
    return {result: response.body, headers};
  }
  json(method: Method, action: 'spectral-analysis' | 'dendrogram-json', values: Params, file?: Blob, name?: string): Promise<Record<string, unknown> | MergeHistory> {
    const {path, params} = this.request(method, action, values);
    return firstValueFrom(this.http.post<Record<string, unknown> | MergeHistory>(`${this.baseUrl}${path}`, this.body(file, name), {params}));
  }
}
export async function describeError(error: unknown): Promise<string> {
  if (error instanceof HttpErrorResponse) {
    if (error.status === 0) return 'Cannot reach FastAPI. Check the backend URL, server and CORS configuration.';
    let body: unknown = error.error;
    if (body instanceof Blob) {
      const text = await body.text();
      try { body = JSON.parse(text); } catch { body = text; }
    }
    if (body && typeof body === 'object' && 'detail' in body) {
      const detail = (body as {detail: unknown}).detail;
      if (typeof detail === 'string') return detail;
      if (Array.isArray(detail)) return detail.map(d => `${Array.isArray(d.loc) ? d.loc.join('.') + ': ' : ''}${d.msg ?? JSON.stringify(d)}`).join('; ');
      return JSON.stringify(detail);
    }
    return typeof body === 'string' && body.trim() ? body.slice(0, 500) : `API request failed (HTTP ${error.status}).`;
  }
  return error instanceof Error ? error.message : String(error);
}
