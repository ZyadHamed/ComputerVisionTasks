# Vision Lab — Segmentation Workspace

A standalone Angular 20 / TypeScript frontend for the FastAPI image-processing backend from the supplied `main.py` and the AgglomerativeAndMeanShiftService additions. The interface takes its light blue, white, navy and muted gray visual palette and sidebar layout from the reference frontend. No keypoint detection, SIFT, MOPS, feature matching or other old feature endpoints are included.

## Run locally

Use Node.js 22.12+ (or another Node version supported by Angular 20).

```bash
npm install
npm start
```

Open `http://localhost:4200`. Start the existing FastAPI server separately, for example from the backend project root (adjust the module path to your actual main.py location):

```bash
uvicorn main:app --reload --port 8000
```

The default API URL is `http://localhost:8000` in `src/app/segmentation.models.ts` (`API_BASE_URL`). Change it if needed. For deployment, configure the URL for your deployed API and build with `npm run build`.

To integrate into an existing modern standalone Angular project instead, copy the contents of `src/` into the existing project's `src/` after backing up the old files. The frontend uses Angular Forms, HttpClient and standalone components; it requires no chart/UI dependencies. Angular 17+ supports the template control-flow syntax, but the standalone project is configured for Angular 20.

## Backend routes

| UI | HTTP method and endpoint | Response |
|---|---|---|
| API connection status | GET `/` | JSON |
| Choose/replace source | POST `/images/upload` | JSON metadata |
| Load latest / retrieve saved PNG | GET `/images/latest` | PNG |
| Binary thresholding | POST `/thresholding` | PNG |
| Spectral segmentation | POST `/thresholding/spectral` | PNG |
| Spectral analysis | POST `/thresholding/spectral/analysis` | JSON |
| K-Means | POST `/segmentation/kmeans` | PNG |
| Region growing | POST `/segmentation/region-growing` | PNG |
| Agglomerative | POST `/segmentation/agglomerative` | PNG |
| Dendrogram | POST `/segmentation/agglomerative/dendrogram?output=png` | PNG |
| Merge history | POST `/segmentation/agglomerative/dendrogram?output=json` | JSON |
| Mean Shift | POST `/segmentation/mean-shift` | PNG |

The original main.py defines the K-Means and region-growing routes twice. The frontend implements each once because each pair has the same path and signature. It assumes the three clustering routes from the preceding main.py update have been appended. No backend changes or new endpoints are required for core operation.

All algorithm parameters go in URL query parameters, matching the scalar defaults in FastAPI. The `file` field alone is a multipart upload. Blank spectral `n_classes` is omitted (automatic class count). Every run sends the locally held source PNG rather than relying on global latest-image state. The frontend uploads once to `/images/upload` then retrieves the saved PNG from `/images/latest`; the backend latest-image store is global, so simultaneous uploads by different clients can race during that initial round trip.

## CORS headers

The supplied middleware permits cross-origin requests. To display every available server metadata header in the browser, add these to the existing `expose_headers` list if absent (retain existing entries):

```python
"X-Threshold",
"X-Thresholds",
"X-Class-Count",
"X-Uniformity",
"X-Cluster-Count",
```

Without those entries, segmentation images still display but the browser may not expose all statistics. Spectral analysis and merge-history JSON do not depend on exposed response headers.

## Image options and safeguards

- Agglomerative and its dendrogram support grayscale/RGB and optional resize, default 32 × 32; maximum 4,096 processing pixels.
- Mean Shift supports grayscale/RGB and optional resize, default 64 × 64; maximum 65,536 processing pixels.
- Those limits match the supplied clustering service. They are not performance guarantees, particularly for full dendrograms and large Mean Shift neighborhoods.
- Resize and color conversion are backend processing options, not modifications to the source upload. The other endpoints do not expose resize/grayscale parameters, so the corresponding UI does not invent them.
- Ward automatically selects Euclidean distance. The region-growing seed is selectable via coordinates or by clicking the source image.
- PNG results and JSON analysis can be downloaded. Dendrogram history displays the first 100 and last five merges, while the JSON download contains every merge.
- Spectral analysis plots numeric histogram arrays when recognized (histogram/hist, smoothed_histogram/smoothed_hist/hist_smoothed) and preserves the complete original response in a JSON view. The exact spectral service implementation was not supplied.

## Source organization

- `app.component.*`: application header and shell
- `segmentation-workspace.component.*`: source loading, processing, state, result preview
- `method-controls.component.*`: method-specific parameter controls and action buttons
- `image-panel.component.*`: image previews, downloads and seed picking
- `analysis-panel.component.*`: spectral histogram, merge table, raw JSON and export
- `segmentation-api.service.ts`: typed FastAPI client and HTTP error handling
- `segmentation.models.ts`: endpoint paths, controls, defaults and API types
- `styles.css`: shared reference-inspired theme

## Verification

The code was checked with TypeScript syntax diagnostics and a mock HTTP request-contract test. npm registry DNS was unavailable in the generation environment, so dependencies could not be installed and Angular's template compiler / browser runtime and live backend integration have not been tested. Run `npm install` and `npm run build` in your environment to verify the full project.
