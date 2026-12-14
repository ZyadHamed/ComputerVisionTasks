# Vision Lab — Face workspace

A standalone Angular 19 frontend for the provided FastAPI face detection, PCA recognition and performance-report API. Its light blue-and-white workspace, sidebar controls, image viewports, tables and statistic cards follow the supplied Vision Lab reference. It does not contain the reference's keypoint, SIFT, MOPS or feature-matching functionality.

## Run

Use Node.js 20.11.1+ (20.x) or Node.js 22.x and npm. From this directory:

```bash
npm install
npm start
```

Open **http://localhost:4200**. Start the existing FastAPI backend separately, normally at **http://localhost:8000**. For another host or port, update `apiUrl` in `src/app/face-lab.service.ts`.

Production build: `npm run build`. Angular writes the browser files to `dist/vision-lab/browser/`. Serve that directory with a static web server. The included backend must allow requests from the frontend origin. If the frontend is served over HTTPS, use an HTTPS backend or reverse proxy as well.

No Angular Material, chart library, external font CDN or icon library is required.

## Workspaces

### Face detection

- Custom Viola–Jones: `min_neighbors`, `min_face`, `step`, `scale`.
- OpenCV Haar: `scale_factor`, `min_neighbors`, `min_face`.
- YuNet: `score_threshold`, `nms_threshold`, `top_k`.
- Compare all three using their backend defaults. The JSON view shows individual images, counts and timings; PNG mode displays the backend's combined comparison image.
- JSON output renders bounding boxes (and optionally YuNet landmarks) on a local canvas and lists per-face fields. The local preview is limited to a 2048px maximum image dimension; coordinates and inference remain at the original resolution. PNG output uses the actual server-generated image and exposed response headers.

### Face recognition

- Dataset mode: upload an already cropped Olivetti image. Uses the dataset PCA model without detection.
- Group mode: upload a photograph containing faces. Uses YuNet and the group PCA model.
- Optional similarity threshold; leave blank to use the saved model's threshold. Group mode additionally exposes the detector settings.
- JSON result shows predicted identities, cosine similarity scores, accepted/unknown decisions, bounding boxes, and alignment skips when provided. PNG mode uses server annotations. Scores are not identity probabilities.

### Model performance

- Select the dataset or group report. Cards and details are populated from the actual `metrics.json` response; no invented performance numbers are included.
- The previous notebook export stores rate metrics (e.g. accuracy) in the 0–1 range. Known rate fields are displayed as percentages. AUC and thresholds are displayed as decimal scores. Additional scalar keys are displayed automatically, and the original JSON can be inspected or downloaded.
- ROC is an image from the current backend, not recomputed on the frontend. The uploaded API has **one** ROC endpoint at `/face-recognition/performance/roc`, with no `mode` parameter. The frontend explicitly labels it as a shared figure. Switching report mode changes the metrics, not which ROC the server returns.
- Expected backend files:

```text
Backend/Reports/
├── Dataset/metrics.json
├── Group/metrics.json
└── roc.png
```

## API contract

| Method | Path | Notes |
|---|---|---|
| GET | `/` | Backend availability |
| POST | `/images/upload` | Multipart `file` |
| GET | `/images/latest` | Original saved image PNG |
| POST | `/face-detection/custom` | Query parameters; JSON or PNG |
| POST | `/face-detection/haar` | Query parameters; JSON or PNG |
| POST | `/face-detection/yunet` | Query parameters; JSON or PNG |
| POST | `/face-detection/compare` | Defaults; JSON or PNG |
| POST | `/face-recognition/pca` | `mode=dataset` or `mode=group`; JSON or PNG |
| GET | `/face-recognition/performance?mode=dataset` | Selected metrics JSON |
| GET | `/face-recognition/performance/roc` | Shared ROC PNG |

The app uploads an image through `/images/upload` and reloads the saved PNG for the input viewport. Processing endpoints are called without another file. Only query parameters are sent for settings; the default frontend output is JSON. The latest source is refreshed before processing. This preserves your backend's single shared latest-image behavior, which is intended for a single-user lab. Independent users or concurrent clients would require per-user image storage or an explicit image upload per processing request.

The original image is never replaced by a local annotation. Preview object URLs are released when replaced. Downloads are available for original images, annotations, ROC and metrics.

## Source files

- `src/app/face-lab.service.ts` — typed HTTP client and FastAPI error handling.
- `src/app/face-overlay.ts` — canvas drawing for JSON results, including scaled bounding boxes and optional landmarks.
- `src/app/face-workspace.component.ts` — view state, validation, latest-image workflow, inference calls, report loading.
- `src/app/face-workspace.component.html` / `.css` — responsive workspace layout and visual theme.
- `src/app/app.component.*` — top navigation and branding.
- `src/styles.css` — shared theme tokens.

## Verification checklist

After installing dependencies and running your API:

1. Upload a photo. Confirm the original viewport displays the server's saved PNG. Reload the page and restore the same latest image.
2. Run each detector with JSON output. Verify face counts and original-coordinate boxes. Run YuNet with and without landmark rendering.
3. Compare all detectors. Verify the three images, counts, timings and detail tables. Switch to PNG and rerun to view the backend comparison.
4. Upload a cropped dataset face and run dataset recognition. Upload a group photograph and run group recognition. Try the default threshold and a custom threshold.
5. Open performance, switch modes, confirm the reported values match the JSON files, and download the shared ROC figure.
6. Test a missing model, a missing report, invalid parameters and a stopped backend; the app should display the corresponding error.

The supplied frontend was statically checked against the uploaded API contract. The dependency registry was unreachable in the generation environment, so a real Angular compiler build and browser-to-FastAPI integration test could not be run here. Install the declared dependencies and run the checklist in your environment.
