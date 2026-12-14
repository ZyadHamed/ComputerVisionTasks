import json
from io import BytesIO
from typing import Optional

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse, JSONResponse
from Backend.Services import FaceDetectionService as face_detection
from Backend.Services import FaceRecognitionService as face_recognition

from pathlib import Path
from fastapi.responses import FileResponse

REPORTS_DIR = Path(__file__).resolve().parent / "Reports"

from typing import Literal
from Backend.Services.UtilitiesService import (
    TransformIntoGrayScale,
    NormalizeImage
)
from Backend.Services.LatestImageService import (
    save_latest_image,
    load_latest_image,
    load_latest_image_bytes,
)

app = FastAPI()

# Allow the frontend (opened from a file or another port) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    # Let the browser read segmentation statistics from response headers.
    expose_headers=[
        "X-Match-Count",
        "X-Matching-Time-Ms",
        "X-Descriptor-Time-Ms",
        "X-Keypoint-Count",
        "X-Execution-Time-Ms",
        "X-Threshold",
        "X-Thresholds",
        "X-Class-Count",
        "X-Uniformity",
        "X-Cluster-Count",
        "X-Face-Count",
        "X-Recognized-Face-Count",
        "X-Recognition-Mode",
    ],
)


@app.get("/")
def read_root():
    return {"message": "Edge Detection API is running"}

def process_image(image: np.ndarray) -> StreamingResponse:
    """Encode the processed image as PNG and return it."""

    if image.ndim == 3:
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)

    # Ensure valid PNG pixel values and data type if normalized.
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    success, encoded_image = cv2.imencode(".png", image)

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Failed to encode the processed image."
        )

    return StreamingResponse(
        BytesIO(encoded_image.tobytes()),
        media_type="image/png"
    )


async def read_uploaded_image(
    file: Optional[UploadFile] = None,
    convert_to_grayscale: bool = True,
    save_as_latest: bool = True,
) -> np.ndarray:
    """Read an uploaded image, or reuse the most recently saved image.

    A new upload is validated and saved as a lossless PNG before processing.
    Requests without a file load the saved PNG (which survives API restarts).
    """
    if file is None:
        try:
            image = await run_in_threadpool(load_latest_image)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No image has been uploaded yet. Upload one using "
                    "POST /images/upload or include 'file' in an image request."
                ),
            ) from exc
        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Could not load the stored image: {exc}",
            ) from exc
    else:
        # Read the complete upload; the application imposes no byte-size cap.
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded image is empty.")

        try:
            image = cv2.imdecode(
                np.frombuffer(contents, dtype=np.uint8),
                cv2.IMREAD_UNCHANGED,
            )
        except cv2.error:
            image = None

        if image is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid or unsupported image file.",
            )

    if image.ndim not in (2, 3) or (
        image.ndim == 3 and image.shape[2] not in (3, 4)
    ):
        raise HTTPException(
            status_code=400,
            detail="Unsupported image channel count.",
        )

    # Only a newly supplied image changes the saved file. The original
    # OpenCV BGR/BGRA pixel data is stored before any color conversion.
    if file is not None and save_as_latest:
        try:
            await run_in_threadpool(save_latest_image, image)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (OSError, cv2.error) as exc:
            raise HTTPException(
                status_code=500,
                detail=f"Could not save the uploaded image: {exc}",
            ) from exc

    # Keep the previous API's RGB convention for downstream services.
    if image.ndim == 3:
        if image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)

    if convert_to_grayscale and image.ndim == 3:
        image = TransformIntoGrayScale(image, mode="weighted")

    return image


# ----------------------------------------------------------------------------
# Latest uploaded image
# ----------------------------------------------------------------------------

@app.post("/images/upload")
async def upload_image(file: UploadFile = File(...)):
    """Replace the single saved image; return its dimensions."""
    image = await read_uploaded_image(file, convert_to_grayscale=False)
    return {
        "message": "Latest image saved successfully.",
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "channels": int(image.shape[2]) if image.ndim == 3 else 1,
    }


@app.get("/images/latest")
def get_latest_image():
    """Return the saved image as PNG (no browser cache)."""
    try:
        image_data = load_latest_image_bytes()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=400,
            detail="No image has been uploaded yet.",
        ) from exc
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load the stored image: {exc}",
        ) from exc
    return Response(
        content=image_data,
        media_type="image/png",
        headers={"Cache-Control": "no-store"},
    )

# ----------------------------------------------------------------------------
# Face detection and recognition
# ----------------------------------------------------------------------------

async def prepare_face_image(file: Optional[UploadFile]) -> np.ndarray:
    """Reuse the latest-image workflow; convert its RGB output to OpenCV BGR."""
    image = await read_uploaded_image(file, convert_to_grayscale=False)

    if image.dtype == np.uint16:
        image = np.rint(image.astype(np.float32) / 257).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def _face_headers(result):
    headers = {
        "X-Face-Count": str(result["face_count"]),
        "X-Execution-Time-Ms": f"{result['elapsed_ms']:.2f}",
    }
    if "mode" in result:
        headers["X-Recognition-Mode"] = result["mode"]
        headers["X-Recognized-Face-Count"] = str(result["recognized_face_count"])
    return headers


async def _run_face_operation(function, *args, **kwargs):
    try:
        return await run_in_threadpool(function, *args, **kwargs)
    except face_detection.ModelLoadError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (ValueError, cv2.error) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _face_png(image, headers):
    # process_image expects RGB; the face services return BGR.
    response = process_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    response.headers.update(headers)
    return response


async def _detection_response(image, method, response_format, **kwargs):
    result = await _run_face_operation(
        face_detection.detect_faces, image, method, **kwargs
    )
    headers = _face_headers(result)
    if response_format == "json":
        return JSONResponse(content=result, headers=headers)

    annotated = await _run_face_operation(
        face_detection.draw_detections, image, result["faces"]
    )
    return _face_png(annotated, headers)


@app.post("/face-detection/custom")
async def custom_face_detection(
    file: Optional[UploadFile] = File(None),
    min_neighbors: int = Query(3, ge=1),
    min_face: int = Query(60, ge=1),
    step: int = Query(1, ge=1),
    scale: float = Query(1.25, ge=1.01),
    response_format: Literal["png", "json"] = "png",
):
    """Run the custom Viola-Jones cascade on an upload or the saved image."""
    image = await prepare_face_image(file)
    return await _detection_response(
        image, "custom", response_format,
        min_neighbors=min_neighbors, min_face=min_face, step=step, scale=scale,
    )


@app.post("/face-detection/haar")
async def haar_face_detection(
    file: Optional[UploadFile] = File(None),
    scale_factor: float = Query(1.05, gt=1),
    min_neighbors: int = Query(5, ge=0),
    min_face: int = Query(20, ge=1),
    response_format: Literal["png", "json"] = "png",
):
    """Run OpenCV's pretrained Haar cascade."""
    image = await prepare_face_image(file)
    return await _detection_response(
        image, "haar", response_format,
        scale_factor=scale_factor, min_neighbors=min_neighbors, min_face=min_face,
    )


@app.post("/face-detection/yunet")
async def yunet_face_detection(
    file: Optional[UploadFile] = File(None),
    score_threshold: float = Query(0.60, ge=0, le=1),
    nms_threshold: float = Query(0.30, ge=0, le=1),
    top_k: int = Query(5000, ge=1, le=10000),
    response_format: Literal["png", "json"] = "png",
):
    """Run YuNet, returning boxes, confidence and landmarks in JSON mode."""
    image = await prepare_face_image(file)
    return await _detection_response(
        image, "yunet", response_format,
        score_threshold=score_threshold, nms_threshold=nms_threshold, top_k=top_k,
    )


def _draw_detector_comparison(image, results):
    """Render side-by-side previews. Detection still uses the original image."""
    panels = []
    height, width = image.shape[:2]
    scale = min(1.0, 640 / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    for method, result in results.items():
        panel = face_detection.draw_detections(image, result["faces"])
        if scale < 1:
            panel = cv2.resize(panel, size, interpolation=cv2.INTER_AREA)
        title = method.upper()
        subtitle = f"{result['face_count']} faces | {result['elapsed_ms']:.2f} ms"
        (text_width, _), _ = cv2.getTextSize(subtitle, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        panel_width = max(panel.shape[1], text_width + 20)
        panel = cv2.copyMakeBorder(
            panel, 54, 0, 0, panel_width - panel.shape[1],
            cv2.BORDER_CONSTANT, value=(25, 25, 25),
        )
        cv2.putText(panel, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(panel, subtitle, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        panels.append(panel)
    return np.concatenate(panels, axis=1)


@app.post("/face-detection/compare")
async def compare_face_detection(
    file: Optional[UploadFile] = File(None),
    response_format: Literal["png", "json"] = "json",
):
    """Compare all three detectors using their original default settings."""
    image = await prepare_face_image(file)
    result = await _run_face_operation(face_detection.compare_detectors, image)
    total_time = sum(item["elapsed_ms"] for item in result["results"].values())
    headers = {"X-Execution-Time-Ms": f"{total_time:.2f}"}
    if response_format == "json":
        return JSONResponse(content=result, headers=headers)
    annotated = await _run_face_operation(_draw_detector_comparison, image, result["results"])
    return _face_png(annotated, headers)


@app.post("/face-recognition/pca")
async def pca_face_recognition(
    file: Optional[UploadFile] = File(None),
    mode: Literal["dataset", "group"] = "group",
    similarity_threshold: Optional[float] = Query(None, ge=-1, le=1),
    score_threshold: float = Query(0.60, ge=0, le=1),
    nms_threshold: float = Query(0.30, ge=0, le=1),
    top_k: int = Query(5000, ge=1, le=10000),
    response_format: Literal["png", "json"] = "png",
):
    """Dataset: cropped Olivetti face. Group: YuNet + aligned LFW PCA."""
    image = await prepare_face_image(file)
    result = await _run_face_operation(
        face_recognition.recognize_faces,
        image, mode, similarity_threshold, score_threshold, nms_threshold, top_k,
    )
    headers = _face_headers(result)
    if response_format == "json":
        return JSONResponse(content=result, headers=headers)

    annotated = await _run_face_operation(
        face_recognition.draw_recognitions, image, result["faces"]
    )
    return _face_png(annotated, headers)


@app.get("/face-recognition/performance")
def get_face_recognition_performance():
    path = REPORTS_DIR / "metrics.json"

    with open(path, "r", encoding="utf-8") as file:
        metrics = json.load(file)

    return metrics

@app.get("/face-recognition/performance/roc")
def get_face_recognition_roc():
    path = REPORTS_DIR / "roc.png"
    return FileResponse(
        path,
        media_type="image/png",
        headers={"Cache-Control": "no-cache"}
    )