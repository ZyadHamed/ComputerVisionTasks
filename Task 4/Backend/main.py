import json
from io import BytesIO
from typing import Optional

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from typing import Literal
from Backend.Services.ThresholdingService import threshold_image
from Backend.Services.SpectralThresholdingService import segment_spectral, analyze_spectral

from Backend.Services.UtilitiesService import (
    TransformIntoGrayScale,
    NormalizeImage
)
from Backend.Services.KMeansService import segment_kmeans
from Backend.Services.LatestImageService import (
    save_latest_image,
    load_latest_image,
    load_latest_image_bytes,
)
from Backend.Services.RegionGrowingService import segment_region_growing

from Backend.Services.AgglomerativeAndMeanShiftService import (
    segment_agglomerative,
    segment_mean_shift,
    GenerateDendrogram,
    render_dendrogram,
    MAX_AGGLOMERATIVE_PIXELS,
    MAX_MEAN_SHIFT_PIXELS
)

app = FastAPI()

# Allow the frontend (opened from a file or another port) to call the API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    # Lets the browser read match stats and SIFT stats sent with visualization PNGs.
    expose_headers=[
        "X-Match-Count",
        "X-Matching-Time-Ms",
        "X-Descriptor-Time-Ms",
        "X-Keypoint-Count",
        "X-Execution-Time-Ms",
        "X-Threshold",
        "X-Cluster-Count",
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

@app.post("/thresholding")
async def thresholding(
    file: Optional[UploadFile] = File(None),
    method: Literal["otsu", "iterative"] = "otsu",
    mode: Literal["global", "local"] = "global",
    ignore_black: bool = False,
    invert: bool = False,
    window_size: int = 31,
    step: int = 8,
    smooth: bool = False,
    std_min: float = 5,
):
    """Return a binary PNG from global/local Otsu or iterative thresholding."""
    gray = await read_uploaded_image(file, convert_to_grayscale=True)
    if gray.dtype != np.uint8:
        gray = NormalizeImage(gray)

    try:
        binary, T = await run_in_threadpool(
            threshold_image, gray, method, mode,
            ignore_black, invert, window_size, step, smooth, std_min
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cv2.error as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not process the image: {exc}"
        ) from exc

    response = process_image(binary)
    if T is not None:
        response.headers["X-Threshold"] = f"{T:.2f}"
    return response

@app.post("/segmentation/kmeans")
async def kmeans_segmentation(
    file: Optional[UploadFile] = File(None),
    k: int = 3,
    color_space: Literal["rgb", "hsv"] = "rgb",
):
    """Return a K-Means segmented PNG using the uploaded or latest image."""
    image = await read_uploaded_image(file, convert_to_grayscale=False)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    try:
        _, _, segmented = await run_in_threadpool(
            segment_kmeans,
            image,
            k,
            color_space,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cv2.error as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process the image: {exc}",
        ) from exc
    return process_image(segmented)


@app.post("/segmentation/region-growing")
async def region_growing_segmentation(
    file: Optional[UploadFile] = File(None),
    seed_x: int = 150,
    seed_y: int = 150,
    threshold: float = 0.10,
    connectivity: int = 4,
    gaussian: bool = True,
    gaussian_kernel_size: int = 5,
):
    """Return a binary region-growing mask PNG for the uploaded or latest image."""
    image = await read_uploaded_image(file, convert_to_grayscale=False)
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    try:
        mask = await run_in_threadpool(
            segment_region_growing,
            image,
            (seed_y, seed_x),
            threshold,
            connectivity,
            (gaussian_kernel_size, gaussian_kernel_size),
            gaussian,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cv2.error as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process the image: {exc}",
        ) from exc
    return process_image(mask * 255)

@app.post("/segmentation/kmeans")
async def kmeans_segmentation(
    file: Optional[UploadFile] = File(None),
    k: int = 3,
    color_space: Literal["rgb", "hsv"] = "rgb",
):
    """Return a K-Means segmented PNG using the uploaded or latest image."""
    image = await read_uploaded_image(file, convert_to_grayscale=False)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    try:
        _, _, segmented = await run_in_threadpool(
            segment_kmeans,
            image,
            k,
            color_space,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cv2.error as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process the image: {exc}",
        ) from exc
    return process_image(segmented)


@app.post("/segmentation/region-growing")
async def region_growing_segmentation(
    file: Optional[UploadFile] = File(None),
    seed_x: int = 150,
    seed_y: int = 150,
    threshold: float = 0.10,
    connectivity: int = 4,
    gaussian: bool = True,
    gaussian_kernel_size: int = 5,
):
    """Return a binary region-growing mask PNG for the uploaded or latest image."""
    image = await read_uploaded_image(file, convert_to_grayscale=False)
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    try:
        mask = await run_in_threadpool(
            segment_region_growing,
            image,
            (seed_y, seed_x),
            threshold,
            connectivity,
            (gaussian_kernel_size, gaussian_kernel_size),
            gaussian,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except cv2.error as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not process the image: {exc}",
        ) from exc
    return process_image(mask * 255)


def _threshold_headers(info: dict) -> dict:
    """Summary of a thresholding run, readable by the browser."""
    return {
        "X-Thresholds": ",".join(str(t) for t in info["thresholds"]),
        "X-Class-Count": str(info["n_classes"]),
        "X-Uniformity": f"{info['uniformity']:.4f}",
    }


@app.post("/thresholding/spectral")
async def spectral_thresholding(
    file: Optional[UploadFile] = File(None),
    n_classes: Optional[int] = None,
    max_keep: int = 40,
    min_height_frac: float = 0.005,
    drop_spikes: bool = True,
    output: Literal["labels", "means"] = "labels",
):
    """Return a spectral (multi-modal) thresholded PNG for the uploaded or latest image.
 
    n_classes omitted -> number of classes is detected automatically.
    Thresholds, class count and uniformity are returned in response headers.
    """
    image = await read_uploaded_image(file, convert_to_grayscale=True)

    try:
        segmented, info = await run_in_threadpool(
            segment_spectral,
            image,
            n_classes,
            max_keep,
            min_height_frac,
            drop_spikes,
            output,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    response = process_image(segmented)
    response.headers.update(_threshold_headers(info))
    return response


@app.post("/thresholding/spectral/analysis")
async def spectral_thresholding_analysis(
    file: Optional[UploadFile] = File(None),
    n_classes: Optional[int] = None,
    max_keep: int = 40,
    min_height_frac: float = 0.005,
    drop_spikes: bool = True,
):
    """Return the histogram, smoothed histogram, peaks, thresholds and class means as JSON."""
    image = await read_uploaded_image(file, convert_to_grayscale=True)

    try:
        return await run_in_threadpool(
            analyze_spectral,
            image,
            n_classes,
            max_keep,
            min_height_frac,
            drop_spikes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ----------------------------------------------------------------------------
# Agglomerative and Mean Shift Segmentation
# ----------------------------------------------------------------------------

async def prepare_clustering_image(
    file: Optional[UploadFile],
    grayscale: bool,
    resize: bool,
    resize_width: int,
    resize_height: int,
    max_pixels: int
):
    image = await read_uploaded_image(
        file,
        convert_to_grayscale=False
    )

    # Validate dimensions before resizing
    if resize:
        if resize_width <= 0 or resize_height <= 0:
            raise HTTPException(
                status_code=400,
                detail="Resize dimensions must be positive."
            )

        width = resize_width
        height = resize_height
    else:
        height, width = image.shape[:2]

    # Prevent excessive RAM consumption
    if width * height > max_pixels:
        raise HTTPException(
            status_code=400,
            detail=f"Maximum supported pixel count is {max_pixels}. "
                   "Please reduce the image dimensions."
        )

    # Remove alpha channel
    if image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    # Select grayscale or RGB
    if grayscale and image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    elif not grayscale and image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    # Convert to 8-bit pixel values
    if image.dtype == np.uint16:
        image = np.rint(
            image.astype(np.float32) / 257
        ).astype(np.uint8)

    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    # Resize image before clustering
    if resize:
        interpolation = (
            cv2.INTER_AREA
            if width <= image.shape[1] and height <= image.shape[0]
            else cv2.INTER_LINEAR
        )

        image = cv2.resize(
            image,
            (width, height),
            interpolation=interpolation
        )

    return image


# ----------------------------------------------------------------------------
# Agglomerative Clustering
# ----------------------------------------------------------------------------

@app.post("/segmentation/agglomerative")
async def agglomerative_segmentation(
    file: Optional[UploadFile] = File(None),
    metric: Literal["euclidean", "cosine_similarity"] = "euclidean",
    linkage: Literal[
        "single", "complete", "mean", "centroid", "ward"
    ] = "mean",
    num_clusters: int = 3,
    grayscale: bool = True,
    resize: bool = True,
    resize_width: int = 32,
    resize_height: int = 32,
):
    """Return an agglomerative segmented image."""

    image = await prepare_clustering_image(
        file,
        grayscale,
        resize,
        resize_width,
        resize_height,
        MAX_AGGLOMERATIVE_PIXELS
    )

    try:
        segmented, cluster_count = await run_in_threadpool(
            segment_agglomerative,
            image,
            metric,
            linkage,
            num_clusters
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    response = process_image(segmented)
    response.headers["X-Cluster-Count"] = str(cluster_count)

    return response


# ----------------------------------------------------------------------------
# Agglomerative Dendrogram
# ----------------------------------------------------------------------------

@app.post("/segmentation/agglomerative/dendrogram")
async def agglomerative_dendrogram(
    file: Optional[UploadFile] = File(None),
    metric: Literal["euclidean", "cosine_similarity"] = "euclidean",
    linkage: Literal[
        "single", "complete", "mean", "centroid", "ward"
    ] = "mean",
    grayscale: bool = True,
    resize: bool = True,
    resize_width: int = 32,
    resize_height: int = 32,
    max_leaves: int = 30,
    output: Literal["png", "json"] = "png",
):
    """Return the dendrogram image or the complete merge history."""

    image = await prepare_clustering_image(
        file,
        grayscale,
        resize,
        resize_width,
        resize_height,
        MAX_AGGLOMERATIVE_PIXELS
    )

    try:
        merge_history = await run_in_threadpool(
            GenerateDendrogram,
            image,
            metric,
            linkage
        )

        # Return the hierarchy as JSON
        if output == "json":
            return {
                "width": int(image.shape[1]),
                "height": int(image.shape[0]),
                "pixel_count": int(
                    image.shape[0] * image.shape[1]
                ),
                "metric": metric,
                "linkage": linkage,
                "merge_history": merge_history.tolist()
            }

        # Render the hierarchy as a PNG
        dendrogram_png = await run_in_threadpool(
            render_dendrogram,
            merge_history,
            linkage,
            max_leaves
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    return Response(
        content=dendrogram_png,
        media_type="image/png"
    )


# ----------------------------------------------------------------------------
# Mean Shift Clustering
# ----------------------------------------------------------------------------

@app.post("/segmentation/mean-shift")
async def mean_shift_segmentation(
    file: Optional[UploadFile] = File(None),
    spatial_bandwidth: float = 5,
    range_bandwidth: float = 20,
    tolerance: float = 0.01,
    max_iterations: int = 30,
    merge_fraction: float = 0.5,
    grayscale: bool = True,
    resize: bool = True,
    resize_width: int = 64,
    resize_height: int = 64,
):
    """Return a Mean Shift segmented image."""

    image = await prepare_clustering_image(
        file,
        grayscale,
        resize,
        resize_width,
        resize_height,
        MAX_MEAN_SHIFT_PIXELS
    )

    try:
        segmented, cluster_count = await run_in_threadpool(
            segment_mean_shift,
            image,
            spatial_bandwidth,
            range_bandwidth,
            tolerance,
            max_iterations,
            merge_fraction
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    response = process_image(segmented)
    response.headers["X-Cluster-Count"] = str(cluster_count)

    return response