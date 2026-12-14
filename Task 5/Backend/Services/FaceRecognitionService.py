"""Pretrained PCA recognition for cropped Olivetti faces and LFW group photos.

All color inputs and annotated outputs use OpenCV BGR. Dataset mode also
accepts grayscale images. No model is trained or modified during inference.
"""

from functools import lru_cache
from pathlib import Path
from time import perf_counter
import base64
import cv2
import numpy as np

from Backend.Services.FaceDetectionService import (
    MODEL_DIR, ModelLoadError, detect_yunet_faces,
)

DATASET_IMAGE_SIZE = (64, 64)
IMAGE_SIZE = (112, 112)
SIMILARITY_THRESHOLD = 0.70
DATASET_MODEL_PATH = MODEL_DIR / "pca_dataset_recognition.npz"
GROUP_MODEL_PATH = MODEL_DIR / "pca_group_recognition.npz"


def _load_model(path, mode):
    """Read the notebook's NPZ format and validate its array dimensions."""
    path = Path(path)
    expected_size = DATASET_IMAGE_SIZE if mode == "dataset" else IMAGE_SIZE
    try:
        with np.load(path, allow_pickle=False) as data:
            mean_face = data["mean_face"]
            gallery_weights = data["gallery_weights"]
            gallery_faces = (
            data["gallery_faces"]
            if "gallery_faces" in data.files
            else None
            )
            names = data["names"]
            image_size = tuple(data["image_size"].tolist()) if "image_size" in data else expected_size
            if image_size != expected_size:
                raise ValueError(f"Expected image_size={expected_size}, got {image_size}.")

            if mode == "dataset":
                W = data["eigenfaces"]
                y_gallery = data["gallery_labels"]
                eigenvalues = data["eigenvalues"]
                if eigenvalues.ndim != 1 or not np.all(np.isfinite(eigenvalues)) or np.any(eigenvalues <= 0):
                    raise ValueError("Dataset whitening requires positive finite eigenvalues.")
                whitening_scale = np.sqrt(eigenvalues)
                threshold = float(data["similarity_threshold"].item())
            else:
                W = data["W"]
                y_gallery = data["y_gallery"]
                whitening_scale = None
                if "best_alpha" in data and float(data["best_alpha"].item()) != 0:
                    raise ValueError("Group recognition requires the original non-whitened model.")
                if "whitening_scale" in data and not np.allclose(data["whitening_scale"], 1):
                    raise ValueError("Group recognition requires non-whitened gallery weights.")
                threshold = float(data["similarity_threshold"].item()) if "similarity_threshold" in data else SIMILARITY_THRESHOLD

        n_features = expected_size[0] * expected_size[1]
        if mean_face.shape != (n_features,):
            raise ValueError("Invalid mean face shape.")
        if W.ndim != 2 or W.shape[0] != n_features or W.shape[1] == 0:
            raise ValueError("Invalid PCA projection matrix shape.")
        if gallery_weights.ndim != 2 or gallery_weights.shape[1] != W.shape[1]:
            raise ValueError("Gallery weights do not match the projection matrix.")
        if whitening_scale is not None and whitening_scale.shape != (W.shape[1],):
            raise ValueError("Eigenvalues do not match the dataset projection matrix.")
        if y_gallery.ndim != 1 or len(y_gallery) == 0 or len(y_gallery) != len(gallery_weights):
            raise ValueError("Invalid gallery labels.")
        if names.ndim != 1 or not np.issubdtype(y_gallery.dtype, np.integer):
            raise ValueError("Invalid names or label data type.")
        if np.any(y_gallery < 0) or np.any(y_gallery >= len(names)):
            raise ValueError("Gallery labels do not index the names array.")
        if not all(np.all(np.isfinite(a)) for a in (mean_face, W, gallery_weights)):
            raise ValueError("PCA model contains non-finite values.")
        _validate_threshold(threshold)

        return {
            "mean_face": mean_face,
            "W": W,
            "gallery_weights": gallery_weights,
            "gallery_faces": gallery_faces,
            "y_gallery": y_gallery,
            "names": names.astype(str),
            "image_size": expected_size,
            "whitening_scale": whitening_scale,
            "similarity_threshold": threshold,
        }
    except Exception as exc:
        raise ModelLoadError(f"Could not load {path.name}: {exc}") from exc


@lru_cache(maxsize=1)
def load_dataset_model():
    return _load_model(DATASET_MODEL_PATH, "dataset")


@lru_cache(maxsize=1)
def load_group_model():
    return _load_model(GROUP_MODEL_PATH, "group")


def save_model(mean_face, W, gallery_weights, y_gallery, names,
               similarity_threshold=SIMILARITY_THRESHOLD, path=None):
    """Save the original non-whitened group model format (optional utility)."""
    path = GROUP_MODEL_PATH if path is None else path
    np.savez_compressed(
        path, mean_face=mean_face, W=W, gallery_weights=gallery_weights,
        y_gallery=y_gallery, names=np.asarray(names, dtype=str),
        image_size=np.array(IMAGE_SIZE), similarity_threshold=similarity_threshold,
    )
    load_group_model.cache_clear()


# -------------------- PCA from scratch --------------------


def fit_pca(X):
    mean = X.mean(axis=0)
    A = X - mean
    L = (A @ A.T) / (len(X) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    valid = eigenvalues > eigenvalues[0] * 1e-10
    eigenvalues = eigenvalues[valid]
    eigenvectors = eigenvectors[:, valid]
    eigenfaces = A.T @ eigenvectors
    eigenfaces /= np.linalg.norm(eigenfaces, axis=0)
    return mean, eigenfaces, eigenvalues


def project(X, mean, eigenfaces, whitening_scale=None):
    weights = (X - mean) @ eigenfaces
    if whitening_scale is not None:
        weights = weights / whitening_scale
    return weights


def reconstruct(weights, mean, eigenfaces, whitening_scale=None):
    if whitening_scale is not None:
        weights = weights * whitening_scale
    return weights @ eigenfaces.T + mean


def cosine_similarity(query, gallery):
    numerator = gallery @ query
    denominator = np.linalg.norm(gallery, axis=1) * np.linalg.norm(query)
    return numerator / np.maximum(denominator, 1e-10)


def predict(query_weights, gallery_weights, gallery_labels):
    predictions = []
    for query in query_weights:
        similarities = cosine_similarity(query, gallery_weights)
        predictions.append(gallery_labels[np.argmax(similarities)])
    return np.array(predictions)


# -------------------- Original notebook preprocessing --------------------


def preprocess_dataset_face(image):
    """Already cropped face: reproduce Olivetti's 64x64 preprocessing."""
    face = np.asarray(image)
    if face.dtype != np.uint8:
        # The original notebook accepts floats in [0, 1].
        if np.issubdtype(face.dtype, np.floating):
            face = np.rint(face * 255).clip(0, 255).astype(np.uint8)
        elif face.dtype == np.uint16:
            face = np.rint(face.astype(np.float32) / 257).astype(np.uint8)
        else:
            face = face.clip(0, 255).astype(np.uint8)
    if face.ndim == 3:
        face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(face, DATASET_IMAGE_SIZE)
    return cv2.equalizeHist(face).astype(np.float64).flatten() / 255.0


def preprocess_group_face(image, face):
    """Original 112x112 YuNet eye alignment and global histogram equalization."""
    if isinstance(face, dict):
        landmarks = face.get("landmarks")
        if landmarks is None:
            raise ValueError("PCA face alignment requires YuNet eye landmarks.")
        eyes = np.asarray(landmarks, dtype=np.float32)[:2]
    else:
        eyes = face[4:8].reshape(2, 2)

    eyes = eyes[np.argsort(eyes[:, 0])]
    left_eye, right_eye = eyes
    dx, dy = right_eye - left_eye
    distance = np.sqrt(dx**2 + dy**2)
    if distance < 10:
        return None

    angle = np.degrees(np.arctan2(dy, dx))
    desired_distance = 40
    scale = desired_distance / distance
    center = (left_eye + right_eye) / 2
    matrix = cv2.getRotationMatrix2D(tuple(center.astype(float)), angle, scale)
    matrix[0, 2] += 56 - center[0]
    matrix[1, 2] += 42 - center[1]
    aligned = cv2.warpAffine(image, matrix, IMAGE_SIZE, borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    return gray.astype(np.float64).flatten() / 255.0


# -------------------- Recognition --------------------


def _validate_threshold(threshold):
    if not np.isfinite(threshold) or not -1 <= threshold <= 1:
        raise ValueError("Similarity threshold must be between -1 and 1.")


def encode_gallery_face(model, index):
    if model["gallery_faces"] is None:
        return None

    width, height = model["image_size"]

    face = model["gallery_faces"][index]
    face = face.reshape(height, width)

    # Convert normalized pixels [0, 1] into [0, 255]
    face = np.rint(face * 255).clip(0, 255).astype(np.uint8)

    success, encoded = cv2.imencode(".png", face)

    if not success:
        raise ValueError("Failed to encode gallery face.")

    image_base64 = base64.b64encode(
        encoded.tobytes()
    ).decode("ascii")

    return f"data:image/png;base64,{image_base64}"

def _recognize_vector(vector, model, similarity_threshold=None, bbox=None):
    threshold = (
        model["similarity_threshold"]
        if similarity_threshold is None
        else similarity_threshold
    )

    _validate_threshold(threshold)

    weights = project(
        vector.reshape(1, -1),
        model["mean_face"],
        model["W"],
        model["whitening_scale"],
    )

    similarities = cosine_similarity(
        weights.ravel(),
        model["gallery_weights"]
    )

    nearest = int(np.argmax(similarities))
    score = float(similarities[nearest])
    recognized = bool(score >= threshold)

    label = int(model["y_gallery"][nearest])
    closest_name = str(model["names"][label])

    return {
        "bbox": bbox,
        "name": closest_name if recognized else "Unknown",
        "similarity": score,
        "recognized": recognized,
        "closest_match": {
            "index": nearest,
            "name": closest_name,
            "image": encode_gallery_face(model, nearest)
        }
    }

def recognize_dataset_image(image, similarity_threshold=None):
    """Classify a cropped Olivetti face with the dataset model; no detection."""
    model = load_dataset_model()
    vector = preprocess_dataset_face(image)
    face = _recognize_vector(vector, model, similarity_threshold)
    return {
        "method": "pca", "mode": "dataset", "face_count": 1,
        "detected_face_count": None, "skipped_face_count": 0, "faces": [face],
    }


def recognize_group_face(image, face, model=None, similarity_threshold=None):
    """Recognize one YuNet detection, skipping faces with too-close eye landmarks."""
    vector = preprocess_group_face(image, face)
    if vector is None:
        return None
    if model is None:
        model = load_group_model()
    bbox = face["bbox"] if isinstance(face, dict) else face[:4].astype(int).tolist()
    return _recognize_vector(vector, model, similarity_threshold, bbox)


def recognize_group_image(image, similarity_threshold=None,
                          score_threshold=0.6, nms_threshold=0.3, top_k=5000):
    model = load_group_model()
    faces = detect_yunet_faces(image, score_threshold, nms_threshold, top_k)
    recognized_faces = []
    for face in faces:
        result = recognize_group_face(image, face, model, similarity_threshold)
        if result is not None:
            recognized_faces.append(result)
    return {
        "method": "pca", "mode": "group",
        "face_count": len(recognized_faces),
        "detected_face_count": len(faces),
        "skipped_face_count": len(faces) - len(recognized_faces),
        "faces": recognized_faces,
    }


def recognize_faces(image, mode="group", similarity_threshold=None,
                    score_threshold=0.6, nms_threshold=0.3, top_k=5000):
    start = perf_counter()
    if mode == "dataset":
        result = recognize_dataset_image(image, similarity_threshold)
    elif mode == "group":
        result = recognize_group_image(
            image, similarity_threshold, score_threshold, nms_threshold, top_k,
        )
    else:
        raise ValueError(f"Unsupported recognition mode: {mode}")
    result["recognized_face_count"] = sum(face["recognized"] for face in result["faces"])
    result["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
    return result


def draw_recognitions(image, recognitions):
    """Draw the prediction; dataset mode uses a caption instead of a box."""
    result = image.copy()
    if result.ndim == 2:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)
    for face in recognitions:
        color = (0, 255, 0) if face["recognized"] else (0, 0, 255)
        label = f"{face['name']} ({face['similarity']:.2f})"
        if face["bbox"] is None:
            # Enlarge the preview only, not the pixels used for recognition.
            (text_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            width = max(256, text_width + 20, result.shape[1])
            if width != result.shape[1]:
                height = round(result.shape[0] * width / result.shape[1])
                result = cv2.resize(result, (width, height), interpolation=cv2.INTER_NEAREST)
            result = cv2.copyMakeBorder(result, 0, 38, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
            cv2.putText(result, label, (10, result.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            continue
        x, y, w, h = face["bbox"]
        cv2.rectangle(result, (x, y), (x+w, y+h), color, 2)
        cv2.putText(result, label, (x, max(20, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return result
