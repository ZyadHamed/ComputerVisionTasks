"""Face detection using the custom cascade, OpenCV Haar and YuNet."""

import pickle
from time import perf_counter
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[1] / "Models"

# OpenCV detectors contain mutable state. Protect shared detector instances.
_haar_lock = Lock()
_yunet_lock = Lock()


class ModelLoadError(RuntimeError):
    """A required local model could not be loaded."""


@lru_cache(maxsize=1)
def load_custom_cascade():
    path = MODEL_DIR / "cascade.pkl"

    try:
        # Only load a trusted, locally trained pickle file.
        with path.open("rb") as file:
            data = pickle.load(file)

        cascade = data["cascade"]
        feats = data["feats"]
        WIN = int(data["WIN"])
        A = np.array([sum(s[3] for s in st) for st, _ in cascade])

        if WIN <= 0 or len(cascade) == 0 or not np.all(np.isfinite(A)) or np.any(A <= 0):
            raise ValueError("Invalid cascade window or stage weights.")

        return cascade, feats, WIN, A
    except Exception as exc:
        raise ModelLoadError(f"Could not load {path.name}: {exc}") from exc


@lru_cache(maxsize=1)
def load_haar_cascade():
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(path)

    if detector.empty():
        raise ModelLoadError("Could not load OpenCV's frontal face Haar cascade.")

    return detector


@lru_cache(maxsize=1)
def load_yunet():
    path = MODEL_DIR / "yunet.onnx"

    if not path.is_file():
        raise ModelLoadError(f"Missing model: {path.name}")

    try:
        return cv2.FaceDetectorYN.create(
            model=str(path),
            config="",
            input_size=(320, 320),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5000,
        )
    except cv2.error as exc:
        raise ModelLoadError(f"Could not load {path.name}: {exc}") from exc


# -------------------- Custom cascade --------------------


def stump_predict(fv, thr, pol):
    return (pol * (fv - thr) >= 0).astype(np.int8)


def feature_values(ii, ys, xs, feat):
    v = 0.0
    for x, y, w, h, wt in feat:
        v = v + wt * (
            ii[ys+y+h, xs+x+w]
            - ii[ys+y, xs+x+w]
            - ii[ys+y+h, xs+x]
            + ii[ys+y, xs+x]
        )
    return v


def raw_detections(img, scale=1.25, step=1, min_face=60, min_std=1.0):
    if scale <= 1 or step < 1 or min_face < 1:
        raise ValueError("scale must be > 1; step and min_face must be positive.")

    cascade, feats, WIN, A = load_custom_cascade()
    img = img.astype(np.float64)
    H, W = img.shape
    out, k = [], 0

    while True:
        factor = scale ** k
        k += 1
        w, h = int(W / factor), int(H / factor)
        if min(w, h) < WIN:
            break
        if WIN * factor < min_face:
            continue

        cur = img if k == 1 else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        fx, fy = W / cur.shape[1], H / cur.shape[0]

        ii = np.zeros((h + 1, w + 1))
        ii[1:, 1:] = cur.cumsum(0).cumsum(1)
        ii2 = np.zeros((h + 1, w + 1))
        ii2[1:, 1:] = (cur ** 2).cumsum(0).cumsum(1)

        ys, xs = np.mgrid[0:h-WIN+1:step, 0:w-WIN+1:step]
        ys, xs = ys.ravel(), xs.ravel()

        def rs(I):
            return I[ys+WIN, xs+WIN] - I[ys, xs+WIN] - I[ys+WIN, xs] + I[ys, xs]

        mean = rs(ii) / WIN**2
        std = np.sqrt(np.maximum(rs(ii2) / WIN**2 - mean**2, 0)) + 1e-6

        alive = np.where(std > min_std)[0]
        conf = None

        for si, (stumps_s, thr_s) in enumerate(cascade):
            if len(alive) == 0:
                break

            sc = np.zeros(len(alive))
            for f, t, p, a in stumps_s:
                fv = feature_values(ii, ys[alive], xs[alive], feats[f]) / std[alive]
                sc += a * stump_predict(fv, t, p)

            keep = sc >= thr_s
            conf = (sc[keep] - thr_s) / A[si]
            alive = alive[keep]

        if len(alive):
            for i, c in zip(alive, conf):
                out.append((xs[i] * fx, ys[i] * fy, WIN * fx, c))

    return out


def iou(a, b):
    iw = max(0, min(a[0]+a[2], b[0]+b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[1]+a[2], b[1]+b[2]) - max(a[1], b[1]))
    inter = iw * ih
    return inter / (a[2]**2 + b[2]**2 - inter)


def group_boxes(boxes, iou_thr=0.3, min_neighbors=3):
    boxes = sorted(boxes, key=lambda b: -b[3])
    used = [False] * len(boxes)
    out = []

    for i, b in enumerate(boxes):
        if used[i]:
            continue
        members = [
            j for j in range(i, len(boxes))
            if not used[j] and iou(b, boxes[j]) > iou_thr
        ]
        for j in members:
            used[j] = True
        if len(members) >= min_neighbors:
            arr = np.array([boxes[j] for j in members])
            x, y, s = arr[:, 0].mean(), arr[:, 1].mean(), arr[:, 2].mean()
            out.append((int(x), int(y), int(s), int(s), len(members)))

    return out


def remove_nested(dets, nest=1.3):
    keep = []
    for i, (x, y, w, h, s) in enumerate(dets):
        cx, cy = x + w / 2, y + h / 2
        nested = any(
            j != i and X <= cx <= X + W and Y <= cy <= Y + H and W > nest * w
            for j, (X, Y, W, H, S) in enumerate(dets)
        )
        if not nested:
            keep.append((x, y, w, h, s))
    return keep


def detect_custom_faces(image, min_neighbors=3, min_face=60, step=1, scale=1.25):
    """Run the original custom detector on grayscale; return JSON-ready faces."""
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raw = raw_detections(gray, scale=scale, step=step, min_face=min_face)
    detections = remove_nested(group_boxes(raw, min_neighbors=min_neighbors))

    return [
        {
            "bbox": [int(x), int(y), int(w), int(h)],
            "confidence": None,
            "neighbors": int(neighbors),
            "landmarks": None,
        }
        for x, y, w, h, neighbors in detections
    ]


# -------------------- OpenCV Haar --------------------


def detect_haar_faces(image, scale_factor=1.05, min_neighbors=5, min_face=20):
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.equalizeHist(gray)

    with _haar_lock:
        haar = load_haar_cascade()
        faces = haar.detectMultiScale(
            enhanced,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(min_face, min_face),
        )

    return [
        {
            "bbox": [int(x), int(y), int(w), int(h)],
            "confidence": None,
            "neighbors": None,
            "landmarks": None,
        }
        for x, y, w, h in faces
    ]


# -------------------- YuNet --------------------


def detect_yunet_faces(image, score_threshold=0.6, nms_threshold=0.3, top_k=5000):
    """Single-scale YuNet detection, as in the supplied code (original resolution)."""
    h, w = image.shape[:2]

    with _yunet_lock:
        detector = load_yunet()
        detector.setInputSize((w, h))
        detector.setScoreThreshold(score_threshold)
        detector.setNMSThreshold(nms_threshold)
        detector.setTopK(top_k)
        _, faces = detector.detect(image)

    if faces is None:
        return []

    return [
        {
            "bbox": face[:4].astype(int).tolist(),
            "confidence": float(face[-1]),
            "neighbors": None,
            "landmarks": face[4:14].reshape(5, 2).tolist(),
        }
        for face in faces
    ]


# -------------------- Public dispatch and visualization --------------------


def detect_faces(image, method="custom", **kwargs):
    methods = {
        "custom": detect_custom_faces,
        "haar": detect_haar_faces,
        "yunet": detect_yunet_faces,
    }
    if method not in methods:
        raise ValueError(f"Unsupported face detection method: {method}")

    start = perf_counter()
    faces = methods[method](image, **kwargs)
    return {
        "method": method,
        "face_count": len(faces),
        "faces": faces,
        "elapsed_ms": round((perf_counter() - start) * 1000, 2),
    }


def compare_detectors(image):
    """Run the three original algorithms with their default parameters."""
    return {
        "results": {
            method: detect_faces(image, method)
            for method in ("custom", "haar", "yunet")
        }
    }


def draw_detections(image, faces):
    result = image.copy()
    for face in faces:
        x, y, w, h = face["bbox"]
        color = (0, 255, 0)
        cv2.rectangle(result, (x, y), (x+w, y+h), color, 2)

        if face["confidence"] is not None:
            cv2.putText(
                result, f"{face['confidence']:.2f}", (x, max(12, y-5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
            )

    return result
