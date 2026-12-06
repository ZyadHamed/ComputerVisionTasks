"""Convert segmentation memberships into the existing interactive viewer contract."""
import numpy as np


def _rgb_uint8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim == 2:
        image = image[..., None]
    if image.ndim != 3 or image.shape[2] not in (1, 3):
        raise ValueError("Expected a grayscale or RGB image")
    if not image.size or not np.isfinite(image).all():
        raise ValueError("Expected a non-empty image with finite values")
    if image.dtype != np.uint8:
        values = image.astype(np.float64)
        if np.issubdtype(image.dtype, np.integer):
            values *= 255.0 / np.iinfo(image.dtype).max
        elif values.max() <= 1 and values.min() >= 0:
            values *= 255.0
        image = np.rint(np.clip(values, 0, 255)).astype(np.uint8)
    if image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    return image


def BuildLabelResult(image: np.ndarray, label_map: np.ndarray) -> dict:
    """Return the same JSON shape as BuildClusterResult, without ImageCluster objects."""
    image = _rgb_uint8(image)
    label_map = np.asarray(label_map)
    height, width = image.shape[:2]
    if label_map.shape != (height, width):
        raise ValueError("Label map must match the image dimensions")
    if not np.issubdtype(label_map.dtype, np.integer) or np.any(label_map < 0):
        raise ValueError("Labels must be non-negative integers")

    # Omit empty classes and make IDs contiguous (the Angular viewer requires this).
    original_ids, labels = np.unique(label_map.ravel(), return_inverse=True)
    labels = labels.reshape(-1)
    n = len(original_ids)
    counts = np.bincount(labels, minlength=n)
    pixels = image.reshape(-1, 3)

    # Sum all RGB channels by class, then divide by pixel count.
    means = np.stack([
        np.bincount(labels, weights=pixels[:, c], minlength=n) / counts
        for c in range(3)
    ], axis=1)
    means = np.rint(means).astype(np.uint8)

    # Find a real pixel nearest each class's spatial centroid, without scanning
    # the complete image separately for every class.
    flat_indices = np.arange(labels.size, dtype=np.intp)
    y, x = np.divmod(flat_indices, width)
    cx = np.bincount(labels, weights=x, minlength=n) / counts
    cy = np.bincount(labels, weights=y, minlength=n) / counts
    squared_distances = (x - cx[labels]) ** 2 + (y - cy[labels]) ** 2
    best = np.full(n, np.inf)
    np.minimum.at(best, labels, squared_distances)
    anchors = np.full(n, labels.size, dtype=np.intp)
    nearest = squared_distances == best[labels]
    np.minimum.at(anchors, labels[nearest], flat_indices[nearest])

    return {
        "width": int(width),
        "height": int(height),
        "cluster_count": n,
        "labels": labels.tolist(),
        "clusters": [
            {
                "id": i,
                "source_label": int(original_ids[i]),
                "pixel_count": int(counts[i]),
                "mean_color": means[i].tolist(),
                "anchor": {"x": int(anchors[i] % width), "y": int(anchors[i] // width)},
            }
            for i in range(n)
        ],
    }
