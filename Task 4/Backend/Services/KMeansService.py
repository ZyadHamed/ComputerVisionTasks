"""K-Means image segmentation using RGB or circular HSV pixel features."""

import cv2
import numpy as np


def _validate_features(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("Features must be a non-empty 2D array.")
    if not np.isfinite(features).all():
        raise ValueError("Features contain non-finite values.")
    return features


def prepare_rgb_features(image_rgb: np.ndarray) -> np.ndarray:
    """Return normalized RGB pixels as an (N, 3) feature matrix."""
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("Expected a non-empty RGB image with three channels.")
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise ValueError("Image must contain finite numeric values.")

    if np.issubdtype(image.dtype, np.integer):
        if np.any(image < 0):
            raise ValueError("Image pixel values must be non-negative.")
        scale = np.iinfo(image.dtype).max
        image_float = image.astype(np.float32) / scale
    else:
        image_float = image.astype(np.float32)
        if np.any(image_float < 0) or np.any(image_float > 255):
            raise ValueError("Image pixel values must be in the range [0, 255].")
        if image_float.max() > 1:
            image_float /= 255.0

    return image_float.reshape(-1, 3)


def prepare_hsv_features(image_rgb: np.ndarray) -> np.ndarray:
    """Return normalized HSV features with saturation-weighted circular hue."""
    rgb_features = prepare_rgb_features(image_rgb)
    rgb_image = rgb_features.reshape(np.asarray(image_rgb).shape)
    rgb_uint8 = np.rint(np.clip(rgb_image * 255.0, 0, 255)).astype(np.uint8)
    hsv = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2HSV).astype(np.float32)

    hue_angle = hsv[:, :, 0] * (2.0 * np.pi / 180.0)
    saturation = hsv[:, :, 1] / 255.0
    value = hsv[:, :, 2] / 255.0
    features = np.stack(
        [
            saturation * np.cos(hue_angle),
            saturation * np.sin(hue_angle),
            value,
        ],
        axis=2,
    )
    return features.reshape(-1, 3).astype(np.float32)


def initialize_centroids(
    features: np.ndarray,
    k: int,
    random_state: int = 42,
) -> np.ndarray:
    """Choose initial centroids using K-Means++."""
    features = _validate_features(features)
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError("K must be an integer.")
    if k < 1 or k > features.shape[0]:
        raise ValueError("K must be between 1 and the number of pixels.")

    rng = np.random.default_rng(random_state)
    centroids = [features[rng.integers(features.shape[0])]]
    min_distances_sq = np.sum((features - centroids[0]) ** 2, axis=1)

    for _ in range(1, k):
        total_distance = min_distances_sq.sum()
        if total_distance <= 0:
            next_index = rng.integers(features.shape[0])
        else:
            next_index = rng.choice(
                features.shape[0],
                p=min_distances_sq / total_distance,
            )

        centroid = features[next_index]
        centroids.append(centroid)
        min_distances_sq = np.minimum(
            min_distances_sq,
            np.sum((features - centroid) ** 2, axis=1),
        )

    return np.asarray(centroids, dtype=np.float32)


def assign_clusters(
    features: np.ndarray,
    centroids: np.ndarray,
    batch_size: int = 20000,
) -> np.ndarray:
    """Assign each feature vector to its nearest centroid in bounded batches."""
    features = _validate_features(features)
    centroids = _validate_features(centroids)
    if centroids.shape[1] != features.shape[1]:
        raise ValueError("Feature and centroid dimensions must match.")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("Batch size must be a positive integer.")

    labels = np.empty(features.shape[0], dtype=np.int32)
    for start in range(0, features.shape[0], batch_size):
        end = min(start + batch_size, features.shape[0])
        batch = features[start:end]
        distances_sq = np.sum(
            (batch[:, None, :] - centroids[None, :, :]) ** 2,
            axis=2,
        )
        labels[start:end] = np.argmin(distances_sq, axis=1)
    return labels


def update_centroids(
    features: np.ndarray,
    labels: np.ndarray,
    k: int,
    random_state: int = 42,
) -> np.ndarray:
    """Recalculate means, re-seeding any empty cluster from an input pixel."""
    features = _validate_features(features)
    labels = np.asarray(labels)
    if labels.shape != (features.shape[0],):
        raise ValueError("Labels must contain one cluster ID per feature.")
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)):
        raise ValueError("K must be an integer.")
    if k < 1 or np.any(labels < 0) or np.any(labels >= k):
        raise ValueError("Labels must be valid cluster IDs for K.")

    rng = np.random.default_rng(random_state)
    centroids = np.zeros((k, features.shape[1]), dtype=np.float32)
    for cluster_id in range(k):
        cluster_features = features[labels == cluster_id]
        if cluster_features.size:
            centroids[cluster_id] = cluster_features.mean(axis=0)
        else:
            centroids[cluster_id] = features[rng.integers(features.shape[0])]
    return centroids


def kmeans(
    features: np.ndarray,
    k: int,
    max_iter: int = 100,
    tol: float = 1e-4,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster a feature matrix and return labels and centroid vectors."""
    features = _validate_features(features)
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("Maximum iterations must be a positive integer.")
    if not np.isfinite(tol) or tol < 0:
        raise ValueError("Tolerance must be finite and non-negative.")

    centroids = initialize_centroids(features, k, random_state)
    for iteration in range(max_iter):
        labels = assign_clusters(features, centroids)
        new_centroids = update_centroids(
            features,
            labels,
            k,
            random_state + iteration + 1,
        )
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            break

    return assign_clusters(features, centroids), centroids


def segment_kmeans(
    image_rgb: np.ndarray,
    k: int = 3,
    color_space: str = "rgb",
    max_iter: int = 100,
    tol: float = 1e-4,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a label image, feature centroids, and RGB segmentation image.

    For HSV segmentation, the displayed RGB color of each cluster is the mean
    RGB color of its original pixels because HSV feature centroids are not RGB.
    """
    rgb_features = prepare_rgb_features(image_rgb)
    normalized_rgb = rgb_features.reshape(np.asarray(image_rgb).shape)
    normalized_rgb_uint8 = np.rint(
        np.clip(normalized_rgb * 255.0, 0, 255)
    ).astype(np.uint8)

    selected_space = color_space.lower()
    if selected_space == "rgb":
        features = rgb_features
    elif selected_space == "hsv":
        features = prepare_hsv_features(normalized_rgb_uint8)
    else:
        raise ValueError("Color space must be 'rgb' or 'hsv'.")

    labels, centroids = kmeans(
        features,
        k,
        max_iter=max_iter,
        tol=tol,
        random_state=random_state,
    )
    height, width = normalized_rgb.shape[:2]
    label_image = labels.reshape(height, width)

    if selected_space == "rgb":
        segmented = centroids[labels].reshape(height, width, 3)
    else:
        segmented_pixels = np.zeros_like(rgb_features)
        for cluster_id in range(k):
            cluster_mask = labels == cluster_id
            if np.any(cluster_mask):
                segmented_pixels[cluster_mask] = rgb_features[cluster_mask].mean(axis=0)
        segmented = segmented_pixels.reshape(height, width, 3)

    segmented_rgb_uint8 = np.rint(
        np.clip(segmented * 255.0, 0, 255)
    ).astype(np.uint8)
    return label_image, centroids, segmented_rgb_uint8
