"""Grayscale preprocessing and seed-based region-growing segmentation."""

from collections import deque

import cv2
import numpy as np


def prepare_grayscale(
    image: np.ndarray,
    gaussian_kernel: tuple[int, int] = (5, 5),
    apply_gaussian: bool = True,
) -> np.ndarray:
    """Convert RGB or grayscale input to normalized float32, optionally blurred."""
    image = np.asarray(image)
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise ValueError("Image must contain finite numeric values.")

    if image.ndim == 3:
        if image.shape[2] != 3:
            raise ValueError("Expected an RGB image with three channels.")
        if image.shape[0] == 0 or image.shape[1] == 0:
            raise ValueError("Image must not be empty.")
        grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    elif image.ndim == 2:
        if image.shape[0] == 0 or image.shape[1] == 0:
            raise ValueError("Image must not be empty.")
        grayscale = image
    else:
        raise ValueError("Expected a 2D grayscale or 3D RGB image.")

    if np.issubdtype(grayscale.dtype, np.integer):
        if np.any(grayscale < 0):
            raise ValueError("Image pixel values must be non-negative.")
        normalized = grayscale.astype(np.float32) / np.iinfo(grayscale.dtype).max
    else:
        normalized = grayscale.astype(np.float32)
        if np.any(normalized < 0) or np.any(normalized > 255):
            raise ValueError("Image pixel values must be in the range [0, 255].")
        if normalized.max() > 1:
            normalized /= 255.0

    if apply_gaussian:
        if (
            len(gaussian_kernel) != 2
            or any(not isinstance(size, (int, np.integer)) for size in gaussian_kernel)
            or any(size < 1 or size % 2 == 0 for size in gaussian_kernel)
        ):
            raise ValueError("Gaussian kernel dimensions must be positive odd integers.")
        normalized = cv2.GaussianBlur(
            normalized,
            tuple(int(size) for size in gaussian_kernel),
            sigmaX=0,
        )
    return normalized


def region_growing(
    image: np.ndarray,
    seed: tuple[int, int],
    threshold: float,
    connectivity: int = 4,
) -> np.ndarray:
    """Grow a binary region using a seed-relative intensity threshold.

    ``image`` must be a finite 2D grayscale image normalized to [0, 1].
    ``seed`` is in (y, x) order, following NumPy indexing.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 2 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("Region Growing expects a non-empty 2D grayscale image.")
    if not np.isfinite(image).all():
        raise ValueError("Image contains non-finite values.")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Threshold must be finite and non-negative.")
    if connectivity not in (4, 8):
        raise ValueError("Connectivity must be 4 or 8.")
    if len(seed) != 2:
        raise ValueError("Seed must be given as (y, x).")

    seed_y, seed_x = seed
    if (
        not isinstance(seed_y, (int, np.integer))
        or isinstance(seed_y, (bool, np.bool_))
        or not isinstance(seed_x, (int, np.integer))
        or isinstance(seed_x, (bool, np.bool_))
    ):
        raise ValueError("Seed coordinates must be integers.")

    height, width = image.shape
    if not (0 <= seed_y < height and 0 <= seed_x < width):
        raise ValueError("Seed coordinates must lie inside the image.")

    if connectivity == 4:
        neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1))
    else:
        neighbors = (
            (-1, -1), (-1, 0), (-1, 1),
            (0, -1),             (0, 1),
            (1, -1),  (1, 0),    (1, 1),
        )

    seed_intensity = image[seed_y, seed_x]
    visited = np.zeros((height, width), dtype=bool)
    region = np.zeros((height, width), dtype=np.uint8)
    queue = deque([(seed_y, seed_x)])
    visited[seed_y, seed_x] = True
    region[seed_y, seed_x] = 1

    while queue:
        current_y, current_x = queue.popleft()
        for dy, dx in neighbors:
            next_y, next_x = current_y + dy, current_x + dx
            if (
                0 <= next_y < height
                and 0 <= next_x < width
                and not visited[next_y, next_x]
            ):
                visited[next_y, next_x] = True
                if abs(float(image[next_y, next_x]) - float(seed_intensity)) <= threshold:
                    region[next_y, next_x] = 1
                    queue.append((next_y, next_x))

    return region


def segment_region_growing(
    image: np.ndarray,
    seed: tuple[int, int],
    threshold: float = 0.10,
    connectivity: int = 4,
    gaussian_kernel: tuple[int, int] = (5, 5),
    apply_gaussian: bool = True,
) -> np.ndarray:
    """Preprocess an RGB/grayscale image and return its binary grown region."""
    grayscale = prepare_grayscale(
        image,
        gaussian_kernel=gaussian_kernel,
        apply_gaussian=apply_gaussian,
    )
    return region_growing(
        grayscale,
        seed=seed,
        threshold=threshold,
        connectivity=connectivity,
    )
