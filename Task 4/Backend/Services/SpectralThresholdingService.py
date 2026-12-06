"""Spectral (multi-modal) histogram thresholding, with multilevel Otsu for comparison.

Pipeline (Tsai 1995, Gurung & Tamang 2019):
  1. Build the gray-level histogram.
  2. Smooth it (DFT low-pass filter, or Tsai's Gaussian kernel).
  3. Detect peaks (each peak ~ the mean of one pixel class).
  4. Detect valleys between adjacent peaks (each valley = one threshold).
  5. Segment the image and evaluate it with the uniformity measure.

Only NumPy is used; no OpenCV.
"""

import numpy as np

LEVELS = 256


# ----------------------------------------------------------------------------
# Input preparation and histogram
# ----------------------------------------------------------------------------

def prepare_gray_uint8(image: np.ndarray) -> np.ndarray:
    """Return an 8-bit grayscale image from a grayscale or RGB(A) array.

    RGB(A) input uses the standard weights (Gurung Eq. 1); alpha is ignored.
    Non-uint8 data is rescaled to [0, 255] using the dtype's range.
    """
    image = np.asarray(image)
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("Expected a non-empty grayscale or RGB image.")
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise ValueError("Image must contain finite numeric values.")

    if image.ndim == 3:
        if image.shape[2] not in (3, 4):
            raise ValueError("Expected an image with 1, 3 or 4 channels.")
        rgb = image[:, :, :3].astype(np.float64)
        gray = 0.2989 * rgb[..., 0] + 0.5870 * rgb[..., 1] + 0.1140 * rgb[..., 2]
    else:
        gray = image.astype(np.float64)

    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.integer):
            gray = gray * (255.0 / np.iinfo(image.dtype).max)
        elif gray.max() <= 1.0:
            gray = gray * 255.0

    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def histogram(gray: np.ndarray, L: int = LEVELS) -> np.ndarray:
    """h[i] = number of pixels with gray level i."""
    return np.bincount(gray.ravel(), minlength=L).astype(np.float64)


# ----------------------------------------------------------------------------
# Smoothing
# ----------------------------------------------------------------------------

def dft_lowpass(h: np.ndarray, keep: float) -> np.ndarray:
    """DFT low-pass smoothing with a Gaussian-shaped cutoff at `keep` frequency bins.

    The histogram is mirrored first (even extension) so the periodic DFT does not
    create a fake jump between h[255] and h[0]. Smaller `keep` => smoother curve
    => fewer peaks.
    """
    ext = np.concatenate([h, h[::-1]])
    F = np.fft.rfft(ext)
    f = np.arange(len(F))
    F *= np.exp(-0.5 * (f / keep) ** 2)
    out = np.fft.irfft(F, n=len(ext))[: len(h)]
    return np.maximum(out, 0)


def gaussian_smooth(h: np.ndarray, n_iter: int) -> np.ndarray:
    """Tsai's alternative: repeatedly convolve with the W=3 kernel [0.2261, 0.5478, 0.2261]."""
    k = np.array([0.2261, 0.5478, 0.2261])
    out = h.copy()
    for _ in range(n_iter):
        p = np.pad(out, 1, mode="edge")
        out = k[0] * p[:-2] + k[1] * p[1:-1] + k[2] * p[2:]
    return out


# ----------------------------------------------------------------------------
# Peaks, valleys, curvature fallback
# ----------------------------------------------------------------------------

def find_peaks(
    hs: np.ndarray,
    min_height_frac: float = 0.005,
    min_prom_frac: float = 0.002,
) -> list[int]:
    """Peak: hs[i] > hs[i-1] and hs[i] >= hs[i+1] (Tsai Sec. 2).

    Two noise filters are applied: absolute height (tiny bumps) and prominence
    (a bump on the shoulder of a bigger peak is not a class).
    """
    cand = [
        i for i in range(1, len(hs) - 1)
        if hs[i] > hs[i - 1] and hs[i] >= hs[i + 1] and hs[i] >= min_height_frac * hs.max()
    ]
    keep = []
    for p in cand:
        left = [q for q in cand if q < p and hs[q] >= hs[p]]
        right = [q for q in cand if q > p and hs[q] >= hs[p]]
        lmin = hs[(left[-1] if left else 0): p + 1].min()
        rmin = hs[p: (right[0] + 1 if right else len(hs))].min()
        if hs[p] - max(lmin, rmin) >= min_prom_frac * hs.max():
            keep.append(p)
    return keep


def find_valleys(hs: np.ndarray, peaks: list[int]) -> list[int]:
    """Lowest point between two neighbouring peaks -> one threshold per adjacent pair."""
    return [p1 + int(np.argmin(hs[p1: p2 + 1])) for p1, p2 in zip(peaks[:-1], peaks[1:])]


def max_curvature_points(hs: np.ndarray, peaks: list[int], n_extra: int, R: int = 3) -> list[int]:
    """Tsai Sec. 3 fallback: extra thresholds at points of maximum curvature.

    Used when the histogram has fewer peaks than the requested number of classes.
    """
    L = len(hs)
    psi = np.zeros(L)
    for t in range(R, L - R):
        psi[t] = sum((hs[t + j] - hs[t - j]) / (2 * j) for j in range(1, R + 1)) / R
    K = np.zeros(L)
    for t in range(2 * R, L - 2 * R):
        K[t] = sum(abs(psi[t + j] - psi[t - j]) for j in range(1, R + 1)) / R
    for p in peaks:
        K[max(0, p - R): p + R + 1] = 0
    chosen: list[int] = []
    for t in np.argsort(K)[::-1]:
        if K[t] <= 0 or len(chosen) == n_extra:
            break
        if all(abs(int(t) - c) >= R for c in chosen):
            chosen.append(int(t))
    return chosen


# ----------------------------------------------------------------------------
# Spectral thresholding
# ----------------------------------------------------------------------------

def remove_spikes(h: np.ndarray, ratio: float = 5) -> np.ndarray:
    """Zero a saturated border level (0 / 255) if it is > `ratio` x its neighbour."""
    h = h.copy()
    if h[0] > ratio * h[1]:
        h[0] = 0
    if h[-1] > ratio * h[-2]:
        h[-1] = 0
    return h


def pick_peak_count(trace: list) -> int:
    """Automatic class count: the peak count (>= 2) that stays constant over the
    longest run of consecutive smoothing levels."""
    counts = [len(t[2]) for t in trace]
    best, best_len, i = 1, 0, 0
    while i < len(counts):
        j = i
        while j + 1 < len(counts) and counts[j + 1] == counts[i]:
            j += 1
        if counts[i] >= 2 and (j - i + 1) >= best_len:  # ties go to the smoother run
            best, best_len = counts[i], j - i + 1
        i = j + 1
    return best


def spectral_threshold(
    h: np.ndarray,
    n_classes: int | None = None,
    max_keep: int = 40,
    min_height_frac: float = 0.005,
    drop_spikes: bool = True,
) -> dict:
    """Spectral multi-modal thresholding on a histogram.

    n_classes=None -> number of classes found automatically.
    n_classes=N    -> Tsai-style: smooth until exactly N peaks remain.
    Returns a dict: thresholds, peaks, smoothed histogram, keep, class means.
    """
    if n_classes is not None and (not isinstance(n_classes, (int, np.integer)) or n_classes < 2):
        raise ValueError("Number of classes must be an integer of at least 2.")
    if not isinstance(max_keep, (int, np.integer)) or max_keep < 1:
        raise ValueError("max_keep must be a positive integer.")
    if not np.isfinite(min_height_frac) or not 0 <= min_height_frac < 1:
        raise ValueError("min_height_frac must be in [0, 1).")

    if drop_spikes:
        h = remove_spikes(h)

    # 1) sweep smoothing strength from weak (keep=max_keep) to strong (keep=1)
    trace = []
    for keep in range(max_keep, 0, -1):
        hs = dft_lowpass(h, keep)
        trace.append((keep, hs, find_peaks(hs, min_height_frac)))

    # 2) choose the smoothing level
    target = pick_peak_count(trace) if n_classes is None else n_classes
    exact = [t for t in trace if len(t[2]) == target]
    if exact:
        keep, hs, peaks = exact[0]
    else:
        more = [t for t in trace if len(t[2]) > target]
        keep, hs, peaks = more[-1] if more else trace[0]
        if len(peaks) > target:
            peaks = sorted(sorted(peaks, key=lambda p: hs[p])[::-1][:target])

    # 3) valleys between peaks = thresholds
    thresholds = find_valleys(hs, peaks)

    # 4) too few peaks? add maximum-curvature points (Tsai Sec. 3)
    if n_classes is not None and len(peaks) < n_classes:
        thresholds += max_curvature_points(hs, peaks, n_classes - len(peaks))
    thresholds = sorted(set(int(t) for t in thresholds))

    return dict(
        thresholds=thresholds,
        peaks=[int(p) for p in peaks],
        smoothed=hs,
        keep=int(keep),
        means=class_means(h, thresholds),
    )


def class_means(h: np.ndarray, thresholds: list[int]) -> list[float]:
    """Mean gray level of each class, computed from the histogram."""
    edges = [0] + list(thresholds) + [len(h)]
    levels = np.arange(len(h))
    means = []
    for a, b in zip(edges[:-1], edges[1:]):
        w = h[a:b].sum()
        means.append(float((levels[a:b] * h[a:b]).sum() / w) if w > 0 else (a + b) / 2)
    return means


def apply_thresholds(gray: np.ndarray, thresholds: list[int]) -> np.ndarray:
    """Label each pixel with its class index (0..K)."""
    return np.digitize(gray, thresholds)


def labels_to_image(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """Spread class indices over 0..255 so the result is viewable."""
    return (labels * (255 // max(n_classes - 1, 1))).astype(np.uint8)


def means_to_image(labels: np.ndarray, means: list[float]) -> np.ndarray:
    """Paint every pixel with the mean gray level of its class."""
    lut = np.clip(np.rint(means), 0, 255).astype(np.uint8)
    return lut[labels]


# ----------------------------------------------------------------------------
# Multilevel Otsu and uniformity
# ----------------------------------------------------------------------------

def otsu_multilevel(h: np.ndarray, n_classes: int) -> list[int]:
    """Maximise between-class variance exactly. Cost: O(K * L^2) using prefix sums."""
    if not isinstance(n_classes, (int, np.integer)) or n_classes < 2:
        raise ValueError("Number of classes must be an integer of at least 2.")
    if h.sum() <= 0:
        raise ValueError("Histogram is empty.")

    L = len(h)
    p = h / h.sum()
    P = np.concatenate([[0], np.cumsum(p)])                    # cumulative probability
    S = np.concatenate([[0], np.cumsum(np.arange(L) * p)])     # cumulative first moment

    def gain(a, b):                                            # class covers levels [a, b)
        w = P[b] - P[a]
        return 0.0 if w <= 1e-12 else (S[b] - S[a]) ** 2 / w   # w * mu^2

    dp = np.full((n_classes + 1, L + 1), -np.inf)
    dp[0, 0] = 0
    arg = np.zeros((n_classes + 1, L + 1), dtype=int)
    for k in range(1, n_classes + 1):
        for b in range(k, L + 1):
            for a in range(k - 1, b):
                v = dp[k - 1, a] + gain(a, b)
                if v > dp[k, b]:
                    dp[k, b], arg[k, b] = v, a
    th, b = [], L                                              # backtrack the class boundaries
    for k in range(n_classes, 1, -1):
        b = arg[k, b]
        th.append(int(b))
    return sorted(th)


def uniformity(gray: np.ndarray, labels: np.ndarray) -> float:
    """Levine & Nazif uniformity: U = 1 - within-class variance / total variance."""
    g = gray.astype(np.float64)
    total_var = g.var()
    if total_var == 0:
        return 1.0
    within = sum(
        (labels == k).sum() * g[labels == k].var() for k in np.unique(labels)
    ) / g.size
    return float(1 - within / total_var)


# ----------------------------------------------------------------------------
# High-level entry points used by the API
# ----------------------------------------------------------------------------

def segment_spectral(
    image: np.ndarray,
    n_classes: int | None = None,
    max_keep: int = 40,
    min_height_frac: float = 0.005,
    drop_spikes: bool = True,
    output: str = "labels",
) -> tuple[np.ndarray, dict]:
    """Segment an image with spectral thresholding.

    output="labels" spreads class indices over 0..255; output="means" paints each
    pixel with its class mean. Returns (segmented uint8 image, info dict).
    """
    if output not in ("labels", "means"):
        raise ValueError("Output must be 'labels' or 'means'.")

    gray = prepare_gray_uint8(image)
    h = histogram(gray)
    res = spectral_threshold(h, n_classes, max_keep, min_height_frac, drop_spikes)

    thresholds = res["thresholds"]
    K = len(thresholds) + 1
    labels = apply_thresholds(gray, thresholds)
    segmented = labels_to_image(labels, K) if output == "labels" else means_to_image(labels, res["means"])

    info = dict(
        n_classes=K,
        thresholds=thresholds,
        peaks=res["peaks"],
        means=res["means"],
        keep=res["keep"],
        uniformity=uniformity(gray, labels),
    )
    return segmented, info


def segment_otsu(
    image: np.ndarray,
    n_classes: int = 3,
    output: str = "labels",
) -> tuple[np.ndarray, dict]:
    """Segment an image with exact multilevel Otsu thresholding."""
    if output not in ("labels", "means"):
        raise ValueError("Output must be 'labels' or 'means'.")

    gray = prepare_gray_uint8(image)
    h = histogram(gray)
    thresholds = otsu_multilevel(h, n_classes)
    labels = apply_thresholds(gray, thresholds)
    means = class_means(h, thresholds)
    segmented = (
        labels_to_image(labels, len(thresholds) + 1) if output == "labels"
        else means_to_image(labels, means)
    )
    info = dict(
        n_classes=len(thresholds) + 1,
        thresholds=thresholds,
        means=means,
        uniformity=uniformity(gray, labels),
    )
    return segmented, info


def analyze_spectral(
    image: np.ndarray,
    n_classes: int | None = None,
    max_keep: int = 40,
    min_height_frac: float = 0.005,
    drop_spikes: bool = True,
    compare_otsu: bool = True,
) -> dict:
    """Return everything needed to plot the histogram, peaks and valleys as JSON-ready data."""
    gray = prepare_gray_uint8(image)
    h = histogram(gray)
    res = spectral_threshold(h, n_classes, max_keep, min_height_frac, drop_spikes)
    thresholds = res["thresholds"]
    K = len(thresholds) + 1
    labels = apply_thresholds(gray, thresholds)

    result = dict(
        n_classes=K,
        histogram=[int(v) for v in h],
        smoothed=[float(v) for v in res["smoothed"]],
        keep=res["keep"],
        peaks=res["peaks"],
        thresholds=thresholds,
        means=res["means"],
        uniformity=uniformity(gray, labels),
    )
    if compare_otsu and K >= 2:
        otsu_th = otsu_multilevel(h, K)
        result["otsu"] = dict(
            thresholds=otsu_th,
            means=class_means(h, otsu_th),
            uniformity=uniformity(gray, apply_thresholds(gray, otsu_th)),
        )
    return result
