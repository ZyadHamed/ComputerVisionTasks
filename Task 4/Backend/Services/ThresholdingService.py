import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------
def normalized_histogram(gray: np.ndarray, ignore_black: bool = False) -> np.ndarray:
    """256-bin histogram normalized to sum to 1."""
    pixels = gray.ravel()
    if ignore_black:
        pixels = pixels[pixels > 0]
    if pixels.size == 0:
        raise ValueError("Image has no pixels to threshold (all black?).")
    counts = np.bincount(pixels, minlength=256).astype(np.float64)
    return counts / counts.sum()


# ---------------------------------------------------------------------------
# Iterative (optimal) threshold
# ---------------------------------------------------------------------------
def iterative_threshold(hist: np.ndarray, tol: float = 0.5, max_iter: int = 100):
    levels = np.arange(256)
    T = float(np.sum(levels * hist))

    iterations = 0
    for i in range(max_iter):
        iterations = i + 1
        t = int(round(T))

        p_low, l_low = hist[:t + 1], levels[:t + 1]
        p_high, l_high = hist[t + 1:], levels[t + 1:]

        if p_low.sum() == 0 or p_high.sum() == 0:
            break

        mean_low = np.sum(l_low * p_low) / p_low.sum()
        mean_high = np.sum(l_high * p_high) / p_high.sum()
        T_new = (mean_low + mean_high) / 2

        if abs(T_new - T) < tol:
            T = T_new
            break
        T = T_new

    return float(T), iterations


# ---------------------------------------------------------------------------
# Otsu (vectorized: same math as your loop, ~100x faster, matters for local)
# ---------------------------------------------------------------------------
def otsu_threshold(hist: np.ndarray):
    levels = np.arange(256)
    w1 = np.cumsum(hist)                     # class 1 weight for every T
    w2 = 1.0 - w1                            # class 2 weight
    cum_mean = np.cumsum(levels * hist)
    total_mean = cum_mean[-1]

    valid = (w1 > 1e-12) & (w2 > 1e-12)      # skip empty classes
    sigma_b = np.zeros(256)
    mu1 = cum_mean[valid] / w1[valid]
    mu2 = (total_mean - cum_mean[valid]) / w2[valid]
    sigma_b[valid] = w1[valid] * w2[valid] * (mu1 - mu2) ** 2

    return int(np.argmax(sigma_b)), sigma_b


# ---------------------------------------------------------------------------
# Same interface for both methods: histogram in, single T out
# ---------------------------------------------------------------------------
def get_T_iterative(hist):
    return iterative_threshold(hist)[0]


def get_T_otsu(hist):
    return otsu_threshold(hist)[0]


_METHODS = {"iterative": get_T_iterative, "otsu": get_T_otsu}


# ---------------------------------------------------------------------------
# Apply T (works with a scalar T or a per-pixel T map)
# ---------------------------------------------------------------------------
def apply_threshold(gray: np.ndarray, T, invert: bool = False) -> np.ndarray:
    mask = gray <= T if invert else gray > T
    return (mask * 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Local thresholding
# ---------------------------------------------------------------------------
def local_threshold_map(gray, get_T, global_T, win=31, step=8,
                        std_min=0, smooth=False) -> np.ndarray:
    """
    Local thresholding with block-wise windows.
    gray     : 2D uint8 image
    get_T    : function(hist) -> threshold (iterative or Otsu)
    global_T : fallback threshold for flat windows
    win      : window size (odd number)
    step     : block size; each window's T is applied to a step x step block
    std_min  : windows with a std below this are treated as flat
    smooth   : interpolate T between blocks to avoid visible block edges
    Returns a 2D map with one threshold per pixel.
    """
    if win % 2 == 0 or win < 3:
        raise ValueError("window_size must be an odd number >= 3.")
    if step < 1:
        raise ValueError("step must be >= 1.")

    H, W = gray.shape
    pad = win // 2 + step
    padded = np.pad(gray, pad, mode="reflect")

    n_rows = int(np.ceil(H / step))
    n_cols = int(np.ceil(W / step))
    T_grid = np.zeros((n_rows, n_cols), dtype=np.float32)

    for i in range(n_rows):
        for j in range(n_cols):
            top = i * step + step // 2 - win // 2 + pad
            left = j * step + step // 2 - win // 2 + pad
            window = padded[top:top + win, left:left + win]

            if std_min > 0 and window.std() < std_min:
                T_grid[i, j] = global_T
                continue

            hist_w = np.bincount(window.ravel(), minlength=256) / window.size
            T_grid[i, j] = get_T(hist_w)

    if smooth:
        return cv2.resize(T_grid, (W, H), interpolation=cv2.INTER_LINEAR)
    return np.kron(T_grid, np.ones((step, step), dtype=np.float32))[:H, :W]


# ---------------------------------------------------------------------------
# Single entry point used by main.py
# ---------------------------------------------------------------------------
def threshold_image(gray, method="otsu", mode="global", ignore_black=False,
                    invert=False, win=31, step=8, smooth=False, std_min=5):
    """Returns (binary_image, T). T is a float for global, None for local."""
    if method not in _METHODS:
        raise ValueError(f"Unknown method '{method}'.")
    get_T = _METHODS[method]

    hist = normalized_histogram(gray, ignore_black=ignore_black)
    global_T = get_T(hist)

    if mode == "global":
        return apply_threshold(gray, global_T, invert), float(global_T)

    if mode == "local":
        T_map = local_threshold_map(gray, get_T, global_T, win, step,
                                    std_min=std_min, smooth=smooth)
        return apply_threshold(gray, T_map, invert), None
    raise ValueError("mode must be 'global' or 'local'.")