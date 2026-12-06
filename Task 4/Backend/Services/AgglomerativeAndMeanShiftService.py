
from dataclasses import dataclass, field
from io import BytesIO
from threading import Lock

import numpy as np

# Conservative per-image limits for the original algorithms.
MAX_AGGLOMERATIVE_PIXELS = 64 * 64
MAX_MEAN_SHIFT_PIXELS = 256 * 256
_DENDROGRAM_LOCK = Lock()


def _validate_image(image: np.ndarray):
    if not (image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 3)):
        raise ValueError("Expected a grayscale or RGB image")
    if image.size == 0:
        raise ValueError("Image is empty")
    if not np.isfinite(image).all():
        raise ValueError("Image must contain finite pixel values")


def _validate_agglomerative(image: np.ndarray, metric: str, linkage: str):
    _validate_image(image)
    if image.shape[0] * image.shape[1] > MAX_AGGLOMERATIVE_PIXELS:
        raise ValueError(
            f"Agglomerative clustering supports at most {MAX_AGGLOMERATIVE_PIXELS} "
            "pixels with this implementation. Resize the image first."
        )
    if metric not in ("euclidean", "cosine_similarity"):
        raise ValueError(f"Unsupported metric: {metric}")
    if linkage not in ("single", "complete", "mean", "centroid", "ward"):
        raise ValueError(f"Unsupported linkage: {linkage}")
    if linkage == "ward" and metric != "euclidean":
        raise ValueError("Ward requires Euclidean distance")


def GetDistanceScore(point1: np.ndarray, point2: np.ndarray, metric: str):
  point1 = np.asarray(point1, dtype=np.float32)
  point2 = np.asarray(point2, dtype=np.float32)

  if metric == 'cosine_similarity':
    norm1 = np.linalg.norm(point1, axis=-1)
    norm2 = np.linalg.norm(point2, axis=-1)
    dot = np.sum(point1 * point2, axis=-1)
    denominator = norm1 * norm2
    similarity = np.divide(
        dot,
        denominator,
        out=np.zeros_like(dot),
        where=denominator != 0
    )

    # Handle zero vectors for both scalar and broadcasted comparisons.
    return np.where(
        (norm1 == 0) & (norm2 == 0),
        0.0,
        1 - np.clip(similarity, -1, 1)
    )

  elif metric == 'euclidean':
      return np.sqrt(np.sum(np.square(point1 - point2), axis=-1))

  else:
      raise ValueError(f"Unsupported metric: {metric}")


def GetLinkageDistance(group1: np.ndarray, group2: np.ndarray, metric: str, linkage: str):

  group1 = np.asarray(group1, dtype=np.float32)
  group2 = np.asarray(group2, dtype=np.float32)

  # Handle grayscale pixels
  if group1.ndim == 1:
    group1 = group1[:, None]

  if group2.ndim == 1:
    group2 = group2[:, None]

  if linkage in ['single', 'complete', 'mean']:
    distances = GetDistanceScore(group1[:, None], group2, metric)

    if linkage == 'single':
      return np.min(distances)

    elif linkage == 'complete':
      return np.max(distances)

    elif linkage == 'mean':
      return np.mean(distances)

  elif linkage == 'centroid':
    return GetDistanceScore(
        np.mean(group1, axis=0),
        np.mean(group2, axis=0),
        metric
    )

  elif linkage == 'ward':
    if metric != 'euclidean':
      raise ValueError('Ward requires Euclidean distance')
    n1 = len(group1)
    n2 = len(group2)

    centroid1 = np.mean(group1, axis=0)
    centroid2 = np.mean(group2, axis=0)

    distance = GetDistanceScore(centroid1, centroid2, 'euclidean')

    return (n1 * n2 / (n1 + n2)) * distance ** 2

  else:
    raise ValueError(f"Unsupported linkage: {linkage}")


@dataclass
class ImageCluster:
  items: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))

def GetInitialDistanceMatrix(clusters: list[ImageCluster], metric: str, linkage: str):
  features = np.concatenate([cluster.items[:, 2:] for cluster in clusters], axis=0)
  distance_matrix = GetDistanceScore(
      features[:, None],
      features,
      metric)

  if linkage == 'ward':
    if metric != 'euclidean':
      raise ValueError('Ward requires Euclidean distance')
    distance_matrix = 0.5 * distance_matrix ** 2

  np.fill_diagonal(distance_matrix, np.inf)
  return distance_matrix

def InitializeClusters(image: np.ndarray):
  height, width = image.shape[:2]
  y, x = np.indices((height, width))
  features = image.reshape(height * width, -1)
  points = np.column_stack((
      x.flatten(),
      y.flatten(),
      features
  )).astype(np.float32)

  clusters = [ImageCluster(items=point[None, :]) for point in points]
  return clusters


def FindClosestClusters(distanceMatrix: np.ndarray):
  min_index = np.argmin(distanceMatrix)
  cluster1_index, cluster2_index = np.unravel_index(min_index, distanceMatrix.shape)
  return cluster1_index, cluster2_index

def MergeClusters(clusters: list[ImageCluster], index1: int, index2: int):
  clusters[index1].items = np.concatenate((clusters[index1].items, clusters[index2].items))
  clusters.pop(index2)
  return clusters


def UpdateDistanceMatrix(distanceMatrix: np.ndarray, clusters: list[ImageCluster],
                        index1: int, index2: int, metric: str, linkage: str):

  n1 = len(clusters[index1].items)
  n2 = len(clusters[index2].items)

  # Get all cluster indices except the two being merged
  indices = np.arange(len(clusters))
  others = indices[(indices != index1) & (indices != index2)]

  # If only two clusters remain
  if len(others) == 0:
      return np.full((1, 1), np.inf, dtype=distanceMatrix.dtype)

  # Retrieve previously calculated distances
  d1 = distanceMatrix[index1, others]
  d2 = distanceMatrix[index2, others]

  if linkage == 'single':
      distances = np.minimum(d1, d2)

  elif linkage == 'complete':
      distances = np.maximum(d1, d2)

  elif linkage == 'mean':
      distances = (n1 * d1 + n2 * d2) / (n1 + n2)

  elif linkage == 'centroid':
      centroid1 = np.mean(clusters[index1].items[:, 2:], axis=0)
      centroid2 = np.mean(clusters[index2].items[:, 2:], axis=0)

      # Calculate the centroid of the merged cluster
      centroid = (n1 * centroid1 + n2 * centroid2) / (n1 + n2)

      # Calculate the centroids of the remaining clusters
      other_centroids = np.stack([
          np.mean(clusters[i].items[:, 2:], axis=0)
          for i in others
      ])

      distances = GetDistanceScore(centroid, other_centroids, metric)

  elif linkage == 'ward':
      if metric != 'euclidean':
          raise ValueError("Ward requires Euclidean distance")

      sizes = np.array([len(clusters[i].items) for i in others])
      d12 = distanceMatrix[index1, index2]

      distances = (
          (n1 + sizes) * d1 +
          (n2 + sizes) * d2 -
          sizes * d12
      ) / (n1 + n2 + sizes)

      # Prevent negative values due to floating-point errors
      distances = np.maximum(distances, 0)

  else:
      raise ValueError(f"Unsupported linkage: {linkage}")

  # Update the entire row and column simultaneously
  distanceMatrix[index1, others] = distances
  distanceMatrix[others, index1] = distances

  # Remove the second cluster's row and column in one operation
  remaining = indices[indices != index2]
  distanceMatrix = distanceMatrix[np.ix_(remaining, remaining)]

  return distanceMatrix


def AgglomerativeClustering(image: np.ndarray, metric: str, linkage: str, num_clusters: int):
  _validate_agglomerative(image, metric, linkage)
  if not 1 <= num_clusters <= image.shape[0] * image.shape[1]:
    raise ValueError("num_clusters must be between 1 and the number of pixels")
  clusters = InitializeClusters(image)
  if len(clusters) == num_clusters:
    return clusters
  distance_matrix = GetInitialDistanceMatrix(clusters, metric, linkage)
  while len(clusters) > num_clusters:
    closest_cluster_1_index, closest_cluster_2_index = FindClosestClusters(distance_matrix)
    distance_matrix = UpdateDistanceMatrix(distance_matrix, clusters, closest_cluster_1_index, closest_cluster_2_index, metric, linkage)
    clusters = MergeClusters(clusters, closest_cluster_1_index, closest_cluster_2_index)
  return clusters


def GenerateDendrogram(image: np.ndarray, metric: str, linkage: str):
    _validate_agglomerative(image, metric, linkage)
    if image.shape[0] * image.shape[1] < 2:
        raise ValueError("A dendrogram requires at least two pixels")
    clusters = InitializeClusters(image)
    distance_matrix = GetInitialDistanceMatrix(clusters, metric, linkage)
    n = len(clusters)

    # Persistent cluster IDs
    cluster_ids = list(range(n))

    # Record all merging operations
    merge_history = np.zeros((n - 1, 4), dtype=np.float64)

    step = 0

    while len(clusters) > 1:

        index1, index2 = FindClosestClusters(distance_matrix)

        # Record the merging operation
        merge_history[step] = [
            cluster_ids[index1],
            cluster_ids[index2],
            distance_matrix[index1, index2],
            len(clusters[index1].items) + len(clusters[index2].items)
        ]

        # Existing clustering functions
        distance_matrix = UpdateDistanceMatrix(
            distance_matrix, clusters,
            index1, index2, metric, linkage
        )

        clusters = MergeClusters(clusters, index1, index2)

        # Assign a unique ID to the newly formed cluster
        cluster_ids[index1] = n + step
        cluster_ids.pop(index2)

        step += 1

    return merge_history


def ReconstructImage(clusters: list[ImageCluster], image_shape: tuple):
  segmented_image = np.zeros(image_shape, dtype=np.float32)
  for cluster in clusters:
    mean_color = np.mean(cluster.items[:, 2:], axis=0)

    x = cluster.items[:, 0].astype(int)
    y = cluster.items[:, 1].astype(int)

    if len(image_shape) == 2:
        segmented_image[y, x] = mean_color[0]
    else:
        segmented_image[y, x] = mean_color

  return segmented_image


def InitializePoints(image: np.ndarray):
    height, width = image.shape[:2]
    y, x = np.indices((height, width))

    features = image.reshape(height * width, -1)

    points = np.column_stack((
        x.flatten(),
        y.flatten(),
        features
    )).astype(np.float32)

    return points


def GetNeighbors(point_grid: np.ndarray, center: np.ndarray,
                 spatial_bandwidth: float, range_bandwidth: float):

    height, width = point_grid.shape[:2]

    # Determine the boundaries of the search window
    x_min = max(0, int(np.ceil(center[0] - spatial_bandwidth)))
    x_max = min(width, int(np.floor(center[0] + spatial_bandwidth)) + 1)

    y_min = max(0, int(np.ceil(center[1] - spatial_bandwidth)))
    y_max = min(height, int(np.floor(center[1] + spatial_bandwidth)) + 1)

    # Extract candidate points inside the window
    candidates = point_grid[y_min:y_max, x_min:x_max]
    candidates = candidates.reshape(-1, point_grid.shape[-1])

    # Calculate spatial distances
    spatial_distances = GetDistanceScore(
        candidates[:, :2],
        center[:2],
        'euclidean'
    )

    # Calculate color distances
    range_distances = GetDistanceScore(
        candidates[:, 2:],
        center[2:],
        'euclidean'
    )

    # Both conditions must be satisfied
    mask = (
        (spatial_distances <= spatial_bandwidth) &
        (range_distances <= range_bandwidth)
    )

    return candidates[mask]


def CalculateMeanShift(center: np.ndarray, neighbors: np.ndarray):
    mean = np.mean(neighbors, axis=0)
    return mean - center


def ShiftPoint(point_grid: np.ndarray, point: np.ndarray,
               spatial_bandwidth: float, range_bandwidth: float,
               tolerance: float = 0.01, max_iterations: int = 30):

    center = point.copy()

    for _ in range(max_iterations):
        neighbors = GetNeighbors(
            point_grid,
            center,
            spatial_bandwidth,
            range_bandwidth
        )

        if len(neighbors) == 0:
            break

        shift = CalculateMeanShift(center, neighbors)

        # Move the center
        center = center + shift

        # Measure normalized spatial and color shifts
        spatial_shift = np.linalg.norm(shift[:2]) / spatial_bandwidth
        range_shift = np.linalg.norm(shift[2:]) / range_bandwidth

        # Check convergence
        if spatial_shift <= tolerance and range_shift <= tolerance:
            break

    return center


def AssignClusters(points: np.ndarray, modes: np.ndarray,
                   spatial_bandwidth: float, range_bandwidth: float,
                   merge_fraction: float = 0.5):

    centers = np.empty_like(modes)
    groups = []

    for i, mode in enumerate(modes):

        num_clusters = len(groups)

        if num_clusters > 0:

            spatial_distances = GetDistanceScore(
                centers[:num_clusters, :2],
                mode[:2],
                'euclidean'
            ) / spatial_bandwidth

            range_distances = GetDistanceScore(
                centers[:num_clusters, 2:],
                mode[2:],
                'euclidean'
            ) / range_bandwidth

            # Both normalized distances must satisfy the threshold
            distances = np.maximum(
                spatial_distances,
                range_distances
            )

            closest_index = np.argmin(distances)

            if distances[closest_index] <= merge_fraction:
                groups[closest_index].append(i)
                continue

        # No sufficiently close cluster was found
        centers[num_clusters] = mode
        groups.append([i])

    # Construct clusters using the ORIGINAL pixel values
    clusters = [
        ImageCluster(items=points[group])
        for group in groups
    ]

    return clusters


def MeanShiftClustering(image: np.ndarray,
                        spatial_bandwidth: float,
                        range_bandwidth: float,
                        tolerance: float = 0.01,
                        max_iterations: int = 30,
                        merge_fraction: float = 0.5):

    _validate_image(image)
    if image.shape[0] * image.shape[1] > MAX_MEAN_SHIFT_PIXELS:
        raise ValueError(f"Mean Shift supports at most {MAX_MEAN_SHIFT_PIXELS} pixels. Resize the image first.")
    if not np.isfinite([spatial_bandwidth, range_bandwidth, tolerance, merge_fraction]).all():
        raise ValueError("Mean Shift parameters must be finite")
    if spatial_bandwidth <= 0 or range_bandwidth <= 0:
        raise ValueError("Bandwidths must be positive")

    if tolerance <= 0 or max_iterations < 1 or merge_fraction <= 0:
        raise ValueError("Invalid convergence or merging parameters")

    height, width = image.shape[:2]

    points = InitializePoints(image)

    # Reshape points to preserve their spatial organization
    point_grid = points.reshape(height, width, -1)

    # Store the final mode of each pixel
    modes = np.empty_like(points)

    for i, point in enumerate(points):

        modes[i] = ShiftPoint(
            point_grid,
            point,
            spatial_bandwidth,
            range_bandwidth,
            tolerance,
            max_iterations
        )

    clusters = AssignClusters(
        points,
        modes,
        spatial_bandwidth,
        range_bandwidth,
        merge_fraction
    )

    return clusters


def GenerateLabelMap(clusters: list[ImageCluster], image_shape: tuple) -> np.ndarray:
    """Assign each original pixel its cluster ID, in image [y, x] order."""
    labels = np.full(image_shape[:2], -1, dtype=np.int32)
    for cluster_id, cluster in enumerate(clusters):
        x = cluster.items[:, 0].astype(np.intp)
        y = cluster.items[:, 1].astype(np.intp)
        labels[y, x] = cluster_id
    return labels


def BuildClusterResult(clusters: list[ImageCluster], image_shape: tuple) -> dict:
    """Return actual membership and display metadata without encoding a PNG."""
    height, width = image_shape[:2]
    labels = GenerateLabelMap(clusters, image_shape)
    if np.any(labels < 0):
        raise ValueError("Some pixels have not been assigned to a cluster")

    stats = []
    for cluster_id, cluster in enumerate(clusters):
        items = cluster.items
        # Match process_image: clip to 8-bit values and truncate fractions.
        mean_color = np.clip(np.mean(items[:, 2:], axis=0), 0, 255).astype(np.uint8)
        if len(mean_color) == 1:
            mean_color = np.repeat(mean_color, 3)

        # Place text at a real cluster pixel, nearest its spatial centroid.
        # A centroid itself may be outside a non-convex/disconnected region.
        coordinates = items[:, :2]
        center = np.mean(coordinates, axis=0)
        anchor = coordinates[np.argmin(np.sum((coordinates - center) ** 2, axis=1))]
        count = len(items)
        stats.append({
            "id": cluster_id,
            "pixel_count": count,
            "mean_color": mean_color.tolist(),
            "anchor": {"x": int(anchor[0]), "y": int(anchor[1])},
        })

    return {
        "width": int(width),
        "height": int(height),
        "cluster_count": len(clusters),
        # Row-major: index = y * width + x.
        "labels": labels.ravel().tolist(),
        "clusters": stats,
    }


def segment_agglomerative(image: np.ndarray, metric: str = "euclidean",
                          linkage: str = "mean", num_clusters: int = 3,
                          output: str = "png"):
    """Return (image, count) by default, or membership metadata for JSON."""
    if output not in ("png", "json"):
        raise ValueError("Unsupported output format")
    clusters = AgglomerativeClustering(image, metric, linkage, num_clusters)
    if output == "json":
        return BuildClusterResult(clusters, image.shape)
    return ReconstructImage(clusters, image.shape), len(clusters)


def segment_mean_shift(image: np.ndarray, spatial_bandwidth: float = 5,
                       range_bandwidth: float = 20, tolerance: float = 0.01,
                       max_iterations: int = 30, merge_fraction: float = 0.5,
                       output: str = "png"):
    """Return (image, count) by default, or membership metadata for JSON."""
    if output not in ("png", "json"):
        raise ValueError("Unsupported output format")
    clusters = MeanShiftClustering(
        image, spatial_bandwidth, range_bandwidth,
        tolerance, max_iterations, merge_fraction
    )
    if output == "json":
        return BuildClusterResult(clusters, image.shape)
    return ReconstructImage(clusters, image.shape), len(clusters)


def render_dendrogram(merge_history: np.ndarray, linkage: str = "mean",
                      max_leaves: int = 30) -> bytes:
    """Render a recorded hierarchy to PNG without opening a GUI window."""
    from scipy.cluster.hierarchy import dendrogram
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    if max_leaves < 1:
        raise ValueError("max_leaves must be positive")

    # Matplotlib is not generally thread-safe.
    with _DENDROGRAM_LOCK:
        figure = Figure(figsize=(15, 7))
        canvas = FigureCanvasAgg(figure)
        ax = figure.add_subplot(111)
        dendrogram(merge_history, truncate_mode="lastp", p=max_leaves, ax=ax)
        ax.set_title(f"Agglomerative Clustering - {linkage} linkage")
        ax.set_xlabel("Clusters")
        ax.set_ylabel("Increase in SSE" if linkage == "ward" else "Linkage distance")
        figure.tight_layout()
        with BytesIO() as buffer:
            canvas.print_png(buffer)
            return buffer.getvalue()
