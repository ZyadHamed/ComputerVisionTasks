# Computer Vision Segmentation Workspace

An image-segmentation application with a FastAPI/Python backend and an Angular frontend. It provides binary thresholding, spectral histogram thresholding, K-Means, region growing, agglomerative clustering, Mean Shift, and dendrogram visualization.

The frontend is a processing workspace where the user selects a source image, configures a method, runs it through the API, compares the original and result side by side, and downloads the resulting PNG.

## Application screenshots

### Binary thresholding

![Binary thresholding workspace](<Images/ostu.png>)

The thresholding result supports Otsu or iterative threshold calculation. Processing can be global or local, and the binary mask can optionally be inverted.

### Spectral thresholding

![Spectral thresholding workspace](<Images/spectral_thresholding.png>)

Spectral thresholding smooths the grayscale histogram, identifies peaks and valleys, separates multiple intensity classes, and reports class counts and uniformity.

### K-Means

![K-Means workspace](<Images/kmeans.png>)

K-Means accepts RGB or HSV features and replaces each pixel with the mean color of its assigned cluster. The result can be displayed as mean colors, cluster colors, or cluster labels.

### Region growing

![Region growing workspace](<Images/Region growing.png>)

Region growing starts from a manually selected seed. The implementation compares connected pixels against the normalized intensity of the seed and grows the region using 4-neighbor or 8-neighbor connectivity.

### Agglomerative clustering

![Agglomerative clustering workspace](<Images/agglomerative.png>)

Agglomerative clustering begins with individual pixels and repeatedly merges the closest clusters until the requested cluster count remains.

### Agglomerative dendrogram

![Agglomerative dendrogram](<Images/Dendogram.jpeg>)

The dendrogram view shows the complete merge history and exposes every merge as JSON. Processing is limited to 32 x 32 pixels by default, while the source image is preserved at its original resolution.

### Mean Shift

![Mean Shift workspace](<Images/mean shift.png>)

Mean Shift finds dense modes in combined spatial and color space. It does not require a predefined cluster count and discovers modes from the image data.

## Segmentation methods

### 1. Binary thresholding

Binary thresholding converts a grayscale image into foreground and background.

- **Otsu thresholding** computes a threshold that maximizes between-class variance in the image histogram.
- **Iterative thresholding** initializes from the histogram mean and repeatedly separates the two class means until convergence.
- **Global mode** calculates one threshold for the complete image.
- **Local mode** calculates thresholds over windows. The window size, step, smoothing, and minimum standard deviation control local processing.
- **Ignore black pixels** excludes black pixels from histogram calculation.
- **Invert binary mask** reverses foreground and background.

The implementation is in [ThresholdingService.py](<Backend/Services/ThresholdingService.py>).

### 2. Spectral thresholding

Spectral thresholding is a multi-level histogram method rather than a fixed two-class threshold.

1. Convert the image to grayscale.
2. Build a 256-bin histogram.
3. Smooth the histogram with DFT low-pass filtering.
4. Detect significant histogram peaks.
5. Find valleys between neighboring peaks.
6. Treat each valley as a threshold.
7. Assign each pixel to the class containing its intensity.

The class count can be supplied explicitly or detected automatically from stable peak counts across smoothing levels. The API also calculates cluster means and Levine-Nazif uniformity. The histogram, smoothed histogram, peaks, thresholds, means, and uniformity are available for analysis.

The implementation is in [SpectralThresholdingService.py](<Backend/Services/SpectralThresholdingService.py>).

### 3. K-Means

K-Means partitions pixels into a selected number of clusters.

- **RGB mode** uses normalized red, green, and blue values as the feature vector.
- **HSV mode** uses saturation-weighted circular hue and normalized value. This prevents red hues on opposite sides of a hue wheel from being compared as distant colors.
- Initial centroids are selected with K-Means++.
- Pixels are assigned to the nearest centroid using Euclidean distance.
- Centroids are recalculated as cluster means.
- Empty clusters are reseeded so every requested cluster remains valid.

For HSV clustering, the displayed cluster color is the mean of the original RGB pixels belonging to that cluster.

The implementation is in [KMeansService.py](<Backend/Services/KMeansService.py>).

### 4. Region growing

Region growing uses a seed-relative flood-fill approach:

1. Convert the image to grayscale.
2. Optionally apply Gaussian smoothing.
3. Normalize intensities to the range [0, 1].
4. Add the selected seed coordinate to the region.
5. Inspect neighboring pixels.
6. Add a pixel when its intensity difference from the seed is no greater than the similarity threshold.
7. Repeat until no neighboring pixels satisfy the threshold.

The seed can be entered numerically or selected by clicking the source image. The implementation supports 4-neighbor or 8-neighbor connectivity.

The implementation is in [RegionGrowingService.py](<Backend/Services/RegionGrowingService.py>).

### 5. Agglomerative clustering

Agglomerative clustering is a bottom-up hierarchical method. It starts with every pixel as an individual cluster and merges the pair with the smallest selected distance until the requested number of clusters remains.

Supported distance metrics:

- **Euclidean distance**
- **Cosine distance**

Supported linkage methods:

- **Single:** distance between the nearest pair of points
- **Complete:** distance between the farthest pair of points
- **Mean:** mean pairwise distance
- **Centroid:** distance between cluster centroids
- **Ward:** increase in within-cluster sum-of-squared error

Ward linkage requires Euclidean distance. The implementation includes merge-history generation and dendrogram rendering. Agglomerative processing is limited to 4,096 pixels.

The implementation is in [AgglomerativeAndMeanShiftService.py](<Backend/Services/AgglomerativeAndMeanShiftService.py>).

### 6. Mean Shift

Mean Shift searches for density modes instead of requiring a fixed number of clusters.

Each pixel is represented by:

- X and Y spatial coordinates
- Red, green, and blue values for RGB images
- An intensity value for grayscale images

For each pixel, the implementation finds neighbors inside the spatial and range bandwidths, moves the point toward the mean of those neighbors, and repeats until convergence or the maximum iteration count is reached. Similar final modes are then merged using a normalized mode merge fraction.

Key parameters:

- **Spatial bandwidth:** permitted distance from a point in image coordinates
- **Range bandwidth:** permitted distance in color/intensity space
- **Tolerance:** required spatial and range convergence threshold
- **Maximum iterations:** maximum shifts for each point
- **Mode merge fraction:** similarity required to combine discovered modes

Mean Shift supports at most 65,536 processing pixels.

The implementation is in [AgglomerativeAndMeanShiftService.py](<Backend/Services/AgglomerativeAndMeanShiftService.py>).

## System architecture

```text
Angular frontend
  -> FastAPI HTTP API
  -> Segmentation services
  -> OpenCV / NumPy / SciPy processing
  -> PNG or JSON response
  -> Angular processing workspace
```



## Project structure

```text
Task 4/
|-- Backend/
|   |-- main.py
|   |-- Services/
|   |   |-- ThresholdingService.py
|   |   |-- SpectralThresholdingService.py
|   |   |-- KMeansService.py
|   |   |-- RegionGrowingService.py
|   |   |-- AgglomerativeAndMeanShiftService.py
|   |   |-- UtilitiesService.py
|   |   `-- LatestImageService.py
|   `-- storage/
|       `-- latest_image.png
|-- Frontend/
|   `-- src/app/
|       |-- segmentation-workspace.component.*
|       |-- method-controls.component.*
|       |-- image-panel.component.*
|       |-- analysis-panel.component.*
|       `-- segmentation-api.service.ts
|-- Images/
|-- Sample Images/
`-- README.md
```