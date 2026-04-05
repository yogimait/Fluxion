from pathlib import Path

from matplotlib import colors
import numpy as np
from PIL import Image


def _conv2d_reflect(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
	"""Small utility for 2D convolution with reflect padding."""
	kh, kw = kernel.shape
	pad_h = kh // 2
	pad_w = kw // 2
	padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="reflect")

	out = np.zeros_like(image, dtype=np.float32)
	for y in range(image.shape[0]):
		for x in range(image.shape[1]):
			region = padded[y : y + kh, x : x + kw]
			out[y, x] = float(np.sum(region * kernel))

	return out


def load_image(path: Path, size: tuple[int, int], normalize: bool = True) -> np.ndarray:
	"""Load an image from disk, resize to (H, W), and return an RGB array."""
	if not Path(path).exists():
		raise FileNotFoundError(f"Image file not found: {path}")

	image = Image.open(path).convert("RGB")
	image = image.resize((size[1], size[0]), Image.Resampling.BICUBIC)
	image_array = np.asarray(image, dtype=np.float32)

	if normalize:
		image_array /= 255.0

	print(f"[DEBUG] Loaded image: {path}")
	print(f"[DEBUG] Shape: {image_array.shape}")
	print(f"[DEBUG] Min/Max: {image_array.min()} / {image_array.max()}")

	#To resolve the issue of - No consistency check between source & target
	assert image_array.shape == (size[0], size[1], 3), \
    f"Image shape mismatch: got {image_array.shape}"

	return image_array


def image_to_coordinates_and_colors(image_array: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Split image into (N, 2) coordinates and (N, 3) colors."""
	h, w, _ = image_array.shape
	yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

# ✅ NORMALIZE coordinates to [0, 1]
	yy = yy.astype(np.float32) / max(h - 1, 1)
	xx = xx.astype(np.float32) / max(w - 1, 1)

	coordinates = np.stack([yy, xx], axis=-1).reshape(-1, 2).astype(np.float32)
	colors = image_array.reshape(-1, 3).astype(np.float32)

	# ✅ Sanity checks (VERY IMPORTANT)
	assert coordinates.shape[0] == colors.shape[0], \
    	"Mismatch between coordinates and colors"

	assert coordinates.shape[1] == 2, \
    	f"Coordinates shape invalid: {coordinates.shape}"

	assert colors.shape[1] == 3, \
    	f"Colors shape invalid: {colors.shape}"
	return coordinates, colors


def image_to_edge_features(image_array: np.ndarray) -> np.ndarray:
	"""Return normalized Sobel magnitude as a per-pixel structure feature (N, 1)."""
	gray = (
		0.2126 * image_array[..., 0]
		+ 0.7152 * image_array[..., 1]
		+ 0.0722 * image_array[..., 2]
	).astype(np.float32)

	kx = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float32)
	ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)

	gx = _conv2d_reflect(gray, kx)
	gy = _conv2d_reflect(gray, ky)
	mag = np.sqrt(gx * gx + gy * gy, dtype=np.float32)

	max_mag = float(np.max(mag))
	if max_mag > 0:
		mag /= max_mag

	return mag.reshape(-1, 1).astype(np.float32)


def target_density_from_image(image_array: np.ndarray, invert: bool = False) -> np.ndarray:
	"""Create a normalized target mass distribution from an RGB image."""
	h, w, _ = image_array.shape
	luminance = (
		0.2126 * image_array[..., 0]
		+ 0.7152 * image_array[..., 1]
		+ 0.0722 * image_array[..., 2]
	)
	edges = image_to_edge_features(image_array).reshape(h, w)
	density = 0.8 * edges + 0.2 * luminance
	if invert:
		density = 1.0 - density
	density = np.clip(density, 1e-6, None).astype(np.float32)
	density /= density.sum()
	return density


def sample_target_coordinates(
	density: np.ndarray,
	num_points: int,
	rng: np.random.Generator,
) -> np.ndarray:
	"""Sample target coordinates from a density map to encode target structure."""
	h, w = density.shape
	flat_prob = density.reshape(-1)
	sampled_indices = rng.choice(flat_prob.size, size=num_points, replace=True, p=flat_prob)

	ys = sampled_indices // w
	xs = sampled_indices % w
	sampled = np.stack([ys, xs], axis=-1).astype(np.float32)
	return sampled


def sample_features_at_coordinates(feature_map: np.ndarray, coords: np.ndarray) -> np.ndarray:
	"""Nearest-neighbor sample of a feature map at (y, x) coordinates."""
	h, w = feature_map.shape[:2]
	rounded = np.rint(coords).astype(np.int32)
	rounded[:, 0] = np.clip(rounded[:, 0], 0, h - 1)
	rounded[:, 1] = np.clip(rounded[:, 1], 0, w - 1)

	sampled = feature_map[rounded[:, 0], rounded[:, 1]]
	if sampled.ndim == 1:
		return sampled.reshape(-1, 1).astype(np.float32)
	return sampled.astype(np.float32)
