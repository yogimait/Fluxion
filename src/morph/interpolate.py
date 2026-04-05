import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def interpolate_positions(start: np.ndarray, end: np.ndarray, t: float) -> np.ndarray:
	"""Linear interpolation of particle positions."""
	return (1.0 - t) * start + t * end


def _neighbor_lists(current: np.ndarray, radius: float) -> list[list[int]]:
	"""Query local particle neighborhoods for short-range interactions."""
	tree = cKDTree(current)
	return tree.query_ball_point(current, r=float(radius))


def compute_repulsion(
	current: np.ndarray,
	radius: float = 2.0,
	strength: float = 0.5,
	neighbors: list[list[int]] | None = None,
) -> np.ndarray:
	"""Push nearby particles apart to reduce overlap and clumping."""
	n = current.shape[0]
	repulsion = np.zeros_like(current, dtype=np.float32)
	if neighbors is None:
		neighbors = _neighbor_lists(current, radius)

	for i in range(n):
		neighbor_idx = np.asarray(neighbors[i], dtype=np.int32)
		neighbor_idx = neighbor_idx[neighbor_idx != i]
		if neighbor_idx.size == 0:
			continue

		diff = current[i] - current[neighbor_idx]
		dist = np.linalg.norm(diff, axis=1, keepdims=True)
		valid = dist[:, 0] > 0.0
		if not np.any(valid):
			continue

		force = diff[valid] / (dist[valid] + 1e-6)
		repulsion[i] = np.sum(force * float(strength), axis=0)

	return repulsion


def smooth_velocity(
	current: np.ndarray,
	velocity: np.ndarray,
	radius: float = 2.0,
	neighbors: list[list[int]] | None = None,
) -> np.ndarray:
	"""Average local velocities so nearby particles move coherently."""
	n = current.shape[0]
	smoothed = np.zeros_like(velocity, dtype=np.float32)
	if neighbors is None:
		neighbors = _neighbor_lists(current, radius)

	for i in range(n):
		neighbor_idx = np.asarray(neighbors[i], dtype=np.int32)
		if neighbor_idx.size == 0:
			smoothed[i] = velocity[i]
			continue

		smoothed[i] = np.mean(velocity[neighbor_idx], axis=0)

	return smoothed


def scatter_velocity_to_grid(
	current: np.ndarray,
	velocity: np.ndarray,
	image_shape: tuple[int, int],
) -> np.ndarray:
	"""Scatter particle velocities onto a dense (H, W, 2) grid."""
	h, w = image_shape
	velocity_grid = np.zeros((h, w, 2), dtype=np.float32)
	counts = np.zeros((h, w), dtype=np.float32)

	rounded = np.rint(current).astype(np.int32)
	rounded[:, 0] = np.clip(rounded[:, 0], 0, h - 1)
	rounded[:, 1] = np.clip(rounded[:, 1], 0, w - 1)

	rows = rounded[:, 0]
	cols = rounded[:, 1]

	np.add.at(velocity_grid[..., 0], (rows, cols), velocity[:, 0])
	np.add.at(velocity_grid[..., 1], (rows, cols), velocity[:, 1])
	np.add.at(counts, (rows, cols), 1.0)

	velocity_grid /= np.clip(counts[..., None], 1e-6, None)
	return velocity_grid


def smooth_velocity_grid(velocity_grid: np.ndarray, sigma: float = 1.0) -> np.ndarray:
	"""Apply Gaussian smoothing on the velocity grid for fluid-like coherence."""
	smoothed = np.empty_like(velocity_grid, dtype=np.float32)
	smoothed[..., 0] = gaussian_filter(velocity_grid[..., 0], sigma=float(sigma), mode="nearest")
	smoothed[..., 1] = gaussian_filter(velocity_grid[..., 1], sigma=float(sigma), mode="nearest")
	return smoothed


def sample_velocity_from_grid(
	velocity_grid: np.ndarray,
	current: np.ndarray,
	image_shape: tuple[int, int],
) -> np.ndarray:
	"""Nearest-neighbor sample of grid velocity at particle positions."""
	h, w = image_shape
	rounded = np.rint(current).astype(np.int32)
	rounded[:, 0] = np.clip(rounded[:, 0], 0, h - 1)
	rounded[:, 1] = np.clip(rounded[:, 1], 0, w - 1)
	return velocity_grid[rounded[:, 0], rounded[:, 1]].astype(np.float32)


def build_velocity_field(
	current: np.ndarray,
	target: np.ndarray,
	image_shape: tuple[int, int],
	t: float,
	swirl_strength: float,
	damping: float = 0.85,
	enable_repulsion: bool = True,
	enable_grid_smoothing: bool = True,
	grid_smoothing_sigma: float = 0.5,
	velocity_boost: float = 3.0,
) -> np.ndarray:
	"""Compose adaptive attraction, local forces, and grid-smoothed flow."""
	direction = target - current
	base_velocity = direction * 0.3
	late_boost = 1.0 + 1.5 * (t ** 3)
	base_velocity *= late_boost

	h, w = image_shape
	center = np.array([(h - 1) * 0.5, (w - 1) * 0.5], dtype=np.float32)
	rel = current - center[None, :]

	swirl = np.stack([-rel[:, 1], rel[:, 0]], axis=1)
	norm = np.linalg.norm(swirl, axis=1, keepdims=True)
	swirl = swirl / np.clip(norm, 1e-6, None)

	envelope = np.sin(np.pi * t)
	swirl_velocity = swirl_strength * envelope * swirl
	fade = 1.0 - t
	swirl_velocity *= fade
	neighbors = _neighbor_lists(current, radius=2.0)
	if enable_repulsion:
		repulsion_velocity = compute_repulsion(
			current=current,
			radius=2.0,
			strength=0.5,
			neighbors=neighbors,
		)
		repulsion_velocity *= fade
	else:
		repulsion_velocity = np.zeros_like(current, dtype=np.float32)

	velocity = base_velocity + swirl_velocity + repulsion_velocity
	velocity = smooth_velocity(
		current=current,
		velocity=velocity,
		radius=2.0,
		neighbors=neighbors,
	)
	if enable_grid_smoothing:
		velocity_grid = scatter_velocity_to_grid(
			current=current,
			velocity=velocity,
			image_shape=image_shape,
		)
		velocity_grid = smooth_velocity_grid(velocity_grid, sigma=grid_smoothing_sigma)
		velocity = sample_velocity_from_grid(
			velocity_grid=velocity_grid,
			current=current,
			image_shape=image_shape,
		)
	velocity *= float(damping)
	velocity *= float(velocity_boost)

	return velocity


def advect_positions(
	current: np.ndarray,
	velocity: np.ndarray,
	dt: float,
	image_shape: tuple[int, int],
) -> np.ndarray:
	"""Euler advection of particle positions under the velocity field."""
	next_positions = current + dt * velocity

	h, w = image_shape
	next_positions[:, 0] = np.clip(next_positions[:, 0], 0, h - 1)
	next_positions[:, 1] = np.clip(next_positions[:, 1], 0, w - 1)
	return next_positions
