import numpy as np


def reconstruct_image_from_transport(
	transport_plan: np.ndarray,
	source_colors: np.ndarray,
	image_shape: tuple[int, int],
) -> np.ndarray:
	"""Mass-preserving gather render: each target pixel pulls color from all sources."""
	h, w = image_shape
	n = h * w
	if transport_plan.shape[1] != n:
		raise ValueError(
			"transport_plan target dimension must equal H*W for gather reconstruction"
		)

	column_mass = np.sum(transport_plan, axis=0, keepdims=True)
	column_mass = np.clip(column_mass, 1e-12, None)
	target_colors = (transport_plan.T @ source_colors) / column_mass.T

	image = target_colors.reshape(h, w, 3).astype(np.float32)
	return np.clip(image, 0.0, 1.0)


def scatter_colors_to_image(
	colors: np.ndarray,
	positions: np.ndarray,
	image_shape: tuple[int, int],
	priorities: np.ndarray | None = None,
) -> np.ndarray:
	"""Render with one-pixel identity preservation and collision-aware assignment."""
	h, w = image_shape
	output = np.zeros((h, w, 3), dtype=np.float32)
	occupied = np.zeros((h, w), dtype=bool)

	if priorities is None:
		priorities = np.ones(colors.shape[0], dtype=np.float32)
	else:
		priorities = priorities.astype(np.float32)

	rounded = np.rint(positions).astype(np.int32)
	rounded[:, 0] = np.clip(rounded[:, 0], 0, h - 1)
	rounded[:, 1] = np.clip(rounded[:, 1], 0, w - 1)

	order = np.argsort(-priorities)

	def nearest_free(preferred_y: int, preferred_x: int) -> tuple[int, int] | None:
		if not occupied[preferred_y, preferred_x]:
			return preferred_y, preferred_x

		max_radius = max(h, w)
		for radius in range(1, max_radius + 1):
			y0 = max(0, preferred_y - radius)
			y1 = min(h - 1, preferred_y + radius)
			x0 = max(0, preferred_x - radius)
			x1 = min(w - 1, preferred_x + radius)

			best: tuple[int, int] | None = None
			best_dist = np.inf

			for y in range(y0, y1 + 1):
				for x in range(x0, x1 + 1):
					if occupied[y, x]:
						continue
					d2 = float((y - preferred_y) ** 2 + (x - preferred_x) ** 2)
					if d2 < best_dist:
						best_dist = d2
						best = (y, x)

			if best is not None:
				return best

		return None

	for idx in order:
		y, x = int(rounded[idx, 0]), int(rounded[idx, 1])
		slot = nearest_free(y, x)
		if slot is None:
			continue

		sy, sx = slot
		output[sy, sx] = colors[idx]
		occupied[sy, sx] = True

	return np.clip(output, 0.0, 1.0)
