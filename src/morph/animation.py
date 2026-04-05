import numpy as np

from morph.interpolate import advect_positions, build_velocity_field
from morph.rearrange import scatter_colors_to_image


def generate_animation_frames(
	colors: np.ndarray,
	source_positions: np.ndarray,
	target_positions: np.ndarray,
	image_shape: tuple[int, int],
	num_frames: int,
	advection_substeps: int,
	swirl_strength: float,
	priorities: np.ndarray | None = None,
	enable_repulsion: bool = True,
	enable_grid_smoothing: bool = True,
	debug_final_distance: bool = False,
	final_hold_frames: int = 0,
) -> list[np.ndarray]:
	"""Generate a smooth motion sequence from source to mapped target coordinates."""
	if num_frames < 2:
		raise ValueError("num_frames must be >= 2")

	frames: list[np.ndarray] = []
	current = source_positions.copy().astype(np.float32)
	prev_velocity = np.zeros_like(current, dtype=np.float32)
	substeps = max(advection_substeps, 1)
	dt = 1.0 / float(num_frames * substeps)

	frames.append(scatter_colors_to_image(colors, current, image_shape, priorities=priorities))

	for frame_index in range(1, num_frames):
		t = frame_index / (num_frames - 1)
		blend_factor = (t ** 3) * 0.2

		for _ in range(substeps):
			velocity = build_velocity_field(
				current=current,
				target=target_positions,
				image_shape=image_shape,
				t=t,
				swirl_strength=swirl_strength,
				damping=0.85,
				enable_repulsion=enable_repulsion,
				enable_grid_smoothing=enable_grid_smoothing,
				grid_smoothing_sigma=0.5,
				velocity_boost=3.0,
			)
			velocity = 0.4 * prev_velocity + 0.6 * velocity
			prev_velocity = velocity
			current = advect_positions(
				current=current,
				velocity=velocity,
				dt=dt,
				image_shape=image_shape,
			)
			current = (
				(1.0 - blend_factor) * current + blend_factor * target_positions
			).astype(np.float32)

		if debug_final_distance and frame_index == num_frames - 1:
			avg_dist = float(np.mean(np.linalg.norm(target_positions - current, axis=1)))
			print(f"[DEBUG] Final avg distance: {avg_dist:.4f}")

		frames.append(scatter_colors_to_image(colors, current, image_shape, priorities=priorities))

	if final_hold_frames > 0 and len(frames) > 0:
		final_frame = frames[-1]
		for _ in range(final_hold_frames):
			frames.append(final_frame.copy())

	return frames
