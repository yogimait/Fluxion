import argparse

import numpy as np
from scipy.optimize import linear_sum_assignment

from config import (
	ADVECTION_SUBSTEPS,
	ANIMATION_FPS,
	DEFAULT_ANIMATION_OUTPUT,
	DEFAULT_SOURCE_IMAGE,
	DEFAULT_STATIC_OUTPUT,
	DEFAULT_TARGET_IMAGE,
	IMAGE_HEIGHT,
	IMAGE_WIDTH,
	OUTPUT_ANIMATIONS_DIR,
	OUTPUT_IMAGES_DIR,
	SWIRL_STRENGTH,
	NUM_ANIMATION_FRAMES,
)
from image_utils import (
	image_to_coordinates_and_colors,
	load_image,
)
from morph.animation import generate_animation_frames
from morph.rearrange import scatter_colors_to_image
from utils.helpers import ensure_directories, log_step
from utils.visualize import save_gif, save_image


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Image morphing via one-to-one assignment + advection")
	parser.add_argument("--source", type=str, default=str(DEFAULT_SOURCE_IMAGE), help="Source image path")
	parser.add_argument("--target", type=str, default=str(DEFAULT_TARGET_IMAGE), help="Target image path")
	parser.add_argument(
		"--save-static",
		type=str,
		default=str(DEFAULT_STATIC_OUTPUT),
		help="Output path for static morphed image",
	)
	parser.add_argument(
		"--save-gif",
		type=str,
		default=str(DEFAULT_ANIMATION_OUTPUT),
		help="Output path for morphing animation GIF",
	)
	parser.add_argument(
		"--run-animation",
		action="store_true",
		help="Generate animation after static assignment render",
	)
	parser.add_argument(
		"--disable-repulsion",
		action="store_true",
		help="Disable repulsion force during animation for debugging",
	)
	parser.add_argument(
		"--disable-grid-smoothing",
		action="store_true",
		help="Disable velocity-grid smoothing during animation for debugging",
	)
	parser.add_argument(
		"--debug-final-distance",
		action="store_true",
		help="Print average particle-to-target distance near the end of animation",
	)
	parser.add_argument(
		"--final-hold-frames",
		type=int,
		default=0,
		help="Duplicate the final animation frame this many times",
	)
	return parser.parse_args()


def build_spatial_color_cost(
	source_coords: np.ndarray,
	target_coords: np.ndarray,
	source_colors: np.ndarray,
	target_colors: np.ndarray,
) -> np.ndarray:
	"""Build simple assignment objective: spatial + color."""
	source_coord_sq = np.sum(source_coords * source_coords, axis=1, keepdims=True)
	target_coord_sq = np.sum(target_coords * target_coords, axis=1, keepdims=True)

	spatial_cost = source_coord_sq + target_coord_sq.T - 2.0 * (source_coords @ target_coords.T)
	spatial_cost = np.clip(spatial_cost, 0.0, None).astype(np.float32)

	color_diff = source_colors[:, None, :] - target_colors[None, :, :]
	color_cost = np.sum(color_diff * color_diff, axis=-1, dtype=np.float32)

	spatial_cost /= np.percentile(spatial_cost, 90) + 1e-6
	color_cost /= np.percentile(color_cost, 90) + 1e-6

	return (spatial_cost + color_cost).astype(np.float32)


def solve_discrete_mapping(cost_matrix: np.ndarray) -> np.ndarray:
	"""Solve one-to-one pixel assignment using the Hungarian algorithm."""
	row_ind, col_ind = linear_sum_assignment(cost_matrix)

	if row_ind.size != cost_matrix.shape[0]:
		raise RuntimeError("Assignment did not cover all source pixels")

	mapping = np.empty(cost_matrix.shape[0], dtype=np.int32)
	mapping[row_ind] = col_ind.astype(np.int32)
	return mapping


def main() -> None:
	args = parse_args()

	ensure_directories([OUTPUT_IMAGES_DIR, OUTPUT_ANIMATIONS_DIR])

	log_step("Loading and normalizing images")
	source_img = load_image(args.source, size=(IMAGE_HEIGHT, IMAGE_WIDTH), normalize=True)
	target_img = load_image(args.target, size=(IMAGE_HEIGHT, IMAGE_WIDTH), normalize=True)

	source_coords_norm, source_colors = image_to_coordinates_and_colors(source_img)
	target_coords_norm, target_colors = image_to_coordinates_and_colors(target_img)

	# Cost is computed in pixel space; coordinates from image utils are normalized to [0, 1].
	coord_scale = np.array([IMAGE_HEIGHT - 1, IMAGE_WIDTH - 1], dtype=np.float32)
	source_coords = source_coords_norm * coord_scale[None, :]
	target_coords = target_coords_norm * coord_scale[None, :]

	log_step("Building assignment cost: spatial + color")
	cost_matrix = build_spatial_color_cost(
		source_coords=source_coords,
		target_coords=target_coords,
		source_colors=source_colors,
		target_colors=target_colors,
	)

	log_step("Solving one-to-one assignment (Hungarian)")
	mapping = solve_discrete_mapping(cost_matrix)
	target_positions = target_coords[mapping]
	confidence = np.ones(target_positions.shape[0], dtype=np.float32)

	log_step("Rendering static image from discrete mapping")
	static_image = scatter_colors_to_image(
		colors=source_colors,
		positions=target_positions,
		image_shape=(IMAGE_HEIGHT, IMAGE_WIDTH),
		priorities=confidence,
	)
	save_image(static_image, args.save_static)
	log_step(f"Static output: {args.save_static}")

	if not args.run_animation:
		log_step("Skipping animation; run with --run-animation when needed")
		return

	log_step("Generating animation frames with advection")
	frames = generate_animation_frames(
		colors=source_colors,
		source_positions=source_coords,
		target_positions=target_positions,
		image_shape=(IMAGE_HEIGHT, IMAGE_WIDTH),
		num_frames=NUM_ANIMATION_FRAMES,
		advection_substeps=ADVECTION_SUBSTEPS,
		swirl_strength=SWIRL_STRENGTH,
		enable_repulsion=not args.disable_repulsion,
		enable_grid_smoothing=not args.disable_grid_smoothing,
		debug_final_distance=args.debug_final_distance,
		final_hold_frames=max(args.final_hold_frames, 0),
	)

	log_step("Saving animation")
	save_gif(frames, args.save_gif, fps=ANIMATION_FPS)

	log_step(f"Animation output: {args.save_gif}")

if __name__ == "__main__":
	main()
