from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def show_image(image: np.ndarray, title: str = "Image") -> None:
	plt.figure(figsize=(5, 5))
	plt.imshow(np.clip(image, 0.0, 1.0))
	plt.axis("off")
	plt.title(title)
	plt.tight_layout()
	plt.show()


def save_image(image: np.ndarray, output_path: Path | str) -> None:
	output_path = Path(output_path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	image_u8 = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
	Image.fromarray(image_u8, mode="RGB").save(output_path)


def save_gif(frames: list[np.ndarray], output_path: Path | str, fps: int) -> None:
	output_path = Path(output_path)
	output_path.parent.mkdir(parents=True, exist_ok=True)
	frame_ms = int(1000 / max(fps, 1))
	pil_frames = [
		Image.fromarray((np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
		for frame in frames
	]

	pil_frames[0].save(
		output_path,
		save_all=True,
		append_images=pil_frames[1:],
		duration=frame_ms,
		loop=0,
	)
