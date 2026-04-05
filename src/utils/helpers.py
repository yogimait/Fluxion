from pathlib import Path

import numpy as np


def ensure_directories(paths: list[Path]) -> None:
	for path in paths:
		path.mkdir(parents=True, exist_ok=True)


def uniform_distribution(size: int) -> np.ndarray:
	if size <= 0:
		raise ValueError("size must be > 0")
	return np.full(size, 1.0 / size, dtype=np.float32)


def log_step(title: str) -> None:
	print(f"[ImageMorph] {title}")
