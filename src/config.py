from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
SOURCE_DIR = DATA_DIR / "source"
TARGET_DIR = DATA_DIR / "target"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_IMAGES_DIR = OUTPUT_DIR / "images"
OUTPUT_ANIMATIONS_DIR = OUTPUT_DIR / "animations"

# Performance-sensitive defaults. Increase only after validating memory usage.
IMAGE_HEIGHT = 98
IMAGE_WIDTH = 98

SINKHORN_EPSILON = 0.08
SINKHORN_MAX_ITERS = 150
SINKHORN_TOL = 1e-6
COLOR_COST_WEIGHT = 0.2
EDGE_COST_WEIGHT = 0.8
TOP_K_TRANSPORT_MATCHES = 1

NUM_ANIMATION_FRAMES = 60
ANIMATION_FPS = 10

# Fluid-like motion controls.
ADVECTION_SUBSTEPS = 4
SWIRL_STRENGTH = 0.03

# Target mass field options.
TARGET_DENSITY_INVERT = False
RANDOM_SEED = 42

DEFAULT_SOURCE_IMAGE = SOURCE_DIR / "sample2.jpg"
DEFAULT_TARGET_IMAGE = TARGET_DIR / "obama.jpg"

DEFAULT_STATIC_OUTPUT = OUTPUT_IMAGES_DIR / "morphed_static.png"
DEFAULT_ANIMATION_OUTPUT = OUTPUT_ANIMATIONS_DIR / "morphed_animation.gif"
