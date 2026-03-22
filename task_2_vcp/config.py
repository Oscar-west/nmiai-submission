import os

BASE_URL = "https://api.ainm.no"

# Load token from environment variable (never commit secrets)
# Set with: export ASTAR_TOKEN="your_jwt_token_here"
TOKEN = os.environ.get("ASTAR_TOKEN", "")

# Map constants
MAP_W = 40
MAP_H = 40
NUM_SEEDS = 5
MAX_QUERIES = 50
NUM_CLASSES = 6

# Terrain codes (internal simulation values)
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

# Class indices for prediction tensor
CLASS_EMPTY = 0      # Ocean, Plains, Empty all map here
CLASS_SETTLEMENT = 1
CLASS_PORT = 2
CLASS_RUIN = 3
CLASS_FOREST = 4
CLASS_MOUNTAIN = 5

# Map internal terrain codes to prediction class indices
TERRAIN_TO_CLASS = {
    OCEAN: CLASS_EMPTY,
    PLAINS: CLASS_EMPTY,
    EMPTY: CLASS_EMPTY,
    SETTLEMENT: CLASS_SETTLEMENT,
    PORT: CLASS_PORT,
    RUIN: CLASS_RUIN,
    FOREST: CLASS_FOREST,
    MOUNTAIN: CLASS_MOUNTAIN,
}

# Viewport grid positions for full 40x40 coverage (3x3 grid of 15x15)
VIEWPORT_POSITIONS = [
    (0, 0), (13, 0), (25, 0),
    (0, 13), (13, 13), (25, 13),
    (0, 25), (13, 25), (25, 25),
]
VIEWPORT_SIZE = 15

# Probability floor to prevent KL divergence blow-up
PROB_FLOOR = 0.01
