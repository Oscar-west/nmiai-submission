import numpy as np
from collections import defaultdict
from config import (
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    TERRAIN_TO_CLASS, CLASS_EMPTY, CLASS_SETTLEMENT, CLASS_PORT,
    CLASS_RUIN, CLASS_FOREST, CLASS_MOUNTAIN,
)


def analyze_initial_state(initial_state):
    """
    Analyze one seed's initial state. Returns a dict with:
      - grid: np.array (H, W) of terrain codes
      - settlements: list of settlement dicts
      - is_static: bool array (H, W) — True for cells that never change
      - is_coastal: bool array (H, W) — True if adjacent to ocean
      - dist_to_settlement: int array (H, W) — Manhattan distance to nearest settlement
      - adjacent_forests: int array (H, W) — count of adjacent forest cells
      - settlement_density: float array (H, W) — settlements within radius 5
    """
    grid = np.array(initial_state["grid"])
    H, W = grid.shape
    settlements = initial_state["settlements"]

    result = {
        "grid": grid,
        "settlements": settlements,
        "H": H,
        "W": W,
    }

    # Static cells: ocean and mountain never change
    result["is_static"] = np.isin(grid, [OCEAN, MOUNTAIN])

    # Coastal detection: land cell adjacent to ocean
    result["is_coastal"] = _compute_coastal(grid, H, W)

    # Distance to nearest initial settlement
    settlement_positions = [(s["y"], s["x"]) for s in settlements if s.get("alive", True)]
    result["dist_to_settlement"] = _compute_distance_map(H, W, settlement_positions)

    # Adjacent forest count
    result["adjacent_forests"] = _count_adjacent(grid, H, W, FOREST)

    # Settlement density (count within Manhattan radius 5)
    result["settlement_density"] = _compute_density(H, W, settlement_positions, radius=5)

    # Port positions for reference
    port_positions = [(s["y"], s["x"]) for s in settlements if s.get("has_port", False)]
    result["port_positions"] = set(port_positions)

    # Distance to nearest port
    result["dist_to_port"] = _compute_distance_map(H, W, port_positions)

    # Port count within radius 7
    result["port_count_r7"] = _compute_density(H, W, port_positions, radius=7)

    # Terrain entropy in radius 3
    result["terrain_entropy_r3"] = _compute_terrain_entropy(grid, H, W, radius=3)

    # Forest cluster size
    result["forest_cluster_size"] = _compute_forest_clusters(grid, H, W)

    return result


def _compute_coastal(grid, H, W):
    """A cell is coastal if it's land and has at least one adjacent ocean cell."""
    is_ocean = (grid == OCEAN)
    is_land = ~is_ocean & (grid != MOUNTAIN)
    coastal = np.zeros((H, W), dtype=bool)

    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        for y in range(H):
            for x in range(W):
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W:
                    if is_land[y, x] and is_ocean[ny, nx]:
                        coastal[y, x] = True
    return coastal


def _compute_distance_map(H, W, positions):
    """Manhattan distance to nearest position. Uses BFS for efficiency."""
    dist = np.full((H, W), 999, dtype=int)
    if not positions:
        return dist

    from collections import deque
    queue = deque()
    for y, x in positions:
        dist[y, x] = 0
        queue.append((y, x))

    while queue:
        y, x = queue.popleft()
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and dist[ny, nx] > dist[y, x] + 1:
                dist[ny, nx] = dist[y, x] + 1
                queue.append((ny, nx))
    return dist


def _count_adjacent(grid, H, W, terrain_type):
    """Count adjacent cells of a given terrain type (4-connected)."""
    counts = np.zeros((H, W), dtype=int)
    is_type = (grid == terrain_type)

    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        for y in range(H):
            for x in range(W):
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and is_type[ny, nx]:
                    counts[y, x] += 1
    return counts


def _compute_density(H, W, positions, radius=5):
    """Count positions within Manhattan distance `radius` of each cell."""
    density = np.zeros((H, W), dtype=float)
    for py, px in positions:
        y_lo = max(0, py - radius)
        y_hi = min(H, py + radius + 1)
        x_lo = max(0, px - radius)
        x_hi = min(W, px + radius + 1)
        for y in range(y_lo, y_hi):
            for x in range(x_lo, x_hi):
                if abs(y - py) + abs(x - px) <= radius:
                    density[y, x] += 1
    return density


def _compute_terrain_entropy(grid, H, W, radius=3):
    """Shannon entropy of terrain types in radius r around each cell."""
    entropy = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            counts = defaultdict(int)
            total = 0
            y_lo = max(0, y - radius)
            y_hi = min(H, y + radius + 1)
            x_lo = max(0, x - radius)
            x_hi = min(W, x + radius + 1)
            for ny in range(y_lo, y_hi):
                for nx in range(x_lo, x_hi):
                    if abs(ny - y) + abs(nx - x) <= radius:
                        counts[grid[ny, nx]] += 1
                        total += 1
            if total > 0:
                for c in counts.values():
                    p = c / total
                    if p > 0:
                        entropy[y, x] -= p * np.log(p)
    return entropy


def _compute_forest_clusters(grid, H, W):
    """For each cell, compute the size of the forest cluster it belongs to (or is adjacent to)."""
    from collections import deque

    is_forest = (grid == FOREST)
    cluster_id = np.full((H, W), -1, dtype=int)
    cluster_sizes = []

    # BFS to find connected components of forest
    cid = 0
    for y in range(H):
        for x in range(W):
            if is_forest[y, x] and cluster_id[y, x] == -1:
                queue = deque([(y, x)])
                cluster_id[y, x] = cid
                size = 0
                while queue:
                    cy, cx = queue.popleft()
                    size += 1
                    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < H and 0 <= nx < W and is_forest[ny, nx] and cluster_id[ny, nx] == -1:
                            cluster_id[ny, nx] = cid
                            queue.append((ny, nx))
                cluster_sizes.append(size)
                cid += 1

    # For each cell: if forest, use its cluster size; if not, use max adjacent cluster size
    result = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            if is_forest[y, x]:
                result[y, x] = cluster_sizes[cluster_id[y, x]]
            else:
                max_adj = 0
                for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and cluster_id[ny, nx] >= 0:
                        max_adj = max(max_adj, cluster_sizes[cluster_id[ny, nx]])
                result[y, x] = max_adj
    return result


def classify_cell(terrain_code):
    """Map internal terrain code to prediction class index."""
    return TERRAIN_TO_CLASS.get(terrain_code, CLASS_EMPTY)
