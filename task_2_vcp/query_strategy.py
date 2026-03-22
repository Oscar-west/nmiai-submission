from config import (
    VIEWPORT_POSITIONS, VIEWPORT_SIZE, NUM_SEEDS, MAX_QUERIES,
    OCEAN, MOUNTAIN, SETTLEMENT, PORT,
)


def plan_queries(analyses, width=40, height=40):
    """
    Plan all simulation queries for a round.

    Phase 1: Full coverage — 9 viewports × 5 seeds = 45 queries.
    Phase 2: 5 bonus queries on highest-value custom viewports.

    Returns list of (seed_index, vx, vy, vw, vh).
    """
    queries = []

    # Phase 1: full map coverage for each seed
    for seed_idx in range(NUM_SEEDS):
        for vx, vy in VIEWPORT_POSITIONS:
            vw = min(VIEWPORT_SIZE, width - vx)
            vh = min(VIEWPORT_SIZE, height - vy)
            queries.append((seed_idx, vx, vy, vw, vh))

    # Phase 2: smart bonus queries on highest-value areas
    bonus = _select_bonus_queries(analyses, width, height, count=MAX_QUERIES - len(queries))
    queries.extend(bonus)

    return queries


def score_viewport(analysis, vx, vy, vw, vh):
    """
    Score a viewport by its calibration and scoring value.

    Weights non-static cells by inverse distance to nearest settlement,
    with bonuses for initial settlements (survival signal) and coastal
    cells near settlements (port signal).
    """
    grid = analysis["grid"]
    dist_map = analysis["dist_to_settlement"]
    is_coastal = analysis["is_coastal"]
    H, W = analysis["H"], analysis["W"]

    value = 0.0
    for y in range(vy, min(vy + vh, H)):
        for x in range(vx, min(vx + vw, W)):
            terrain = grid[y, x]
            if terrain in (OCEAN, MOUNTAIN):
                continue
            d = int(dist_map[y, x])
            if d <= 8:
                value += 1.0 / max(1, d)
            if terrain in (SETTLEMENT, PORT):
                value += 0.5
            if is_coastal[y, x] and d <= 5:
                value += 0.3
    return value


def _find_top_viewports(analysis, width, height, n=3, step=2):
    """
    Find the top N non-overlapping viewport positions for a seed.
    Scans at stride `step` for efficiency.
    """
    # Score all positions
    scored = []
    max_vx = width - 5   # minimum viewport width is 5
    max_vy = height - 5
    for vy in range(0, max_vy + 1, step):
        for vx in range(0, max_vx + 1, step):
            vw = min(VIEWPORT_SIZE, width - vx)
            vh = min(VIEWPORT_SIZE, height - vy)
            s = score_viewport(analysis, vx, vy, vw, vh)
            scored.append((s, vx, vy, vw, vh))

    scored.sort(reverse=True)

    # Pick top N with spatial diversity (reject if >50% overlap with selected)
    selected = []
    for s, vx, vy, vw, vh in scored:
        if len(selected) >= n:
            break
        too_close = False
        for _, sx, sy, sw, sh in selected:
            ox = max(0, min(vx + vw, sx + sw) - max(vx, sx))
            oy = max(0, min(vy + vh, sy + sh) - max(vy, sy))
            overlap = ox * oy
            smaller = min(vw * vh, sw * sh)
            if overlap > 0.5 * smaller:
                too_close = True
                break
        if not too_close:
            selected.append((s, vx, vy, vw, vh))

    return selected


def _select_bonus_queries(analyses, width, height, count=5):
    """
    Pick bonus (seed, viewport) combos maximizing calibration value.

    For each seed, finds top 3 custom viewport positions by score_viewport().
    Pools all candidates and greedily selects with seed diversity penalty.
    """
    # Collect top 3 candidates per seed
    candidates = []
    for seed_idx, analysis in enumerate(analyses):
        top = _find_top_viewports(analysis, width, height, n=3)
        for s, vx, vy, vw, vh in top:
            candidates.append((s, seed_idx, vx, vy, vw, vh))

    # Greedy selection with seed diversity penalty
    bonus = []
    seed_penalty = {}

    for _ in range(count):
        if not candidates:
            break

        # Apply penalties and pick best
        best_idx = -1
        best_adjusted = -1
        for i, (score, seed_idx, vx, vy, vw, vh) in enumerate(candidates):
            adjusted = score * seed_penalty.get(seed_idx, 1.0)
            if adjusted > best_adjusted:
                best_adjusted = adjusted
                best_idx = i

        score, seed_idx, vx, vy, vw, vh = candidates.pop(best_idx)
        bonus.append((seed_idx, vx, vy, vw, vh))

        # Penalize same seed to encourage diversity
        seed_penalty[seed_idx] = seed_penalty.get(seed_idx, 1.0) * 0.8

    return bonus
