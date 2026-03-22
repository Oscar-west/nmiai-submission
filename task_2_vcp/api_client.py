import time
import json
import os
import requests
from config import BASE_URL, TOKEN


class AstarClient:
    def __init__(self, token=None):
        self.session = requests.Session()
        t = token or TOKEN
        if not t:
            raise ValueError("No auth token. Set ASTAR_TOKEN env var or pass token to constructor.")
        self.session.headers["Authorization"] = f"Bearer {t}"
        self._last_simulate_time = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        """Close the underlying HTTP session."""
        self.session.close()

    # ── Public endpoints ──────────────────────────────────────────────

    def get_rounds(self):
        """List all rounds."""
        resp = self.session.get(f"{BASE_URL}/astar-island/rounds")
        resp.raise_for_status()
        return resp.json()

    def get_round_detail(self, round_id):
        """Round details including initial states for all seeds."""
        resp = self.session.get(f"{BASE_URL}/astar-island/rounds/{round_id}")
        resp.raise_for_status()
        return resp.json()

    def get_leaderboard(self):
        """Public leaderboard."""
        resp = self.session.get(f"{BASE_URL}/astar-island/leaderboard")
        resp.raise_for_status()
        return resp.json()

    # ── Team endpoints ────────────────────────────────────────────────

    def get_budget(self):
        """Query budget for active round."""
        resp = self.session.get(f"{BASE_URL}/astar-island/budget")
        resp.raise_for_status()
        return resp.json()

    def get_my_rounds(self):
        """Rounds with your scores, rank, budget."""
        resp = self.session.get(f"{BASE_URL}/astar-island/my-rounds")
        resp.raise_for_status()
        return resp.json()

    def get_my_predictions(self, round_id):
        """Your predictions with argmax/confidence for a round."""
        resp = self.session.get(f"{BASE_URL}/astar-island/my-predictions/{round_id}")
        resp.raise_for_status()
        return resp.json()

    def get_analysis(self, round_id, seed_index):
        """Post-round ground truth comparison."""
        resp = self.session.get(f"{BASE_URL}/astar-island/analysis/{round_id}/{seed_index}")
        resp.raise_for_status()
        return resp.json()

    def simulate(self, round_id, seed_index, viewport_x, viewport_y,
                 viewport_w=15, viewport_h=15):
        """Run one simulation query. Respects rate limit (max 5/sec)."""
        # Enforce minimum 0.22s between calls (slightly under 5/sec limit)
        elapsed = time.time() - self._last_simulate_time
        if elapsed < 0.22:
            time.sleep(0.22 - elapsed)

        payload = {
            "round_id": round_id,
            "seed_index": seed_index,
            "viewport_x": viewport_x,
            "viewport_y": viewport_y,
            "viewport_w": viewport_w,
            "viewport_h": viewport_h,
        }

        resp = self._post_with_retry(f"{BASE_URL}/astar-island/simulate", payload)
        self._last_simulate_time = time.time()

        data = resp.json()
        used = data.get("queries_used", "?")
        total = data.get("queries_max", "?")
        print(f"  [query {used}/{total}] seed={seed_index} viewport=({viewport_x},{viewport_y}) {viewport_w}x{viewport_h}")
        return data

    def submit(self, round_id, seed_index, prediction):
        """Submit prediction tensor for one seed."""
        payload = {
            "round_id": round_id,
            "seed_index": seed_index,
            "prediction": prediction if isinstance(prediction, list) else prediction.tolist(),
        }

        resp = self._post_with_retry(f"{BASE_URL}/astar-island/submit", payload)
        data = resp.json()
        print(f"  [submit] seed={seed_index} status={data.get('status', 'unknown')}")
        return data

    # ── Helpers ────────────────────────────────────────────────────────

    def get_active_round(self):
        """Find the currently active round, or None."""
        rounds = self.get_rounds()
        for r in rounds:
            if r["status"] == "active":
                return r
        return None

    def _post_with_retry(self, url, payload, max_retries=3):
        """POST with exponential backoff on 429."""
        for attempt in range(max_retries):
            resp = self.session.post(url, json=payload)
            if resp.status_code == 429:
                wait = 2 ** attempt
                print(f"  Rate limited (429), retrying in {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp
        resp.raise_for_status()
        return resp

    def save_round_data(self, round_id, data, filename):
        """Save data to data/rounds/{round_id}/{filename}."""
        dir_path = os.path.join("data", "rounds", round_id)
        os.makedirs(dir_path, exist_ok=True)
        filepath = os.path.join(dir_path, filename)
        with open(filepath, "w") as f:
            json.dump(data, f)
        print(f"  Saved {filepath}")
