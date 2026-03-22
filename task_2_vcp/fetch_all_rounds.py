"""Fetch and save round_detail.json for all completed rounds."""
import json
import os
from api_client import AstarClient

ROUND_DATA_DIR = "data/rounds"


def main():
    client = AstarClient()
    rounds = client.get_rounds()
    completed = sorted(
        [r for r in rounds if r["status"] == "completed"],
        key=lambda r: r["round_number"],
    )
    print(f"Found {len(completed)} completed rounds\n")

    for r in completed:
        rn = r["round_number"]
        rid = r["id"]
        rd_dir = os.path.join(ROUND_DATA_DIR, rid)
        detail_path = os.path.join(rd_dir, "round_detail.json")
        obs_path = os.path.join(rd_dir, "observations.json")

        has_detail = os.path.exists(detail_path)
        has_obs = os.path.exists(obs_path)

        if has_detail:
            with open(detail_path) as f:
                detail = json.load(f)
            seeds = detail.get("seeds_count", "?")
            states = len(detail.get("initial_states", []))
            status = f"detail OK ({seeds} seeds, {states} states)"
        else:
            # Fetch and save
            os.makedirs(rd_dir, exist_ok=True)
            print(f"  R{rn}: fetching round detail...")
            detail = client.get_round_detail(rid)
            with open(detail_path, "w") as f:
                json.dump(detail, f)
            seeds = detail.get("seeds_count", "?")
            states = len(detail.get("initial_states", []))
            status = f"FETCHED ({seeds} seeds, {states} states)"

        obs_status = "observations OK" if has_obs else "NO observations"
        print(f"  R{rn} ({rid[:8]}): {status}, {obs_status}")

    print(f"\nDone. {len(completed)} rounds processed.")


if __name__ == "__main__":
    main()
