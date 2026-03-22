---
paths:
  - "api_client.py"
  - "submission.py"
  - "run_round.py"
  - "run_round_ml.py"
  - "watch_round.py"
---

# Astar Island API Reference

Base: `https://api.ainm.no/astar-island`
Auth: Bearer token via `ASTAR_TOKEN` env var. Rate limits: 5/sec simulate, 2/sec submit.

## Endpoints

| Method | Path | Auth | Purpose |
|--------|------|------|---------|
| GET | /rounds | Public | List all rounds (status: pending/active/scoring/completed) |
| GET | /rounds/{id} | Public | Round details + initial_states[]{grid, settlements[]{x,y,has_port,alive}} |
| GET | /budget | Team | {queries_used, queries_max, active} |
| POST | /simulate | Team | Observe viewport. Costs 1 query. |
| POST | /submit | Team | Submit prediction. Overwrites previous. |
| GET | /my-rounds | Team | Rounds with scores, rank, budget |
| GET | /my-predictions/{id} | Team | Predictions with argmax/confidence grids |
| GET | /analysis/{id}/{seed} | Team | Post-round: prediction + ground_truth + score |
| GET | /leaderboard | Public | Best round_score per team |

## POST /simulate

Request: `{round_id, seed_index(0-4), viewport_x, viewport_y, viewport_w(5-15), viewport_h(5-15)}`

Response: `{grid[][], settlements[]{x,y,population,food,wealth,defense,has_port,alive,owner_id}, viewport{x,y,w,h}, width, height, queries_used, queries_max}`

Grid contains only the viewport region. Each call uses a different random sim_seed.

## POST /submit

Request: `{round_id, seed_index(0-4), prediction[H][W][6]}`
- Each cell: 6 probabilities summing to 1.0 (±0.01 tolerance), all non-negative
- Resubmitting overwrites previous prediction

## GET /analysis/{round_id}/{seed_index}

Response: `{prediction[H][W][6], ground_truth[H][W][6], score, width, height, initial_grid[][]}`
Only available after round is completed/scoring.

## Error Codes

| Code | Meaning |
|------|---------|
| 400 | Round not active, invalid seed_index, or round not completed |
| 403 | Not on a team |
| 404 | Round/prediction not found |
| 429 | Budget exhausted (50/50) or rate limit exceeded |

## Grid Cell Values

Internal: 0=Empty, 1=Settlement, 2=Port, 3=Ruin, 4=Forest, 5=Mountain, 10=Ocean, 11=Plains
Prediction classes: 0=Empty(+Ocean+Plains), 1=Settlement, 2=Port, 3=Ruin, 4=Forest, 5=Mountain
