Resources:
https://app.ainm.no/rules
https://app.ainm.no/docs/tripletex/overview

## GCP Sponsorship

Our project `ainm26osl-718` has Google-sponsored **unlimited credits** (Gemini, Cloud Run, Vertex AI). No billing concerns.

## Tripletex AI Accounting Agent — Competition Overview

Build an AI agent that completes accounting tasks in Tripletex. You receive a task prompt (in one of 7 languages), use the Tripletex API to execute it, and get scored on correctness and efficiency.

**How It Works:**
1. Submit your HTTPS endpoint URL on the platform
2. We provision a fresh Tripletex sandbox account
3. We send a randomly selected accounting task to your /solve endpoint
4. Your agent reads the prompt, optionally processes attached files (PDFs, images)
5. Your agent calls the Tripletex API via a proxy to complete the task
6. We verify the result field-by-field against expected values

Each submission gets a brand new Tripletex account — you always start from scratch.

| Fact | Value |
|---|---|
| Task types | 30 different accounting tasks |
| Variants | 56 per task (7 languages × 8 data sets) |
| Languages | Norwegian, English, Spanish, Portuguese, Nynorsk, German, French |
| Timeout | 5 minutes per submission |
| API | Tripletex v2 REST API via authenticated proxy |
| Score range | 0.0 (failed) — up to 6.0 (perfect Tier 3 + best efficiency) |

## Task Categories

- **Employees** — Create employees, set roles, update contact info
- **Customers & Products** — Register customers, create products
- **Invoicing** — Create invoices, register payments, issue credit notes
- **Travel Expenses** — Register or delete travel expense reports
- **Projects** — Create projects linked to customers
- **Corrections** — Delete or reverse incorrect entries
- **Departments** — Create departments, enable accounting modules

Tasks range from simple single-API-call operations to multi-step workflows.

---

## Endpoint Specification

**Method:** POST | **Content-Type:** application/json | **Timeout:** 300 seconds

### Request Format
```json
{
  "prompt": "Opprett en ansatt med navn Ola Nordmann, ola@example.org. Han skal være kontoadministrator.",
  "files": [{"filename": "faktura.pdf", "content_base64": "...", "mime_type": "application/pdf"}],
  "tripletex_credentials": {"base_url": "https://tx-proxy.ainm.no/v2", "session_token": "abc123..."}
}
```

| Field | Type | Description |
|---|---|---|
| prompt | string | The task in natural language |
| files | array | Attachments (PDFs, images) — may be empty |
| tripletex_credentials.base_url | string | Proxy API URL — use instead of standard Tripletex URL |
| tripletex_credentials.session_token | string | Session token for Basic Auth (username: `0`) |

### Response Format
```json
{"status": "completed"}
```

### Authentication
Basic Auth: username `0`, password = session_token. Optional Bearer token for endpoint protection.

### Requirements
- Endpoint must be HTTPS
- Must respond within 5 minutes
- Must return `{"status": "completed"}` with HTTP 200
- All Tripletex API calls must go through the provided base_url (proxy)

---

## Tripletex API Reference

| Endpoint | Methods | Description |
|---|---|---|
| /employee | GET, POST, PUT | Manage employees |
| /customer | GET, POST, PUT | Manage customers |
| /supplier | GET, POST, PUT | Manage suppliers |
| /product | GET, POST | Manage products |
| /invoice | GET, POST | Create and query invoices |
| /order | GET, POST | Manage orders |
| /order/orderline | POST | Add lines to orders |
| /travelExpense | GET, POST, PUT, DELETE | Travel expense reports |
| /travelExpense/cost | POST | Add cost lines to expenses |
| /travelExpense/perDiemCompensation | POST | Per diem entries |
| /project | GET, POST | Manage projects |
| /department | GET, POST | Manage departments |
| /ledger/account | GET | Chart of accounts |
| /ledger/vatType | GET | VAT types |
| /ledger/voucher | GET, POST, DELETE | Manage vouchers |
| /invoice/paymentType | GET | Payment type lookup |
| /employee/employment | POST | Create employment |
| /employee/employment/details | POST | Set salary/percentage |
| /activity | GET, POST | Manage activities |
| /timesheet/entry | GET, POST | Register hours |

### API Tips
- `?fields=id,name,...` to limit response size, `?fields=*` for all fields
- `?from=0&count=100` for pagination
- List responses: `{"fullResultSize": N, "values": [...]}`
- Single entity: `{"value": {...}}`
- Dates: `"YYYY-MM-DD"` format
- Entity references: `{"id": int}` (e.g., `"customer": {"id": 5}`)
- DELETE uses ID in path: `DELETE /employee/123`

---

## Scoring

### Field-by-Field Verification
After your agent responds, we query the API to verify what was created/modified. Each task has specific checks worth different point values. Raw score normalized to 0-1.

Example — "Create employee" task (max 10 points):
| Check | Points |
|---|---|
| Employee found | 2 |
| Correct first name | 1 |
| Correct last name | 1 |
| Correct email | 1 |
| Administrator role assigned | 5 |

### Tier Multiplier
| Tier | Multiplier | Examples |
|---|---|---|
| Tier 1 | ×1 | Create employee, create customer |
| Tier 2 | ×2 | Create invoice, register payment |
| Tier 3 | ×3 | Complex multi-step workflows |

### Efficiency Bonus (Perfect Scores Only)
If correctness = 1.0, you get an efficiency bonus up to 2× the tier score:
- **Tripletex API call efficiency** — fewer **Tripletex write calls** (POST/PUT/DELETE) vs best known solution = higher bonus. **Tripletex GET calls are FREE.** This measures calls to the Tripletex proxy, NOT LLM/AI model calls.
- **Error cleanliness** — fewer Tripletex 4xx errors = higher bonus
- **Tasks with perfect correctness + perfect Tripletex API efficiency are removed from the submission pool**, freeing submissions for unsolved tasks. Efficiency optimization directly saves submissions.

| Scenario (Tier 2) | Score |
|---|---|
| Failed all checks | 0.0 |
| 80% checks passed | 1.6 |
| Perfect, many errors/extra calls | ~2.1 |
| Perfect, efficient, few errors | ~2.6 |
| Perfect, best efficiency, zero errors | 4.0 |

Efficiency benchmarks recalculated periodically. Best score per task kept forever — bad runs never hurt.

### Task Assignment
Each submission gets one task, weighted toward tasks you've attempted less. Over time you'll encounter all 30 types.

- **Tier 1** — foundational (create employee, customer, invoice)
- **Tier 2** — multi-step workflows (invoice + payment, credit notes, project billing)
- **Tier 3** — complex scenarios (bank reconciliation, error correction, year-end closing)

Leaderboard score = sum of best scores across all task types.

---

## Rate Limits

| Limit | Verified teams | Unverified teams |
|---|---|---|
| Concurrent submissions | 3 | 1 |
| Per task per day | 5 | 2 |

---

## Common Errors

| Error | Cause | Fix |
|---|---|---|
| 401 Unauthorized | Wrong auth format | Basic Auth with username `0` and session token |
| 404 Not Found | Wrong endpoint path | Check Tripletex v2 API paths |
| 422 Validation Error | Missing required fields | Read error message — it specifies which fields |
| Empty values array | No results found | Check search params, try broader search |
| Timeout (5 min) | Agent too slow | Optimize API calls, reduce unnecessary requests |

## Efficiency Optimization Tips

- **Plan before calling** — parse prompt fully before any API calls
- **Avoid trial-and-error** — every 4xx error reduces efficiency bonus
- **Minimize GET calls** — if you created it, you have the ID from the response
- **Batch where possible** — some endpoints accept lists (e.g., `/order/orderline/list`)
- **Read error messages** — fix in one retry, not several
