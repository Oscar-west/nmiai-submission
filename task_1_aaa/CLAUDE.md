# Tripletex AI Accounting Agent

AI agent for the AINM competition (https://app.ainm.no). Receives accounting task prompts in 7 languages, generates a plan of Tripletex API calls, executes them, returns `{"status": "completed"}`.

## Architecture

| File | Role |
|---|---|
| `app/main.py` | FastAPI server, `/solve` endpoint, auth, error handling |
| `app/planner.py` | **Core logic** — plan generation (Gemini/Claude), $variable resolution, execution, re-planning |
| `app/system_prompt.py` | **All API knowledge** — tested schemas, field names, task patterns, stop rules |
| `app/claude_cli.py` | Claude CLI subprocess (local-only fallback, not available on Cloud Run) |
| `app/tripletex_client.py` | HTTP client with Basic Auth (`0`, session_token) |
| `app/file_handler.py` | PDF text extraction (PyMuPDF), image blocks for vision (Claude + Gemini) |
| `app/config.py` | Settings from `.env`/`.env.local` (API keys, model, GCP config, timeouts) |
| `app/models.py` | Pydantic models: SolveRequest, FileAttachment, TripletexCredentials |
| `Dockerfile` | Cloud Run deployment container |

## Request Flow

```
POST /solve → parse SolveRequest → build system_prompt + PLANNING_ADDENDUM
  → Gemini (primary, free with GCP credits, ~2-5s)
  → Claude API (fallback if Gemini fails)
  → Claude CLI (local only, not on Cloud Run)
→ execute plan steps sequentially with $variable resolution
→ auto-recover "already exists" 422 errors via GET
→ on failure: re-plan up to 2x with error context
→ always return {"status": "completed"} (partial work = partial credit)
```

**Three-tier waterfall**: Gemini → Claude API → Claude CLI. All tasks go through the same waterfall regardless of complexity.

**Current model**: Gemini 3.1 Pro (primary), Claude Sonnet 4.6 (fallback).

**GCP account** (`ainm26osl-718`): Sponsored by Google — **unlimited credits, no cost concern**. Use any model freely.

## Deployment

**Production (Cloud Run):**
```
https://tripletex-agent-820021326060.europe-north1.run.app
```
Deployed via `gcloud run deploy tripletex-agent --source . --region europe-north1 --project ainm26osl-718`.
Secrets in GCP Secret Manager. Logs in Cloud Logging.

**View logs:**
```bash
gcloud logging read "resource.type=cloud_run_revision AND resource.labels.service_name=tripletex-agent" --project=ainm26osl-718 --limit=100 --format="value(textPayload)" --freshness=1h
```

**Filter for errors only:**
```bash
gcloud logging read "resource.type=cloud_run_revision AND resource.labels.service_name=tripletex-agent AND (textPayload:\"failed\" OR textPayload:\"422\" OR textPayload:\"UNRESOLVED\" OR textPayload:\"exhausted\")" --project=ainm26osl-718 --limit=100 --format="value(textPayload)" --freshness=1h
```

**Local development:**
```bash
pip install -r requirements.txt
# Set GEMINI_API_KEY + USE_GEMINI=true in .env.local
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Scoring (What to Optimize)

1. **Correctness first** — field-by-field verification, normalized 0-1. Partial credit for partial work.
2. **Minimize Tripletex API write calls** — efficiency bonus only counts Tripletex POST/PUT/DELETE/PATCH calls (Tripletex GET calls are FREE). Fewer write calls to the Tripletex proxy vs best-known solution = higher bonus. This is about Tripletex API calls, NOT LLM/AI model calls.
3. **Zero Tripletex 4xx errors** — every 400/404/422 from the Tripletex API reduces efficiency bonus.
4. **Tier multiplier**: T1 ×1, T2 ×2, T3 ×3. Max score = tier × 2 (perfect + best efficiency).
5. Best score per task kept forever. Bad runs never hurt. 30 tasks × up to 6.0 each.
6. **Leaderboard = sum of best scores across all 30 task types**. Breadth matters as much as depth.
7. **Efficiency is worth as much as correctness** — a T2 task with perfect correctness but bad Tripletex API efficiency scores ~2.1. With perfect efficiency it scores 4.0. That's nearly double.
8. **Perfect tasks get removed from the submission pool** — tasks with both perfect correctness AND perfect Tripletex API efficiency won't be re-assigned. This saves submissions for unsolved tasks. Optimizing Tripletex API call efficiency is critical for making the most of remaining submissions.
7. Efficiency benchmarks recalculated every 12 hours as competitors find better solutions.

## Key Design Decisions

- **Plan-then-execute** beats iterative: fewer API calls, deterministic, no wasted context
- **$variable references** (`save_as`) chain step responses without re-querying
- **Array filter syntax** `$vat.values[number=3].id` for VAT type lookups by number
- **Multi-condition filters** `$invoices.values[customer.id=100 && isCreditNote=false].id` — supports `&&` for multiple conditions, nested field paths, case-insensitive matching
- **Fuzzy filter fallback** — description-based filters like `[description=Flybillett]` try exact → prefix → contains match, then fall back to first array item
- **Auto-recovery** from "already exists" 422 → GET existing entity → continue plan
- **Bank account auto-registration** — when POST /invoice fails with "bankkontonummer" error, auto-registers company bank account and retries
- **Auto-inject voucher refs** — detects missing supplier/customer refs on voucher postings ("Leverandør mangler"/"Kunde mangler") and injects from saved variables
- **Date validation** — fixes invalid dates (e.g., Feb 29 in non-leap years → Feb 28) before any API call
- **Account number fallbacks** — when a ledger account doesn't exist (e.g., 1209), tries common alternatives (1200, 1210, etc.)
- **Early variable validation** — skips write calls with unresolved `$variables` to avoid 4xx errors that hurt efficiency score
- **VAT ID fixer** (`_fix_vat_ids`) catches model mistake of using VAT number as ID
- **GET-only plan rejection** — regenerates if plan has no POST/PUT/DELETE
- **Response truncation** — lists > 4000 chars truncated to 20 items (saves tokens)
- **Gemini JSON recovery** — handles markdown-wrapped JSON (`\`\`\`json ... \`\`\``) and truncated bracket extraction

## Known Tripletex API Gotchas (Hard-Won)

These are field name traps that cause 422/400 errors if wrong:

- Product price: `priceExcludingVatCurrency` NOT `priceExcludingVat`
- Payment amount: `paidAmount` AND `paidAmountCurrency` (both required!) — PUT query params, NOT body
- Credit note: PUT with `?date=YYYY-MM-DD` query param, NOT body
- Travel cost: `amountCurrencyIncVat` NOT `amount`
- Voucher postings: `amountGross` + `amountGrossCurrency` NOT `amount`
- Voucher postings MUST include `supplier` or `customer` ref on EVERY posting — "Leverandør mangler"/"Kunde mangler" if missing
- Travel dates: go in `travelDetails.departureDate/returnDate`, NOT on expense itself
- Per diem requires `travelDetails` on parent expense or fails with 422
- Preliminary invoices CANNOT be paid — must POST /invoice to create real invoice first
- POST /invoice may fail with "bankkontonummer" — company needs a bank account registered first
- `projectManager` must be admin employee (newly created employees → 422)
- Activity for timesheet must be `PROJECT_GENERAL_ACTIVITY` (not TASK or GENERAL_ACTIVITY)
- GET /invoice requires params (`invoiceDateFrom` or `id`) — bare GET returns 400
- GET /order requires BOTH `orderDateFrom` AND `orderDateTo` — bare GET returns 422
- GET /timesheet/entry requires `dateFrom` AND `dateTo` — bare GET returns 422
- GET /department often returns 403 — get dept ID from admin employee instead
- GET /travelExpense/costCategory — ONLY valid fields are `id,description`. Do NOT request `travelExpenseType`, `amountMax`, `costCategoryType`, `relatedToAccommodation` (400 error)
- GET /travelExpense/paymentType — ONLY valid fields are `id,description`
- 403 = BETA endpoint permanently blocked by proxy
- VAT type `number` field ≠ `id` field — must lookup real ID via GET /ledger/vatType
- Employee POST: do NOT include `startDate`, `endDate`, `title`, `role` — they don't exist (422)
- Supplier: `bankAccountNumber` does NOT exist on supplier object (422)
- Free dimensions: field is `dimensionName` not `name`, `displayName` not `name`, link via `dimensionIndex` not `dimension.id`
- Account 1209 does NOT exist — use 1200/1210/1220/1250 for accumulated depreciation
- Account 8700 (skattekostnad) may not exist — try 8300/8320/2500 instead
- 2026 is NOT a leap year — Feb 29 dates will fail validation

## What NOT to Do

- Don't add verification GET calls after task completion (wastes efficiency score)
- Don't create entities not explicitly requested (over-execution = wrong answer)
- Don't hardcode IDs in plans — always use $variable references
- Don't send invoices (/:send) — only create them
- Don't use GET to search for entities that don't exist yet (account starts empty)
- Don't paginate through all ledger accounts (500+ entries) — search by number
- Don't use `[description=X]` filter syntax for cost categories or payment types — descriptions vary between accounts. Use numeric index `$var.values.0.id` instead
- Don't request invalid fields on GET endpoints — check system_prompt.py for valid field lists

## Task Types Covered (30 patterns in system_prompt.py)

The system prompt documents 30 task patterns covering all competition categories:
- **Employees**: Create, create with employment/salary, modify
- **Customers & Products**: Create customer, create product, create contact
- **Invoicing**: Create invoice (preliminary), create real invoice + payment, credit note, full cycle (invoice+payment+credit note)
- **Orders**: Create order only (no invoice)
- **Suppliers**: Create supplier, book supplier invoice as voucher
- **Travel Expenses**: Create, delete, with cost lines, with per diem
- **Projects**: Create, create with timesheets, set fixed price
- **Timesheets**: Register hours
- **Departments**: Create departments
- **Vouchers/Ledger**: Book vouchers, exchange rate gain/loss, reminder fees, depreciation, accruals
- **Corrections**: Find and correct ledger errors (GET → DELETE → POST corrected)
- **Analysis**: Cost analysis, month-end closing, year-end closing

## Auto-Recovery Mechanisms (planner.py)

| Trigger | Recovery |
|---|---|
| POST 422 "already exists" | GET existing entity, use its ID, continue |
| POST /invoice 422 "bankkontonummer" | Auto-register company bank account, retry |
| POST /employment 422 "dateOfBirth" | PUT dateOfBirth=1990-01-01 on employee, retry |
| POST /ledger/voucher 422 "Leverandør mangler" | Auto-inject supplier ref from saved vars |
| POST /ledger/voucher 422 "Kunde mangler" | Auto-inject customer ref from saved vars |
| Unresolved `$acc_XXXX` | Auto-lookup account by number, try alternatives if not found |
| Unresolved `$var` on write call | Skip step (avoid 4xx), trigger re-plan |
| Invalid date (Feb 29 non-leap year) | Fix to Feb 28 before sending |
| Hardcoded small VAT ID | Replace with real ID from VAT lookup |
| GET-only plan | Reject and regenerate with stronger instructions |

## Claude Code: How to Work on This Project

**FIRST STEP IN EVERY SESSION — Log-driven debugging (MANDATORY):**
Before writing any code, ALWAYS pull production logs and analyze failures:
1. Pull error logs: `gcloud logging read "resource.type=cloud_run_revision AND resource.labels.service_name=tripletex-agent AND (textPayload:\"failed\" OR textPayload:\"422\" OR textPayload:\"400\" OR textPayload:\"UNRESOLVED\" OR textPayload:\"exhausted\")" --project=ainm26osl-718 --limit=200 --format="value(textPayload)" --freshness=12h`
2. Categorize failures by type (which endpoints, which error messages, which task categories)
3. Identify **systematic** failures — the same error hitting the same task type every time = highest priority
4. For each systematic failure, trace the full request: what body was sent, what the API returned, why
5. Only THEN start coding fixes — targeted at the actual failures, not guesses

**Bug-fixing principles:**
- **Runtime guardrails > prompt warnings.** If the model keeps making the same mistake despite system prompt instructions, add a code-level interceptor that fixes it at runtime. Telling the LLM "don't do X" is unreliable.
- **Fix root causes, not symptoms.** If a variable doesn't resolve, don't just add error handling — figure out WHY it doesn't resolve (regex? missing step? wrong save_as name?).
- **Trace code paths with real data.** Don't just read code and assume it works. Take an actual failing request from the logs and mentally (or actually) execute each line.
- **Check for bugs of the same shape.** When you find a regex bug, check ALL regexes. When you find a missing field sanitizer, check ALL endpoints. Don't fix one instance and leave identical bugs elsewhere.
- **Every known API gotcha must have a code-level fix**, not just a system prompt note. The system prompt is for guiding plan generation; planner.py is for catching mistakes the model makes anyway.

**Before making changes:**
- Read `app/system_prompt.py` first — it contains ALL tested API schemas and is the primary source of truth for what works
- Read `app/planner.py` for execution logic, variable resolution, and re-planning
- Check `CONTEXT.md` for competition rules and scoring details

**Where to put changes:**
- API field knowledge, task patterns, stop rules → `app/system_prompt.py`
- Execution logic, error recovery, plan generation → `app/planner.py`
- New task type support → add schema to `system_prompt.py` AND pattern to COMMON TASK PATTERNS section

**Principles:**
- Test field schemas against real Tripletex API responses before adding them to the system prompt
- Every token in the system prompt costs latency — be concise, not verbose
- Don't add unnecessary abstraction — the planner is intentionally simple and linear
- When debugging a failing task, check terminal logs for plan steps and API response codes
- The `PLANNING_ADDENDUM` in planner.py is injected after the system prompt — it teaches the model how to output structured plans with $variable syntax

**Mandatory workflow — iterate and test after EVERY change:**
1. Make code changes
2. Test against sandbox (curl or run the agent locally) to verify the change works
3. Check API responses match expectations before moving on
4. Only after sandbox verification, submit to the competition platform
5. Never assume a change works — always validate with real API calls

**Testing:**
- **Sandbox** (manual verification): https://kkpqfuj-amager.tripletex.dev — use this to test API calls directly after code changes. Auth: Basic Auth with username `0` and sandbox session token.
- **Competition** (scored): Submit via https://app.ainm.no/submit/tripletex — each submission gets a fresh account
- **Logs**: Terminal shows every plan step, request body, and response status code — always check these after a run
