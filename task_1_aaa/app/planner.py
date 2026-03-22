"""Plan-Then-Execute: One LLM call generates a full API plan, then execute deterministically.

Three-tier LLM waterfall: Gemini (primary) → Claude API (fallback) → Claude CLI (local only).
"""
import calendar
import json
import logging
import re
import time

from app.claude_cli import call_claude_cli, get_plan_from_cli_response
from app.config import settings
from app.file_handler import extract_file_contents, get_image_content_blocks, get_gemini_image_parts
from app.models import SolveRequest
from app.system_prompt import build_system_prompt
from app.tripletex_client import TripletexClient

logger = logging.getLogger(__name__)

# For Anthropic API path (tool_use with tool_choice)
PLAN_TOOL = {
    "name": "execute_plan",
    "description": "Output the complete list of Tripletex API calls needed to complete this task.",
    "input_schema": {
        "type": "object",
        "properties": {
            "steps": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "description": {"type": "string"},
                        "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]},
                        "path": {"type": "string"},
                        "params": {"type": "object"},
                        "body": {"type": "object"},
                        "save_as": {"type": "string"},
                    },
                    "required": ["method", "path"],
                },
            },
        },
        "required": ["steps"],
    },
}

# For CLI path (--json-schema)
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "description": {"type": "string"},
                    "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]},
                    "path": {"type": "string"},
                    "params": {"type": "object"},
                    "body": {"type": "object"},
                    "save_as": {"type": "string"},
                },
                "required": ["method", "path"],
            },
        },
    },
    "required": ["steps"],
}

PLANNING_ADDENDUM = """

## OUTPUT FORMAT
Output the COMPLETE list of ALL API calls needed to FULLY complete EVERY part of the task.
Each step is executed sequentially. Use `save_as` to name a step's response, then reference it in later steps with `$name.path.to.field` syntax.

**CRITICAL: The Tripletex account is MOSTLY EMPTY (one admin employee, possibly some pre-seeded data). For most tasks, you MUST CREATE entities using POST.**

**EXCEPTION — these task types have PRE-SEEDED DATA on the account (customers, invoices, vouchers already exist):**
- **Credit note / complaint tasks** ("reklamert", "kreditnota", "credit note", "Gutschrift", "nota de crédito") → the customer AND invoice ALREADY EXIST. Do NOT create new ones. Use `GET /invoice?invoiceDateFrom=2024-01-01&invoiceDateTo=2026-12-31&fields=id,invoiceNumber,amount,customer` to find the existing invoice, then `PUT /invoice/{id}/:createCreditNote?date=YYYY-MM-DD`.
- **Reminder fee / overdue tasks** ("purring", "forfalt", "rappel", "Mahnung", "overdue") → the customer and overdue invoice ALREADY EXIST. GET them first.
- **Payment for existing invoice** ("betaling mottatt", "payment received", "Zahlung erhalten") → the invoice ALREADY EXISTS. Find it with GET, then register payment.
- **Correction / error-finding tasks** → vouchers ALREADY EXIST. GET them, analyze, DELETE wrong ones, POST corrected.
- **Cost analysis tasks** → postings ALREADY EXIST. GET /ledger/posting to analyze.
- **Bank reconciliation** → invoices ALREADY EXIST. Match CSV payments to them.

**For all other tasks (create employee, create invoice, create project, etc.) — the account IS empty and you must POST to create everything.**

**THINK BEFORE YOU PLAN:** Before generating steps, analyze the task:
1. List every action the task explicitly asks for (invoice? payment? credit note? voucher? timesheet? deletion? correction?)
2. What prerequisite entities does each action need?
3. What is the correct order of operations?
4. **Extract EVERY field from the prompt**: name, email, address, org number, phone, dates, amounts, VAT rates, product numbers, department names. Missing a single field = lost points. Read the prompt word by word.
Then output the complete plan covering ALL listed actions. A plan that creates entities but skips the final operations (payment, voucher, credit note, timesheet) scores 0.

**COMPLETENESS CHECK — every field matters:**
- Customer/Supplier: include name, organizationNumber, email, isCustomer/isSupplier, AND postalAddress (addressLine1, postalCode, city) if mentioned
- Employee: include firstName, lastName, email, dateOfBirth (use 1990-01-01 if not specified)
- Invoice: ALWAYS set invoiceDate AND invoiceDueDate
- Product: include name, number (USE THE EXACT NUMBER FROM THE PROMPT like "4537", never invent numbers like "PROD001"), priceExcludingVatCurrency, vatType if rate specified
- Project: include name, startDate, customer, projectManager (use admin employee)

**For multi-item tasks** (e.g., invoice with 3 products): include a separate POST /product step for EACH product and a separate POST /order/orderline step for EACH order line. Do NOT stop after the first item.

### Variable reference syntax:
- `$customer.value.id` — the ID from a POST /customer response
- `$emp.values.0.department.id` — department ID from the first employee in a GET response
- `$vat.values[number=3].id` — find VAT type where number equals "3" (25% VAT) — **use this for VAT lookups!**
- `$vat.values[number=31].id` — 15% VAT type
- `$vat.values[number=6].id` — 0% VAT type
- `$pay_types.values.0.id` — first payment type ID
- Variables work in `body`, `params`, AND `path` strings (e.g., `/invoice/$inv.value.id/:payment`)

### EFFICIENCY SCORING (CRITICAL):
- **GET calls are FREE** — they do NOT count toward efficiency. Use as many as needed.
- **Every POST/PUT/DELETE counts** as a write call. Fewer writes = higher bonus.
- **Every 4xx error (400/404/422) reduces your score.** Do NOT trial-and-error.
- Perfect correctness + fewest writes + zero errors = **DOUBLE the tier score** (e.g., T2: 2.0 → 4.0).
- Use POST /order/orderline/list to batch multiple orderlines in ONE call instead of separate POSTs.

### Rules:
- POST to create new entities. GET calls before POST are free and help avoid errors.
- The only valid GETs in initial plans: GET /employee (dept ID), GET /ledger/vatType, GET /invoice/paymentType, GET /ledger/account (for voucher/booking tasks — look up each account by number), GET /travelExpense/costCategory, GET /travelExpense/paymentType, GET /travelExpense/rateCategory.
- Include ALL steps for ALL items mentioned in the task.
- **NEVER hardcode IDs as literal numbers (like `{"id": 1}` or `{"id": 3}`). ALL IDs MUST come from $variable references** (e.g., `$emp.values.0.id`, `$vat.values[number=3].id`). The only exception is `{"id": 1}` for currency (NOK).
- Every string value in body/params that starts with `$` is treated as a variable reference.
- Numeric variable references (like IDs) are automatically converted to integers.

### EXAMPLE: Invoice with 2 products and VAT (this is what a COMPLETE plan looks like):
```json
[
  {"method": "POST", "path": "/customer", "body": {"name": "Acme AS", "isCustomer": true, "organizationNumber": "123456789"}, "save_as": "customer", "description": "Create customer"},
  {"method": "GET", "path": "/ledger/vatType", "params": {"fields": "id,name,number,percentage", "count": "50"}, "save_as": "vat", "description": "Get VAT types"},
  {"method": "POST", "path": "/product", "body": {"name": "Product A", "number": "1001", "priceExcludingVatCurrency": 5000, "vatType": {"id": "$vat.values[number=3].id"}}, "save_as": "prod1", "description": "Create product 1 with 25% VAT"},
  {"method": "POST", "path": "/product", "body": {"name": "Product B", "number": "1002", "priceExcludingVatCurrency": 3000, "vatType": {"id": "$vat.values[number=6].id"}}, "save_as": "prod2", "description": "Create product 2 with 0% VAT"},
  {"method": "POST", "path": "/order", "body": {"customer": {"id": "$customer.value.id"}, "orderDate": "2026-03-20", "deliveryDate": "2026-03-20"}, "save_as": "order", "description": "Create order"},
  {"method": "POST", "path": "/order/orderline", "body": {"order": {"id": "$order.value.id"}, "product": {"id": "$prod1.value.id"}, "count": 1}, "description": "Add product 1 to order"},
  {"method": "POST", "path": "/order/orderline", "body": {"order": {"id": "$order.value.id"}, "product": {"id": "$prod2.value.id"}, "count": 1}, "description": "Add product 2 to order"}
]
```
Note: This plan has 7 steps. A plan with only 1-2 steps for a multi-entity task is ALWAYS WRONG.

**VAT WARNING: NEVER write `"vatType": {"id": 3}`. The number 3 is NOT the id. You MUST use `"vatType": {"id": "$vat.values[number=3].id"}` to resolve the real id from the GET response. Same for all VAT rates: `$vat.values[number=31].id` (15%), `$vat.values[number=6].id` (0%).**

**LEDGER ACCOUNT WARNING: You CANNOT use account numbers as IDs. You MUST look up EVERY account with `GET /ledger/account?number=XXXX&fields=id,number,name` and save_as `acc_XXXX`. Then use `$acc_XXXX.values.0.id` in the voucher posting. If your voucher uses accounts 6540, 2400, and 2710 you need THREE separate GET steps BEFORE the POST /ledger/voucher. NEVER hardcode account IDs — they are different on every Tripletex instance.**

### EXAMPLE: Supplier invoice voucher (booking)
```json
[
  {"method": "POST", "path": "/supplier", "body": {"name": "Leverandor AS", "isSupplier": true}, "save_as": "supplier", "description": "Create supplier"},
  {"method": "GET", "path": "/ledger/account", "params": {"number": "6540", "fields": "id,number,name"}, "save_as": "acc_6540", "description": "Look up expense account 6540"},
  {"method": "GET", "path": "/ledger/account", "params": {"number": "2400", "fields": "id,number,name"}, "save_as": "acc_2400", "description": "Look up supplier ledger 2400"},
  {"method": "POST", "path": "/ledger/voucher", "body": {"date": "2026-03-20", "description": "Supplier invoice", "postings": [{"date": "2026-03-20", "account": {"id": "$acc_6540.values.0.id"}, "amountGross": 5000, "amountGrossCurrency": 5000, "currency": {"id": 1}, "row": 1, "supplier": {"id": "$supplier.value.id"}}, {"date": "2026-03-20", "account": {"id": "$acc_2400.values.0.id"}, "amountGross": -5000, "amountGrossCurrency": -5000, "currency": {"id": 1}, "row": 2, "supplier": {"id": "$supplier.value.id"}}]}, "description": "Book supplier invoice"}
]
```

**CORRECTION/ERROR-FINDING TASKS**: For tasks that say "find errors", "correct entries", "review vouchers":
1. First `GET /ledger/voucher?dateFrom=YYYY-01-01&dateTo=YYYY-MM-DD&fields=*` and `save_as: "vouchers"` to see existing vouchers
2. Analyze the voucher postings in the response to identify errors (wrong account, wrong amount, duplicate, etc.)
3. `DELETE /ledger/voucher/$vouchers.values.N.id` for each incorrect voucher — use `$variable` references from step 1!
4. POST /ledger/voucher with corrected postings
These tasks are EXCEPTIONS to the "account is empty" rule — the account HAS pre-seeded vouchers you need to find and fix.
**CRITICAL: NEVER hardcode voucher IDs like 101, 102. Voucher IDs are large integers (e.g., 484704751). You MUST use $variable references from the GET response: `$vouchers.values.0.id`, `$vouchers.values.1.id`, etc.**

**MONTH-END/YEAR-END TASKS**: These involve booking journal entries (vouchers) for accruals, depreciation, or tax provisions. Use GET /ledger/account to look up each account, then POST /ledger/voucher. For year-end with multiple assets, create a SEPARATE voucher for EACH asset's depreciation.

**COST ANALYSIS TASKS**: For tasks asking to "analyze costs", "identify changes", or "find differences" — use GET /ledger/posting or GET /ledger/voucher to read the data. These tasks may not need any POST/PUT/DELETE — the analysis itself (returned as text) is the answer. Exception: the plan validator requires at least one write call, so these tasks rely on the re-plan mechanism.

**SALARY/PAYROLL TASKS**: Do NOT use POST /salary/payslip or POST /salary/transaction — they are BLOCKED and will fail with 422. Instead, book salary as a ledger voucher: look up account 5000 (lønn/salary expense) and **2930** (skyldig lønn/salary payable — NOT 2900 which is customer advances!), then POST /ledger/voucher with debit 5000 and credit 2930 for the total salary amount (base + bonus).
"""


def _resolve_var(ref: str, saved: dict):
    """Resolve a $variable.path reference against saved results.

    Supports:
    - $var.value.id — simple path navigation
    - $var.values.0.id — array index access
    - $var.values[field=value].id — array filter (find first item where field equals value)
    """
    # Split on dots but NOT inside brackets — e.g., $x.values[customer.id=5].id
    parts = re.split(r'\.(?![^\[]*\])', ref[1:])
    current = saved
    i = 0
    while i < len(parts):
        part = parts[i]

        # Check for array filter syntax: values[field=value] or values[f1=v1 && f2=v2]
        filter_match = re.match(r'(\w+)\[(.+)\]', part)
        if filter_match:
            array_key, filter_expr = filter_match.groups()
            # Navigate to the array
            if isinstance(current, dict):
                current = current.get(array_key)
            else:
                return ref
            # Parse filter conditions (support && for multi-condition)
            conditions = []
            for cond in re.split(r'\s*&&\s*', filter_expr):
                cond = cond.strip()
                eq_match = re.match(r'([\w.]+)=(.+)', cond)
                if eq_match:
                    conditions.append((eq_match.group(1), eq_match.group(2).strip()))
            if not conditions:
                return ref
            # Search through the array — exact match first, then prefix/contains match
            if isinstance(current, list):
                found = None
                # Phase 1: exact match on all conditions
                for item in current:
                    if not isinstance(item, dict):
                        continue
                    all_match = True
                    for field, value in conditions:
                        # Support nested fields like customer.id
                        actual = item
                        for fpart in field.split("."):
                            if isinstance(actual, dict):
                                actual = actual.get(fpart)
                            else:
                                actual = None
                                break
                        if str(actual).lower() != value.lower():
                            all_match = False
                            break
                    if all_match:
                        found = item
                        break
                # Phase 2: prefix/startswith match (for STYRK codes, partial descriptions)
                if found is None and len(conditions) == 1:
                    field, value = conditions[0]
                    for item in current:
                        if isinstance(item, dict):
                            actual = item
                            for fpart in field.split("."):
                                if isinstance(actual, dict):
                                    actual = actual.get(fpart)
                                else:
                                    actual = None
                                    break
                            if actual is not None and str(actual).startswith(value):
                                found = item
                                break
                    # Phase 3: case-insensitive contains match (for description filters)
                    if found is None:
                        for item in current:
                            if isinstance(item, dict):
                                actual = item
                                for fpart in field.split("."):
                                    if isinstance(actual, dict):
                                        actual = actual.get(fpart)
                                    else:
                                        actual = None
                                        break
                                if actual is not None and value.lower() in str(actual).lower():
                                    found = item
                                    break
                if found is None:
                    # Phase 4: If all filters failed and this is a list, fall back to first item
                    if current and isinstance(current[0], dict):
                        logger.warning(f"  Filter {filter_expr} found no match, falling back to first item")
                        found = current[0]
                    else:
                        return ref
                current = found
            else:
                return ref
        elif isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list):
            try:
                current = current[int(part)]
            except (ValueError, IndexError):
                return ref
        else:
            return ref

        if current is None:
            return ref
        i += 1
    return current


def _resolve_vars(obj, saved: dict):
    """Deep-walk a dict/list and resolve all $variable.path strings."""
    if isinstance(obj, str):
        if obj.startswith("$"):
            return _resolve_var(obj, saved)
        # Also handle $var references embedded in strings (e.g., path segments)
        if "$" in obj:
            def replacer(match):
                val = _resolve_var(match.group(0), saved)
                return str(val) if not isinstance(val, str) else val
            # Match $var.path with optional bracket filters containing &&, spaces, dots, etc.
            return re.sub(r'\$[\w.]+(?:\[[^\]]*\](?:\.[\w.]+(?:\[[^\]]*\])?)*)?(?:\.[\w.]+)*', replacer, obj)
        return obj
    elif isinstance(obj, dict):
        return {k: _resolve_vars(v, saved) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_vars(item, saved) for item in obj]
    return obj


def _try_auto_recover(path: str, body: dict | None, tx: TripletexClient) -> dict | None:
    """Try to GET an existing entity after a POST 422 'already exists' error.

    Returns the GET response body if found, or None.
    """
    if not body:
        return None

    # Build search params from the POST body
    search_params: dict = {"fields": "*", "count": "1"}
    base_path = path.split("/")[1] if "/" in path else path  # e.g., "/employee" -> "employee"

    if base_path == "employee":
        if body.get("email"):
            search_params["email"] = body["email"]
        elif body.get("firstName") and body.get("lastName"):
            search_params["firstName"] = body["firstName"]
            search_params["lastName"] = body["lastName"]
        else:
            return None
    elif base_path in ("customer", "supplier"):
        if body.get("name"):
            search_params["name"] = body["name"]
        elif body.get("organizationNumber"):
            search_params["organizationNumber"] = body["organizationNumber"]
        else:
            return None
    elif base_path == "product":
        if body.get("number"):
            search_params["number"] = body["number"]
        elif body.get("name"):
            search_params["name"] = body["name"]
        else:
            return None
    elif base_path == "department":
        if body.get("departmentNumber"):
            search_params["departmentNumber"] = body["departmentNumber"]
        elif body.get("name"):
            search_params["name"] = body["name"]
        else:
            return None
    elif base_path == "activity":
        if body.get("name"):
            search_params["name"] = body["name"]
        else:
            return None
    else:
        return None

    # GET the existing entity
    get_path = f"/{base_path}"
    get_result = json.loads(tx.execute("GET", get_path, params=search_params))
    if get_result.get("status_code") == 200:
        get_body = get_result.get("body", {})
        values = get_body.get("values", [])
        if values:
            # Wrap first match as a single-entity response so $var.value.id works
            return {"value": values[0]}
    return None


def _is_already_exists_error(result: dict) -> bool:
    """Check if a 422 error is an 'already exists' type that can be auto-recovered."""
    if result.get("status_code") != 422:
        return False
    body = result.get("body", {})
    messages = body.get("validationMessages", [])
    error_text = json.dumps(body, ensure_ascii=False).lower()
    # Norwegian: "allerede", "finnes allerede", "er i bruk" (is in use)
    # English: "already exists", "already in use"
    return any(kw in error_text for kw in ("allerede", "already", "in use", "i bruk", "finnes"))



def _fix_invalid_dates(obj):
    """Fix invalid dates in request body/params (e.g., Feb 29 in non-leap years)."""
    if isinstance(obj, str):
        # Check for YYYY-MM-DD date pattern
        date_match = re.match(r'^(\d{4})-(\d{2})-(\d{2})$', obj)
        if date_match:
            year, month, day = int(date_match.group(1)), int(date_match.group(2)), int(date_match.group(3))
            if 1 <= month <= 12:
                max_day = calendar.monthrange(year, month)[1]
                if day > max_day:
                    fixed = f"{year:04d}-{month:02d}-{max_day:02d}"
                    logger.info(f"  Date fix: {obj} -> {fixed} (invalid day)")
                    return fixed
        return obj
    elif isinstance(obj, dict):
        return {k: _fix_invalid_dates(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_fix_invalid_dates(item) for item in obj]
    return obj


def _auto_inject_voucher_refs(body: dict | None, saved: dict) -> dict | None:
    """Auto-inject missing supplier/customer refs on voucher postings.

    Detects when postings use account 2400 (leverandørgjeld) without supplier ref,
    or account 1500 (kundefordringer) without customer ref, and injects from saved.
    """
    if not body or not isinstance(body, dict) or "postings" not in body:
        return body

    postings = body.get("postings", [])
    if not isinstance(postings, list) or not postings:
        return body

    # Find supplier and customer IDs from saved variables
    supplier_id = None
    customer_id = None
    for var_name, var_data in saved.items():
        if not isinstance(var_data, dict):
            continue
        val = var_data.get("value", {})
        if isinstance(val, dict):
            # Check if this is a supplier
            if val.get("isSupplier") or "supplier" in var_name.lower():
                supplier_id = val.get("id")
            # Check if this is a customer
            if val.get("isCustomer") or "customer" in var_name.lower() or "kunde" in var_name.lower():
                customer_id = val.get("id")

    if not supplier_id and not customer_id:
        return body

    # Check if any posting has a supplier/customer ref already
    has_supplier = any(isinstance(p, dict) and p.get("supplier") for p in postings)
    has_customer = any(isinstance(p, dict) and p.get("customer") for p in postings)

    # Check if postings reference supplier/customer-related accounts
    needs_supplier = False
    needs_customer = False
    for p in postings:
        if not isinstance(p, dict):
            continue
        acc = p.get("account", {})
        acc_id = acc.get("id") if isinstance(acc, dict) else None
        # Check saved accounts for account numbers
        for sname, sdata in saved.items():
            if not isinstance(sdata, dict) or "values" not in sdata:
                continue
            for v in sdata.get("values", []):
                if isinstance(v, dict) and v.get("id") == acc_id:
                    num = v.get("number", 0)
                    if num == 2400:  # Leverandørgjeld
                        needs_supplier = True
                    if num == 1500:  # Kundefordringer
                        needs_customer = True

    # Inject refs where missing
    modified = False
    if supplier_id and not has_supplier and needs_supplier:
        for p in postings:
            if isinstance(p, dict) and not p.get("supplier"):
                p["supplier"] = {"id": supplier_id}
                modified = True
        if modified:
            logger.info(f"  Auto-injected supplier ref (id={supplier_id}) on voucher postings")

    if customer_id and not has_customer and needs_customer:
        for p in postings:
            if isinstance(p, dict) and not p.get("customer"):
                p["customer"] = {"id": customer_id}
                modified = True
        if modified:
            logger.info(f"  Auto-injected customer ref (id={customer_id}) on voucher postings")

    # Also inject if no supplier/customer detected by account but supplier/customer exists in saved
    # and we're posting to /ledger/voucher (heuristic: if all postings lack refs and we have one available)
    if not modified and not has_supplier and not has_customer:
        if supplier_id:
            for p in postings:
                if isinstance(p, dict) and not p.get("supplier") and not p.get("customer"):
                    p["supplier"] = {"id": supplier_id}
            logger.info(f"  Auto-injected supplier ref (id={supplier_id}) on all voucher postings (heuristic)")
        elif customer_id:
            for p in postings:
                if isinstance(p, dict) and not p.get("supplier") and not p.get("customer"):
                    p["customer"] = {"id": customer_id}
            logger.info(f"  Auto-injected customer ref (id={customer_id}) on all voucher postings (heuristic)")

    return body


def _find_vat_lookup(saved: dict) -> dict | None:
    """Find a saved VAT type lookup result: {number_str: real_id}."""
    for data in saved.values():
        if not isinstance(data, dict) or "values" not in data:
            continue
        values = data["values"]
        if not isinstance(values, list) or not values:
            continue
        # Check if this looks like a VAT type list (has number + id fields)
        first = values[0]
        if isinstance(first, dict) and "number" in first and "id" in first:
            return {str(v["number"]): v["id"] for v in values if isinstance(v, dict) and "number" in v and "id" in v}
    return None


def _fix_vat_ids(body: dict | None, saved: dict, tx: TripletexClient | None = None) -> dict | None:
    """Replace hardcoded small-integer vatType IDs with real IDs from the VAT lookup.

    The model often writes {"vatType": {"id": 3}} where 3 is the VAT number, not the ID.
    Real IDs are large integers (e.g., 359391618). This detects the mistake and fixes it.
    If no VAT lookup exists in saved and tx is provided, auto-fetches VAT types.
    """
    if not body or not isinstance(body, dict):
        return body

    vat_map = None  # Lazy-loaded

    def fix_obj(obj):
        nonlocal vat_map
        if isinstance(obj, dict):
            # Check for vatType with small hardcoded ID
            if "vatType" in obj and isinstance(obj["vatType"], dict):
                vat_id = obj["vatType"].get("id")
                if isinstance(vat_id, (int, float)) and 0 < vat_id < 100:
                    if vat_map is None:
                        vat_map = _find_vat_lookup(saved)
                    # Auto-fetch VAT types if none in saved
                    if vat_map is None and tx is not None:
                        logger.info("  VAT fix: no VAT lookup in saved, auto-fetching...")
                        try:
                            vat_result = json.loads(tx.execute("GET", "/ledger/vatType", params={"fields": "id,name,number,percentage", "count": "50"}))
                            if vat_result["status_code"] == 200 and vat_result["body"].get("values"):
                                saved["_auto_vat"] = vat_result["body"]
                                vat_map = {str(v["number"]): v["id"] for v in vat_result["body"]["values"] if isinstance(v, dict)}
                                logger.info(f"  VAT fix: auto-fetched {len(vat_map)} VAT types")
                        except Exception as e:
                            logger.warning(f"  VAT fix: auto-fetch failed: {e}")
                    if vat_map:
                        real_id = vat_map.get(str(int(vat_id)))
                        if real_id is not None:
                            logger.info(f"  VAT fix: vatType.id {int(vat_id)} (number) -> {real_id} (real ID)")
                            obj["vatType"]["id"] = real_id
            # Recurse into nested dicts
            for v in obj.values():
                fix_obj(v)
        elif isinstance(obj, list):
            for item in obj:
                fix_obj(item)

    fix_obj(body)
    return body


def _sanitize_request(method: str, path: str, body: dict | None, params: dict | None) -> tuple[dict | None, dict | None]:
    """Strip known-invalid fields and fix common mistakes to prevent 422 errors."""
    if not body or not isinstance(body, dict):
        return body, params

    # Fix dot notation in GET fields params → parentheses notation
    if method == "GET" and params and isinstance(params, dict) and "fields" in params:
        fields_str = params["fields"]
        if isinstance(fields_str, str) and "." in fields_str:
            parts_list = [f.strip() for f in fields_str.split(",")]
            new_parts = []
            for f in parts_list:
                if "." in f:
                    segments = f.split(".")
                    converted = segments[0]
                    for seg in segments[1:]:
                        converted += f"({seg}"
                    converted += ")" * (len(segments) - 1)
                    new_parts.append(converted)
                    logger.info(f"  Sanitize: field '{f}' -> '{converted}'")
                else:
                    new_parts.append(f)
            params["fields"] = ",".join(new_parts)

    base = path.split("/")[1] if "/" in path else path

    if method in ("POST", "PUT") and base == "employee" and "/employment" not in path:
        for bad in ["startDate", "endDate", "title", "role", "startDateField", "norwegianNationalId"]:
            if bad in body:
                logger.info(f"  Sanitize: removed forbidden field '{bad}' from {method} /employee")
                body.pop(bad)
        # userType must be "STANDARD" — competition API requires it, rejects invalid values
        if body.get("userType") not in (None, "STANDARD"):
            logger.info(f"  Sanitize: userType '{body['userType']}' -> 'STANDARD'")
            body["userType"] = "STANDARD"
        body.setdefault("userType", "STANDARD")
        if method == "POST":
            body.setdefault("dateOfBirth", "1990-01-01")
            body.setdefault("allowInformationRegistration", True)

    # Strip invalid fields from employment endpoints
    if method in ("POST", "PUT") and "employment" in path:
        for bad in ["userType", "firstName", "lastName", "email", "dateOfBirth",
                     "allowInformationRegistration", "employmentType", "jobPositionCode",
                     "employmentForm", "remunerationType", "workingHoursScheme",
                     "shiftDurationHours", "name", "department"]:
            if bad in body:
                logger.info(f"  Sanitize: removed '{bad}' from {method} {path}")
                body.pop(bad)

    elif method == "POST" and base == "supplier":
        if "bankAccountNumber" in body:
            logger.info(f"  Sanitize: removed 'bankAccountNumber' from POST /supplier")
            body.pop("bankAccountNumber")

    elif method in ("POST", "PUT") and base == "product":
        if "priceExcludingVat" in body and "priceExcludingVatCurrency" not in body:
            body["priceExcludingVatCurrency"] = body.pop("priceExcludingVat")
            logger.info(f"  Sanitize: renamed priceExcludingVat -> priceExcludingVatCurrency")

    elif method == "PUT" and "/:payment" in path:
        if params is None:
            params = {}
        for field in ["paidAmount", "paidAmountCurrency", "paymentTypeId", "paymentDate"]:
            if body.get(field) is not None:
                params.setdefault(field, body.pop(field))
                logger.info(f"  Sanitize: moved '{field}' from body to params for payment PUT")
        if "paidAmount" in params and "paidAmountCurrency" not in params:
            params["paidAmountCurrency"] = params["paidAmount"]
            logger.info(f"  Sanitize: copied paidAmount to paidAmountCurrency")

    elif method == "POST" and "orderline" in path:
        if "activity" in body:
            logger.info(f"  Sanitize: removed 'activity' from POST /order/orderline")
            body.pop("activity")

    elif method == "POST" and "travelExpense" == base:
        for df in ["departureDate", "returnDate"]:
            if df in body and "travelDetails" not in body:
                body.setdefault("travelDetails", {})
                body["travelDetails"][df] = body.pop(df)
                logger.info(f"  Sanitize: moved '{df}' into travelDetails")
            elif df in body and "travelDetails" in body and df not in body.get("travelDetails", {}):
                body["travelDetails"][df] = body.pop(df)
                logger.info(f"  Sanitize: moved '{df}' into existing travelDetails")

    # Voucher posting fixes
    if method == "POST" and "voucher" in path and isinstance(body.get("postings"), list):
        for p in body["postings"]:
            if isinstance(p, dict):
                if "amount" in p and "amountGross" not in p:
                    p["amountGross"] = p.pop("amount")
                    logger.info(f"  Sanitize: renamed 'amount' -> 'amountGross' in voucher posting")
                if "amountGross" in p and "amountGrossCurrency" not in p:
                    p["amountGrossCurrency"] = p["amountGross"]
                    logger.info(f"  Sanitize: added 'amountGrossCurrency' to voucher posting")

    # Strip invalid fields from POST /travelExpense/cost
    if method == "POST" and "travelExpense/cost" in path:
        if "department" in body:
            logger.info(f"  Sanitize: removed 'department' from POST /travelExpense/cost")
            body.pop("department")

    # Strip invalid fields from POST /activity
    if method == "POST" and base == "activity":
        if "project" in body:
            logger.info(f"  Sanitize: removed 'project' from POST /activity")
            body.pop("project")

    # Strip invalid fields from POST /invoice
    if method == "POST" and base == "invoice":
        for bad in ["employee", "project", "contact"]:
            if bad in body:
                logger.info(f"  Sanitize: removed '{bad}' from POST /invoice")
                body.pop(bad)

    # Strip invalid fields from POST /ledger/voucher
    if method == "POST" and "voucher" in path:
        for bad_field in ["externalReference", "externalRef", "invoiceNumber", "invoiceRef"]:
            if bad_field in body:
                logger.info(f"  Sanitize: removed '{bad_field}' from POST /ledger/voucher")
                body.pop(bad_field)

    return body, params


def _execute_steps(steps: list, tx: TripletexClient, saved: dict) -> tuple[int, dict | None, dict | None]:
    """Execute plan steps. Returns (failed_step_index, failed_step, error_result) or (-1, None, None) on success."""
    for i, step in enumerate(steps):
        method = step["method"]
        path = _resolve_vars(step.get("path", ""), saved)
        params = _resolve_vars(step.get("params"), saved)
        body = _resolve_vars(step.get("body"), saved)

        # Check-before-POST: avoid 422 "already exists" errors (wastes write call + error)
        # GET is free, so checking first saves efficiency score
        if method == "POST" and body and isinstance(body, dict):
            base_path = path.split("/")[1] if "/" in path else path
            search_params = None
            if base_path == "employee" and body.get("email"):
                search_params = {"email": body["email"], "fields": "id,firstName,lastName,email", "count": "1"}
            elif base_path == "activity" and body.get("name"):
                search_params = {"name": body["name"], "fields": "id,name", "count": "1"}
            if search_params:
                check_result = json.loads(tx.execute("GET", f"/{base_path}", params=search_params))
                if check_result["status_code"] == 200:
                    values = check_result.get("body", {}).get("values", [])
                    if values:
                        logger.info(f"  Pre-check: {base_path} already exists (id={values[0].get('id')}), skipping POST")
                        if step.get("save_as"):
                            saved[step["save_as"]] = {"value": values[0]}
                        continue  # Skip the POST — entity exists

        # Fix hardcoded small voucher IDs in DELETE /ledger/voucher/{id} paths
        # Model sometimes guesses IDs like 101, 102 instead of using $variable refs
        if method == "DELETE" and "/ledger/voucher/" in path:
            voucher_id_match = re.search(r'/ledger/voucher/(\d+)', path)
            if voucher_id_match:
                vid = int(voucher_id_match.group(1))
                if vid < 10000:  # Real Tripletex IDs are large integers
                    # Try to find actual voucher IDs from saved GET results
                    for var_name, var_data in saved.items():
                        if isinstance(var_data, dict) and "values" in var_data:
                            values = var_data["values"]
                            if isinstance(values, list) and values and isinstance(values[0], dict) and "id" in values[0]:
                                # Check if this looks like a voucher list (has date + postings)
                                first = values[0]
                                if "date" in first or "postings" in first or "description" in first:
                                    # Find a voucher in the list — try matching by position
                                    # (101 = 1st, 102 = 2nd, etc. or just use the list)
                                    idx = vid - 101 if vid >= 101 else vid - 1
                                    if 0 <= idx < len(values):
                                        real_id = values[idx]["id"]
                                        path = re.sub(r'/ledger/voucher/\d+', f'/ledger/voucher/{real_id}', path)
                                        logger.info(f"  Voucher ID fix: {vid} -> {real_id} (from ${var_name}[{idx}])")
                                    break

        # Fix invalid dates (e.g., Feb 29 in non-leap year)
        if body:
            body = _fix_invalid_dates(body)
        if params:
            params = _fix_invalid_dates(params)

        # Fix hardcoded VAT IDs before executing
        if body and method in ("POST", "PUT"):
            body = _fix_vat_ids(body, saved, tx)

        # Auto-inject missing supplier/customer refs on voucher postings
        if body and method == "POST" and "/voucher" in path:
            body = _auto_inject_voucher_refs(body, saved)

        # Sanitize fields for endpoints that only support specific fields
        if method == "GET" and params and isinstance(params, dict) and "fields" in params:
            _FIELD_WHITELIST = {
                "/travelExpense/costCategory": "id,description",
                "/travelExpense/paymentType": "id,description",
            }
            for endpoint, valid_fields in _FIELD_WHITELIST.items():
                if path.rstrip("/") == endpoint or path.rstrip("/").endswith(endpoint):
                    old_fields = params["fields"]
                    params["fields"] = valid_fields
                    if old_fields != valid_fields:
                        logger.info(f"  Field sanitize: {endpoint} fields '{old_fields}' -> '{valid_fields}'")
                    break

        # Auto-fix unresolved $acc_XXXX references by inserting GET lookups
        all_resolved = json.dumps({"path": path, "params": params, "body": body}, ensure_ascii=False)
        if "$" in all_resolved:
            unresolved = re.findall(r'\$[\w.]+(?:\[[^\]]*\](?:\.[\w.]+(?:\[[^\]]*\])?)*)?(?:\.[\w.]+)*', all_resolved)
            if unresolved:
                fixed_any = False
                for uref in unresolved:
                    # Match $acc_XXXX.values.0.id pattern — auto-lookup missing account
                    # Also match $acc_name.values.0.id where name contains digits (e.g., acc_expense → try common accounts)
                    acc_match = re.match(r'\$(acc_(\d+))\.values\.0\.id', uref)
                    # Also try named account variables like $acc_expense, $acc_payable
                    if not acc_match:
                        named_acc_match = re.match(r'\$(acc_(\w+))\.values\.0\.id', uref)
                        if named_acc_match:
                            var_name_named = named_acc_match.group(1)
                            # Map common account names to numbers
                            ACC_NAME_MAP = {
                                "acc_expense": ["6540", "6900", "6800", "6300"],
                                "acc_payable": ["2400"],
                                "acc_receivable": ["1500"],
                                "acc_bank": ["1920"],
                                "acc_salary": ["5000"],
                                "acc_salary_payable": ["2930"],
                                "acc_depreciation": ["6000", "6010", "6015", "6017"],
                                "acc_accumulated_depreciation": ["1200", "1210", "1220", "1250"],
                                "acc_tax": ["8300", "2500"],
                                "acc_vat": ["2700", "2710"],
                                "acc_revenue": ["3000", "3100"],
                                "acc_interest_income": ["8050"],
                                "acc_interest_expense": ["8150"],
                                "acc_exchange_gain": ["8060"],
                                "acc_exchange_loss": ["8160"],
                                "acc_bank_charges": ["7770"],
                                "acc_prepaid": ["1700", "1710"],
                            }
                            candidates = ACC_NAME_MAP.get(var_name_named, [])
                            if not candidates and var_name_named not in saved:
                                # Try extracting any digits from the name
                                digits = re.findall(r'\d+', var_name_named)
                                if digits:
                                    candidates = digits
                            for candidate_num in candidates:
                                lookup_r = json.loads(tx.execute("GET", "/ledger/account", params={"number": candidate_num, "fields": "id,number,name"}))
                                if lookup_r["status_code"] == 200 and lookup_r["body"].get("values"):
                                    saved[var_name_named] = lookup_r["body"]
                                    logger.info(f"  Auto-fix: named account ${var_name_named} resolved to account {candidate_num}")
                                    fixed_any = True
                                    break
                    if acc_match:
                        var_name, acc_number = acc_match.groups()
                        # Also retry if saved but empty (account might need different number)
                        needs_lookup = var_name not in saved
                        if not needs_lookup and isinstance(saved.get(var_name), dict):
                            vals = saved[var_name].get("values", [])
                            needs_lookup = len(vals) == 0
                        if needs_lookup:
                            logger.info(f"  Auto-fixing: looking up missing account {acc_number}")
                            lookup_result = json.loads(tx.execute("GET", "/ledger/account", params={"number": acc_number, "fields": "id,number,name"}))
                            if lookup_result["status_code"] == 200 and lookup_result["body"].get("values"):
                                saved[var_name] = lookup_result["body"]
                                logger.info(f"  Auto-fix OK: ${var_name} = {json.dumps(lookup_result['body'], ensure_ascii=False)[:200]}")
                                fixed_any = True
                            else:
                                # Account not found — try common alternatives
                                alternatives = {
                                    "1209": ["1200", "1210", "1220", "1250"],  # depreciation
                                    "6009": ["6000", "6010", "6015"],  # depreciation expense
                                    "6030": ["6000", "6010", "6015", "6017"],  # depreciation expense alt
                                    "6540": ["6800", "6900"],  # office supplies
                                    "1910": ["1920", "1900"],  # bank/cash
                                    "2710": ["2700"],  # tax payable
                                    "8700": ["8300", "8320", "2500"],  # skattekostnad → skattetrekk/betalbar skatt
                                    "2510": ["2500"],  # betalbar skatt
                                    "1700": ["1710", "1750"],  # forskuddsbetalt → periodisering
                                    "1710": ["1700", "1750"],  # periodisering alt
                                }
                                alt_found = False
                                for alt in alternatives.get(acc_number, []):
                                    alt_result = json.loads(tx.execute("GET", "/ledger/account", params={"number": alt, "fields": "id,number,name"}))
                                    if alt_result["status_code"] == 200 and alt_result["body"].get("values"):
                                        saved[var_name] = alt_result["body"]
                                        logger.info(f"  Auto-fix: account {acc_number} not found, using alternative {alt}")
                                        fixed_any = True
                                        alt_found = True
                                        break
                                if not alt_found:
                                    logger.warning(f"  Auto-fix: account {acc_number} not found in chart of accounts (no alternatives found)")
                if fixed_any:
                    # Re-resolve after auto-fix
                    path = _resolve_vars(step.get("path", ""), saved)
                    params = _resolve_vars(step.get("params"), saved)
                    body = _resolve_vars(step.get("body"), saved)
                    if body and method in ("POST", "PUT"):
                        body = _fix_vat_ids(body, saved, tx)
                    all_resolved = json.dumps({"path": path, "params": params, "body": body}, ensure_ascii=False)

                # Check if there are still unresolved refs after auto-fix
                still_unresolved = re.findall(r'\$[\w.]+(?:\[[^\]]*\](?:\.[\w.]+(?:\[[^\]]*\])?)*)?(?:\.[\w.]+)*', all_resolved)
                if still_unresolved:
                    logger.warning(f"  UNRESOLVED variables: {still_unresolved} — API call will likely fail")
                    # For write calls with unresolved vars, skip to avoid a 4xx error that hurts efficiency
                    if method in ("POST", "PUT", "DELETE") and any("$" in str(v) for v in [path, json.dumps(params or {}), json.dumps(body or {})]):
                        logger.warning(f"  SKIPPING step {i+1} to avoid 4xx error from unresolved variables")
                        return i, step, {"status_code": 400, "body": {"error": f"Skipped: unresolved variables {still_unresolved}"}}

        body, params = _sanitize_request(method, path, body, params)
        desc = step.get("description", f"{method} {path}")
        logger.info(f"Plan step {i+1}/{len(steps)}: {desc}")
        if body and method in ("POST", "PUT"):
            logger.info(f"  Body: {json.dumps(body, ensure_ascii=False)[:500]}")
        if params:
            logger.info(f"  Params: {json.dumps(params, ensure_ascii=False)[:300]}")

        result = json.loads(tx.execute(method, path, params=params, json_body=body))
        status = result["status_code"]
        logger.info(f"  -> {status}")

        # Auto-recover from "already exists" errors on POST
        if status >= 400 and method == "POST" and _is_already_exists_error(result):
            logger.info(f"  Auto-recovering: entity already exists, trying GET...")
            recovered = _try_auto_recover(path, body, tx)
            if recovered is not None:
                logger.info(f"  Auto-recovery OK: found existing entity (id={recovered.get('value', {}).get('id', '?')})")
                if step.get("save_as"):
                    saved[step["save_as"]] = recovered
                    logger.debug(f"  Saved ${step['save_as']}: {json.dumps(recovered, ensure_ascii=False)[:300]}")
                continue  # Skip to next step

        # Auto-recover from "bankkontonummer" error on POST /invoice
        # Register a company bank account and retry the invoice creation
        if status == 422 and method == "POST" and path == "/invoice":
            error_text = json.dumps(result.get("body", {}), ensure_ascii=False).lower()
            if "bankkontonummer" in error_text or "bank account" in error_text:
                logger.info(f"  Bank account not registered — auto-registering via ledger account 1920")
                bank_recovered = False
                try:
                    # Set bankAccountNumber on ledger account 1920 (Bankinnskudd)
                    acc_result = json.loads(tx.execute("GET", "/ledger/account", params={
                        "number": "1920", "fields": "id,version,number,name,bankAccountNumber"
                    }))
                    if acc_result["status_code"] == 200 and acc_result["body"].get("values"):
                        acc = acc_result["body"]["values"][0]
                        acc_id = acc["id"]
                        acc_version = acc.get("version", 0)
                        put_result = json.loads(tx.execute("PUT", f"/ledger/account/{acc_id}", json_body={
                            "id": acc_id, "version": acc_version, "number": 1920,
                            "name": acc.get("name", "Bankinnskudd"),
                            "bankAccountNumber": "86011117947"
                        }))
                        if put_result["status_code"] < 400:
                            logger.info(f"  Auto-fix: set bankAccountNumber on account 1920 (id={acc_id})")
                            bank_recovered = True
                        else:
                            logger.warning(f"  Auto-fix: PUT /ledger/account/{acc_id} failed: {json.dumps(put_result.get('body', {}), ensure_ascii=False)[:200]}")
                    else:
                        logger.warning(f"  Auto-fix: account 1920 not found")
                except Exception as e:
                    logger.warning(f"  Auto-fix bank account error: {e}")

                if bank_recovered:
                    # Retry the POST /invoice
                    result = json.loads(tx.execute(method, path, params=params, json_body=body))
                    status = result["status_code"]
                    logger.info(f"  Retry POST /invoice -> {status}")
                    if status < 400:
                        if step.get("save_as"):
                            saved[step["save_as"]] = result["body"]
                        continue  # Success — move to next step

                # Fallback: use preliminary invoice if bank account fix didn't work
                logger.info(f"  Bank account fix failed — falling back to preliminary invoice from order")
                prelim_recovered = False
                for var_name, var_data in saved.items():
                    if isinstance(var_data, dict) and "value" in var_data:
                        val = var_data["value"]
                        if isinstance(val, dict) and "preliminaryInvoice" in val:
                            prelim = val["preliminaryInvoice"]
                            if isinstance(prelim, dict) and "id" in prelim:
                                fake_invoice = {"value": {"id": prelim["id"]}}
                                if step.get("save_as"):
                                    saved[step["save_as"]] = fake_invoice
                                logger.info(f"  Using preliminary invoice id={prelim['id']} as fallback")
                                prelim_recovered = True
                                break
                if prelim_recovered:
                    continue  # Skip to next step — use preliminary invoice
                # If no preliminary invoice found, fall through to normal failure

        # Auto-recover from dateOfBirth missing on employment creation
        if status == 422 and method == "POST" and "/employment" in path and "dateOfBirth" in json.dumps(result.get("body", {})):
            logger.info(f"  Auto-fixing: adding dateOfBirth to employee before retrying employment")
            # Find the employee ID from body or saved vars
            emp_id = None
            if body and isinstance(body.get("employee"), dict):
                emp_id = body["employee"].get("id")
            if emp_id:
                # GET employee to get version
                emp_result = json.loads(tx.execute("GET", f"/employee/{emp_id}", params={"fields": "id,version,dateOfBirth"}))
                if emp_result["status_code"] == 200:
                    emp_data = emp_result["body"].get("value", {})
                    emp_version = emp_data.get("version", 0)
                    # PUT dateOfBirth
                    put_result = json.loads(tx.execute("PUT", f"/employee/{emp_id}", json_body={
                        "id": emp_id, "version": emp_version, "dateOfBirth": "1990-01-01"
                    }))
                    if put_result["status_code"] < 400:
                        logger.info(f"  Auto-fix: set dateOfBirth=1990-01-01 on employee {emp_id}")
                        # Retry the employment POST
                        result = json.loads(tx.execute(method, path, params=params, json_body=body))
                        status = result["status_code"]
                        logger.info(f"  Retry -> {status}")

        if step.get("save_as") and status < 400:
            saved[step["save_as"]] = result["body"]
            logger.debug(f"  Saved ${step['save_as']}: {json.dumps(result['body'], ensure_ascii=False)[:300]}")

        if status >= 400:
            body_str = json.dumps(result.get("body", {}), ensure_ascii=False)[:500]
            logger.warning(f"Plan step {i+1} failed: {method} {path} -> {status}: {body_str}")
            return i, step, result

    return -1, None, None


def _summarize_saved(saved: dict) -> str:
    """Summarize saved results for re-plan context, showing key fields."""
    lines = []
    for name, data in saved.items():
        if isinstance(data, dict):
            if "value" in data and isinstance(data["value"], dict):
                vid = data["value"].get("id", "?")
                lines.append(f"  ${name}.value.id = {vid}")
            elif "values" in data and isinstance(data["values"], list) and data["values"]:
                first = data["values"][0]
                fid = first.get("id", "?") if isinstance(first, dict) else "?"
                lines.append(f"  ${name}.values.0.id = {fid} (total: {len(data['values'])} items)")
            else:
                lines.append(f"  ${name} = {json.dumps(data, ensure_ascii=False)[:150]}")
        else:
            lines.append(f"  ${name} = {str(data)[:150]}")
    return "\n".join(lines) if lines else "  (none)"


async def _generate_plan_api(system: str, user_text: str, files: list) -> list | None:
    """Generate plan via Anthropic API (fast path)."""
    import anthropic

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key, max_retries=2)

    content_blocks = [{"type": "text", "text": user_text}]
    content_blocks.extend(get_image_content_blocks(files))

    try:
        response = client.messages.create(
            model=settings.claude_model,
            max_tokens=8192,
            system=system,
            tools=[PLAN_TOOL],
            tool_choice={"type": "tool", "name": "execute_plan"},
            messages=[{"role": "user", "content": content_blocks}],
        )
        logger.info(f"API response: input={response.usage.input_tokens} output={response.usage.output_tokens}")

        for block in response.content:
            if block.type == "tool_use" and block.name == "execute_plan":
                return block.input.get("steps", [])
        return None
    except Exception as e:
        logger.error(f"Anthropic API error: {e}")
        return None


async def _generate_plan_cli(system: str, user_text: str, timeout: int) -> list | None:
    """Generate plan via Claude CLI (fallback path)."""
    response = await call_claude_cli(
        system_prompt=system,
        user_message=user_text,
        json_schema=PLAN_SCHEMA,
        model=settings.claude_model,
        timeout=timeout,
    )
    if response is None:
        return None
    steps = get_plan_from_cli_response(response)
    if not steps:
        logger.error(f"CLI did not return valid plan. Raw: {response.get('result', '')[:500]}")
    return steps


async def _generate_plan_gemini(system: str, user_text: str, files: list) -> list | None:
    """Generate plan via Gemini (API key or Vertex AI)."""
    from google import genai
    from google.genai import types

    try:
        # Two modes: API key (simple) or Vertex AI (requires gcloud auth)
        if settings.gemini_api_key:
            client = genai.Client(api_key=settings.gemini_api_key)
        else:
            client = genai.Client(
                vertexai=True,
                project=settings.gcp_project_id,
                location=settings.gcp_region,
            )

        # Build content parts: text + images
        content_parts = [user_text]
        content_parts.extend(get_gemini_image_parts(files))

        # Use response_mime_type without strict schema — body/params are arbitrary JSON
        # objects that can't be pre-defined. The system prompt guides the output format.
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=content_parts,
            config=types.GenerateContentConfig(
                system_instruction=system,
                response_mime_type="application/json",
                max_output_tokens=16384,
                thinking_config=types.ThinkingConfig(thinking_budget=8192),
            ),
        )

        if not response.text:
            logger.error("Gemini returned empty response")
            return None

        logger.info(f"Gemini response: {len(response.text)} chars")
        try:
            result = json.loads(response.text)
        except json.JSONDecodeError:
            # Gemini sometimes returns truncated or markdown-wrapped JSON — try to extract
            text = response.text
            # Strip markdown code fences if present
            if "```json" in text:
                text = text.split("```json", 1)[1]
                if "```" in text:
                    text = text.split("```", 1)[0]
                try:
                    result = json.loads(text.strip())
                    logger.info("Gemini JSON recovered via markdown extraction")
                    if isinstance(result, list):
                        return result
                    if isinstance(result, dict) and "steps" in result:
                        return result["steps"]
                except json.JSONDecodeError:
                    pass
            elif "```" in text:
                # Generic code fence
                parts = text.split("```")
                if len(parts) >= 3:
                    try:
                        result = json.loads(parts[1].strip())
                        logger.info("Gemini JSON recovered via code fence extraction")
                        if isinstance(result, list):
                            return result
                        if isinstance(result, dict) and "steps" in result:
                            return result["steps"]
                    except json.JSONDecodeError:
                        pass
            bracket_start = text.find("[")
            if bracket_start >= 0:
                # Find matching closing bracket by counting nesting
                depth = 0
                for i, ch in enumerate(text[bracket_start:], bracket_start):
                    if ch == "[":
                        depth += 1
                    elif ch == "]":
                        depth -= 1
                        if depth == 0:
                            try:
                                result = json.loads(text[bracket_start:i+1])
                                logger.info(f"Gemini JSON recovered via bracket extraction")
                                if isinstance(result, list):
                                    return result
                            except json.JSONDecodeError:
                                pass
                            break
            logger.error(f"Gemini returned invalid JSON: {response.text[:200]}")
            return None

        # Handle both {"steps": [...]} and [...] formats
        if isinstance(result, list):
            return result
        if isinstance(result, dict) and "steps" in result:
            return result["steps"]

        logger.error(f"Gemini returned unexpected format: {str(result)[:200]}")
        return None

    except Exception as e:
        logger.error(f"Gemini API error: {e}")
        return None


async def _generate_plan(system: str, user_text: str, files: list, timeout: int) -> list | None:
    """Generate plan — three-tier waterfall: Gemini → Claude API → Claude CLI."""
    # Tier 1: Gemini (if enabled — needs either API key or GCP project)
    if settings.use_gemini and (settings.gemini_api_key or settings.gcp_project_id):
        logger.info("Using Gemini (primary path)")
        steps = await _generate_plan_gemini(system, user_text, files)
        if steps is not None:
            return steps
        logger.warning("Gemini failed, falling back to Claude API...")

    # Tier 2: Claude API (if key available)
    if settings.anthropic_api_key:
        logger.info("Using Anthropic API")
        steps = await _generate_plan_api(system, user_text, files)
        if steps is not None:
            return steps
        logger.warning("Claude API failed, falling back to CLI...")

    # Tier 3: Claude CLI (local only — not available on Cloud Run)
    logger.info("Using Claude CLI (fallback)")
    return await _generate_plan_cli(system, user_text, timeout)


def _trim_system_prompt(system: str, user_text: str) -> str:
    """Remove irrelevant API sections from system prompt based on task keywords."""
    prompt_lower = user_text.lower()

    CATEGORY_KEYWORDS = {
        "employee": ["ansatt", "employee", "empleado", "empregado", "employé", "mitarbeiter",
                      "employment", "salary", "lønn", "gehalt", "salaire", "salario"],
        "customer": ["kunde", "customer", "cliente", "client", "kontakt", "contact"],
        "invoice": ["faktura", "invoice", "factura", "fatura", "facture", "rechnung",
                     "betaling", "payment", "pago", "pagamento", "paiement", "zahlung",
                     "kreditnota", "credit note", "nota de crédito", "gutschrift", "avoir"],
        "order": ["ordre", "order", "bestilling", "pedido", "commande", "bestellung"],
        "supplier": ["leverandør", "supplier", "proveedor", "fornecedor", "fournisseur", "lieferant"],
        "travel": ["reise", "travel", "viaje", "viagem", "voyage", "diett", "per diem", "kostnad"],
        "project": ["prosjekt", "project", "proyecto", "projeto", "projet", "projekt", "timesheet", "timer", "hours"],
        "department": ["avdeling", "department", "departamento", "département", "abteilung"],
        "voucher": ["bilag", "voucher", "postering", "posting", "hovedbok", "ledger",
                     "avskrivning", "depreciation", "periodisering", "accrual",
                     "valuta", "exchange", "purring", "reminder", "mahnung", "rappel",
                     "korriger", "correct", "feil", "error", "avstem", "reconcil"],
        "analysis": ["analy", "kostnads", "cost", "coût", "rapport", "report"],
    }

    relevant = set()
    for category, keywords in CATEGORY_KEYWORDS.items():
        if any(kw in prompt_lower for kw in keywords):
            relevant.add(category)

    if not relevant or len(relevant) > 3:
        return system

    if "invoice" in relevant:
        relevant.update(["customer", "order"])
    if "project" in relevant:
        relevant.add("employee")
    if "travel" in relevant:
        relevant.add("employee")
    if "voucher" in relevant:
        relevant.add("supplier")

    SECTION_MAP = {
        "employee": ["### Employees", "### Employment & Salary"],
        "customer": ["### Customers", "### Contacts"],
        "invoice": ["### Invoices", "### Payments", "### Credit Notes", "### Orders", "### Order Lines", "### Products"],
        "order": ["### Orders", "### Order Lines", "### Products"],
        "supplier": ["### Suppliers"],
        "travel": ["### Travel Expenses"],
        "project": ["### Projects", "### Activities", "### Timesheet"],
        "department": ["### Departments"],
        "voucher": ["### Ledger", "### Suppliers"],
        "analysis": ["### Ledger"],
    }

    keep_sections = {"### Employees"}
    for cat in relevant:
        keep_sections.update(SECTION_MAP.get(cat, []))

    lines = system.split("\n")
    result = []
    in_api_ref = False
    in_section = True
    current_section = ""

    for line in lines:
        if line.strip() == "## TRIPLETEX API REFERENCE (TESTED SCHEMAS)":
            in_api_ref = True
            result.append(line)
            continue
        if in_api_ref and line.startswith("## ") and "API REFERENCE" not in line:
            in_api_ref = False
            in_section = True

        if in_api_ref:
            if line.startswith("### "):
                current_section = line.strip()
                in_section = any(current_section.startswith(keep) for keep in keep_sections)
            if in_section:
                result.append(line)
        else:
            result.append(line)

    trimmed = "\n".join(result)
    if len(trimmed) < len(system):
        logger.info(f"Prompt trimmed: {len(system)} -> {len(trimmed)} chars ({len(system)-len(trimmed)} removed)")
    return trimmed


def _optimize_plan(steps: list) -> list:
    """Optimize plan by batching consecutive orderline POSTs into a single list call."""
    optimized = []
    orderline_batch = []

    for step in steps:
        if (step.get("method") == "POST" and
            step.get("path") == "/order/orderline" and
            isinstance(step.get("body"), dict)):
            orderline_batch.append(step)
        else:
            if orderline_batch:
                if len(orderline_batch) > 1:
                    bodies = [s["body"] for s in orderline_batch]
                    optimized.append({
                        "method": "POST",
                        "path": "/order/orderline/list",
                        "body": bodies,
                        "description": f"Batch create {len(bodies)} order lines",
                    })
                    logger.info(f"Plan optimize: batched {len(bodies)} orderline POSTs into 1 list call")
                else:
                    optimized.append(orderline_batch[0])
                orderline_batch = []
            optimized.append(step)

    if orderline_batch:
        if len(orderline_batch) > 1:
            bodies = [s["body"] for s in orderline_batch]
            optimized.append({
                "method": "POST",
                "path": "/order/orderline/list",
                "body": bodies,
                "description": f"Batch create {len(bodies)} order lines",
            })
            logger.info(f"Plan optimize: batched {len(bodies)} orderline POSTs into 1 list call")
        else:
            optimized.append(orderline_batch[0])

    return optimized


async def run_planner(req: SolveRequest) -> None:
    """Main entry point: generate plan, then execute it."""
    tx = TripletexClient(
        req.tripletex_credentials.base_url,
        req.tripletex_credentials.session_token,
    )
    start_time = time.time()
    saved = {}

    # Build user message with prompt + file contents
    file_context = extract_file_contents(req.files)
    user_text = req.prompt
    if file_context:
        user_text += f"\n\n--- Attached file contents ---\n{file_context}"

    system = _trim_system_prompt(build_system_prompt(), user_text) + PLANNING_ADDENDUM

    # Pre-fetch common reference data (all GETs are free, saves plan steps + avoids $variable failures)
    prefetch = {}
    try:
        emp_r = json.loads(tx.execute("GET", "/employee", params={"fields": "id,firstName,lastName,email,department", "count": "1"}))
        if emp_r["status_code"] == 200 and emp_r["body"].get("values"):
            admin = emp_r["body"]["values"][0]
            prefetch["admin_employee_id"] = admin["id"]
            prefetch["department_id"] = admin.get("department", {}).get("id")
            saved["emp"] = emp_r["body"]

        vat_r = json.loads(tx.execute("GET", "/ledger/vatType", params={"fields": "id,name,number,percentage", "count": "50"}))
        if vat_r["status_code"] == 200 and vat_r["body"].get("values"):
            vat_map = {str(v["number"]): v["id"] for v in vat_r["body"]["values"]}
            prefetch["vat_types"] = vat_map
            saved["vat"] = vat_r["body"]

        pt_r = json.loads(tx.execute("GET", "/invoice/paymentType", params={"fields": "id,description", "count": "10"}))
        if pt_r["status_code"] == 200 and pt_r["body"].get("values"):
            prefetch["payment_type_id"] = pt_r["body"]["values"][0]["id"]
            saved["pay_types"] = pt_r["body"]
    except Exception as e:
        logger.warning(f"Pre-fetch failed: {e}")

    if prefetch:
        ctx = "\n\nPRE-FETCHED DATA (use these real IDs directly — no GET needed):\n"
        if "admin_employee_id" in prefetch:
            ctx += f"- Admin employee ID: {prefetch['admin_employee_id']}, Department ID: {prefetch['department_id']}\n"
            ctx += f"  Use {{\"id\": {prefetch['admin_employee_id']}}} for employee references and {{\"id\": {prefetch['department_id']}}} for department\n"
        if "vat_types" in prefetch:
            ctx += f"- VAT type real IDs (number→ID): {json.dumps(prefetch['vat_types'])}\n"
            ctx += f"  Use directly, e.g. {{\"vatType\": {{\"id\": {prefetch['vat_types'].get('3', '???')}}}}} for 25% VAT\n"
        if "payment_type_id" in prefetch:
            ctx += f"- Payment type ID: {prefetch['payment_type_id']}\n"
        ctx += "- You do NOT need GET /employee, GET /ledger/vatType, or GET /invoice/paymentType steps — data is already pre-fetched.\n"
        user_text += ctx
        logger.info(f"Pre-fetched reference data: {json.dumps(prefetch, ensure_ascii=False)[:300]}")

    # Template system disabled — LLM path is more reliable

    # Step 1: Generate plan
    steps = await _generate_plan(system, user_text, req.files, settings.claude_cli_timeout)
    if not steps:
        logger.error("No plan generated")
        return

    # Validate plan completeness
    has_writes = any(s.get("method") in ("POST", "PUT", "DELETE") for s in steps)
    prompt_len = len(req.prompt)  # Use original prompt length, not inflated user_text with pre-fetch data
    plan_too_short = prompt_len > 150 and len(steps) < 4 and has_writes  # Long prompt but tiny plan

    if not has_writes or plan_too_short:
        reason = "only GET steps" if not has_writes else f"only {len(steps)} steps for a {prompt_len}-char prompt"
        logger.warning(f"Plan likely incomplete ({reason}). Regenerating...")
        retry_text = user_text + (
            "\n\n**IMPORTANT: Your previous plan was INCOMPLETE. It had too few steps to fulfill the entire task. "
            "Re-read the task prompt carefully. Include ALL steps for the complete workflow — "
            "creating entities AND the final operations (invoices, payments, vouchers, timesheets, credit notes, etc.). "
            "A plan that creates entities but skips the final actions scores 0. "
            "If the task involves corrections: GET vouchers, then DELETE wrong ones and POST corrected ones.**"
        )
        steps = await _generate_plan(system, retry_text, req.files, settings.claude_cli_timeout)
        if not steps:
            logger.error("Retry also failed to generate plan")
            return

    logger.info(f"Plan has {len(steps)} steps")
    for i, s in enumerate(steps):
        logger.info(f"  {i+1}. {s.get('method')} {s.get('path')} {s.get('description', '')}")

    # Plan verification via Gemini debate (AI calls are free — use as many as needed)
    if settings.use_gemini and (settings.gemini_api_key or settings.gcp_project_id):
        try:
            from google import genai
            from google.genai import types as gtypes

            gclient = genai.Client(api_key=settings.gemini_api_key) if settings.gemini_api_key else genai.Client(
                vertexai=True, project=settings.gcp_project_id, location=settings.gcp_region)

            # Send full plan with bodies so critic can check actual values
            plan_detail = json.dumps([{
                "method": s.get("method"), "path": s.get("path"),
                "description": s.get("description", ""),
                "body": {k: v for k, v in (s.get("body") or {}).items()} if isinstance(s.get("body"), dict) else None,
                "params": s.get("params"),
            } for s in steps], ensure_ascii=False)[:8000]

            critique_prompt = (
                f"TASK:\n{user_text}\n\n"
                f"PROPOSED PLAN ({len(steps)} steps):\n{plan_detail}\n\n"
                f"You are a strict plan reviewer. Check ALL of the following:\n"
                f"1. FIELDS: Every piece of data in the task prompt (name, email, address, phone, org number, dates, amounts, VAT rates, product numbers) must appear in the plan body with the CORRECT value.\n"
                f"2. OPERATIONS: Every requested operation (create, payment, credit note, delete, timesheet, voucher) has corresponding API steps.\n"
                f"3. ITEMS: For multi-item tasks, count the items in the prompt vs items in the plan. Must match.\n"
                f"4. PRE-SEEDED: For credit notes/complaints/reminders/corrections/analysis — does the plan GET existing entities instead of creating new ones?\n"
                f"5. VALUES: Check amounts, dates, quantities are correct (not placeholders or wrong numbers).\n"
                f"If ALL checks pass, reply: PLAN_OK\n"
                f"If ANYTHING is wrong, reply: MISSING: [specific list of what's wrong with exact field names and expected values]"
            )

            critique_resp = gclient.models.generate_content(
                model=settings.gemini_model, contents=critique_prompt,
                config=gtypes.GenerateContentConfig(max_output_tokens=1024),
            )
            critique_text = critique_resp.text if critique_resp.text else ""
            logger.info(f"Plan critique: {critique_text[:200]}")

            if "MISSING" in critique_text.upper():
                logger.warning(f"Plan critique found issues — regenerating with feedback")
                fix_text = user_text + f"\n\n**PLAN REVIEW FEEDBACK**: {critique_text}\nFix ALL the issues above and generate a COMPLETE plan."
                fixed_steps = await _generate_plan(system, fix_text, req.files, settings.claude_cli_timeout)
                if fixed_steps and len(fixed_steps) >= len(steps):
                    steps = fixed_steps
                    logger.info(f"Plan regenerated after critique: {len(steps)} steps")
                    for i, s in enumerate(steps):
                        logger.info(f"  {i+1}. {s.get('method')} {s.get('path')} {s.get('description', '')}")
            else:
                logger.info("Plan critique: PLAN_OK")
        except Exception as e:
            logger.warning(f"Plan critique skipped: {e}")

    steps = _optimize_plan(steps)

    # Pre-register bank account if plan has POST /invoice (avoids 422 bankkontonummer error)
    if any(s.get("method") == "POST" and s.get("path") == "/invoice" for s in steps):
        try:
            acc_result = json.loads(tx.execute("GET", "/ledger/account", params={
                "number": "1920", "fields": "id,version,number,name,bankAccountNumber"
            }))
            if acc_result["status_code"] == 200 and acc_result["body"].get("values"):
                acc = acc_result["body"]["values"][0]
                if not acc.get("bankAccountNumber"):
                    put_result = json.loads(tx.execute("PUT", f"/ledger/account/{acc['id']}", json_body={
                        "id": acc["id"], "version": acc.get("version", 0), "number": 1920,
                        "name": acc.get("name", "Bankinnskudd"), "bankAccountNumber": "86011117947"
                    }))
                    if put_result["status_code"] < 400:
                        logger.info("Pre-registered bank account on ledger account 1920")
                    else:
                        logger.warning(f"Pre-register bank account failed: {put_result['status_code']}")
        except Exception as e:
            logger.warning(f"Pre-register bank account error: {e}")

    # Step 2: Execute plan
    fail_idx, fail_step, fail_result = _execute_steps(steps, tx, saved)

    if fail_idx == -1:
        logger.info("Plan executed successfully")
        # Post-execution verification + correction (GETs are free, corrective PUTs improve correctness)
        elapsed = time.time() - start_time
        if elapsed < 240:  # Only if < 4 minutes elapsed (leave 1 min buffer)
            try:
                created_entities = {}
                for name, data in saved.items():
                    if isinstance(data, dict) and "value" in data:
                        entity = data["value"]
                        if isinstance(entity, dict) and "id" in entity:
                            for s in steps:
                                if s.get("save_as") == name and s.get("method") == "POST":
                                    get_path = s["path"] + "/" + str(entity["id"])
                                    try:
                                        verify_r = json.loads(tx.execute("GET", get_path, params={"fields": "*"}))
                                        if verify_r["status_code"] == 200:
                                            created_entities[name] = verify_r["body"].get("value", {})
                                    except Exception:
                                        pass
                                    break

                if created_entities:
                    logger.info(f"Verification: checking {len(created_entities)} created entities")
                    verify_prompt = (
                        f"TASK: {user_text}\n\n"
                        f"CREATED ENTITIES (current state from API):\n{json.dumps(created_entities, ensure_ascii=False, indent=2)[:4000]}\n\n"
                        f"Compare EVERY field the task requested against what was actually created. "
                        f"Look for: missing fields (email, address, phone, org number, dates), wrong values, wrong names.\n"
                        f"If any field is MISSING or WRONG, output corrective PUT steps to fix them. "
                        f"Each PUT must include 'id' and 'version' from the entity data above.\n"
                        f"Output format: JSON array of steps (same format as plans). "
                        f"If everything matches perfectly, output an empty array [].\n"
                        f"IMPORTANT: Only fix fields explicitly mentioned in the task. Do not add fields the task didn't ask for."
                    )
                    correction_steps = await _generate_plan(system, verify_prompt, [], settings.claude_cli_timeout)
                    if correction_steps and len(correction_steps) > 0:
                        # Only allow corrective PUTs (no POSTs — don't create new entities)
                        write_corrections = [s for s in correction_steps if s.get("method") == "PUT"]
                        # Cap at 5 corrections to avoid runaway verification
                        write_corrections = write_corrections[:5]
                        if write_corrections:
                            logger.info(f"Verification found {len(write_corrections)} corrections needed")
                            _execute_steps(write_corrections, tx, saved)
                        else:
                            logger.info("Verification: no corrections needed")
                    else:
                        logger.info("Verification: no corrections needed")
            except Exception as e:
                logger.warning(f"Verification pass failed: {e}")
        # Two-phase execution: for analysis/reconciliation tasks, if we have GET data
        # but no write calls succeeded, re-plan with the actual data
        write_count = sum(1 for s in steps if s.get("method") in ("POST", "PUT", "DELETE"))
        has_ledger_data = any(
            isinstance(v, dict) and ("values" in v or "postings" in str(v)[:200])
            for v in saved.values()
        )
        is_analysis = any(kw in user_text.lower() for kw in [
            "analy", "kostnads", "coût", "cost", "avstem", "reconcil", "abgleich",
            "rapproch", "bankutskrift", "kontoauszug", "bank statement"
        ])
        if is_analysis and has_ledger_data and write_count == 0:
            logger.info("Analysis task with GET data but no writes — triggering phase 2 re-plan with data")
            data_summary = _summarize_saved(saved)
            phase2_text = (
                f"The original task:\n{user_text}\n\n"
                f"Phase 1 retrieved this data:\n{data_summary}\n\n"
                f"Now generate the write steps (POST/PUT) needed to complete the task based on the actual data above. "
                f"For cost analysis: identify the accounts and book any required adjustments. "
                f"For bank reconciliation: match payments to invoices and register them."
            )
            phase2_steps = await _generate_plan(system, phase2_text, req.files, settings.claude_cli_timeout)
            if phase2_steps:
                logger.info(f"Phase 2 plan has {len(phase2_steps)} steps")
                fail_idx2, _, _ = _execute_steps(phase2_steps, tx, saved)
                if fail_idx2 == -1:
                    logger.info("Phase 2 executed successfully")
        return

    # Step 3: Re-plan on error (up to 3 retries — AI calls are unlimited)
    max_retries = 3
    last_steps = steps
    last_fail_idx = fail_idx
    last_fail_step = fail_step
    last_fail_result = fail_result

    for retry in range(max_retries):
        # Don't re-plan on 403 — proxy is blocking, re-plan won't help
        if last_fail_result and last_fail_result.get("status_code") == 403:
            logger.warning("Got 403 Forbidden — proxy is blocking. Stopping.")
            return

        logger.info(f"Re-plan attempt {retry + 1}/{max_retries} after step {last_fail_idx + 1} failed...")

        # Build context for re-plan
        executed_summary = []
        for i, s in enumerate(last_steps[:last_fail_idx]):
            executed_summary.append(f"Step {i+1} ({s['method']} {s['path']}): OK")
        executed_summary.append(
            f"Step {last_fail_idx+1} ({last_fail_step['method']} {last_fail_step['path']}): "
            f"FAILED with {last_fail_result['status_code']}: {json.dumps(last_fail_result['body'], ensure_ascii=False)[:500]}"
        )

        # Include remaining unattempted steps for context
        remaining_steps = []
        for s in last_steps[last_fail_idx + 1:]:
            remaining_steps.append(f"  - {s.get('method')} {s.get('path')} ({s.get('description', '')})")
        remaining_context = "\n".join(remaining_steps) if remaining_steps else "  (none — failed step was the last)"

        replan_text = (
            f"The original task:\n{user_text}\n\n"
            f"Execution results so far:\n" + "\n".join(executed_summary) + "\n\n"
            f"Saved variables (use these — entities already exist, do NOT recreate):\n{_summarize_saved(saved)}\n\n"
            f"Steps that were NOT attempted yet:\n{remaining_context}\n\n"
            f"INSTRUCTIONS:\n"
            f"1. Do NOT recreate entities that already exist (shown in saved variables above).\n"
            f"2. Fix the failed step: analyze the error message and generate a corrected version.\n"
            f"3. Then include the remaining unattempted steps (adjusted if needed).\n"
            f"4. Use $variable references from saved data (e.g., $customer.value.id) — these are already resolved.\n"
            f"5. Generate ONLY the remaining steps needed to complete the task."
        )

        # Re-plans: Gemini (if enabled for replan) → Claude API → CLI
        if settings.gemini_for_replan and settings.use_gemini and (settings.gemini_api_key or settings.gcp_project_id):
            logger.info("Re-plan using Gemini")
            new_steps = await _generate_plan_gemini(system, replan_text, [])
        elif settings.anthropic_api_key:
            logger.info("Re-plan using Anthropic API")
            new_steps = await _generate_plan_api(system, replan_text, [])
        else:
            new_steps = await _generate_plan_cli(system, replan_text, settings.claude_cli_replan_timeout)
        if not new_steps:
            logger.error(f"Re-plan {retry + 1} failed to generate steps")
            return

        logger.info(f"Re-plan {retry + 1} has {len(new_steps)} steps")
        new_fail_idx, new_fail_step, new_fail_result = _execute_steps(new_steps, tx, saved)

        if new_fail_idx == -1:
            logger.info(f"Re-plan {retry + 1} executed successfully")
            return

        logger.warning(f"Re-plan {retry + 1} failed at step {new_fail_idx + 1}")
        last_steps = new_steps
        last_fail_idx = new_fail_idx
        last_fail_step = new_fail_step
        last_fail_result = new_fail_result

    logger.warning("All re-plan attempts exhausted")
