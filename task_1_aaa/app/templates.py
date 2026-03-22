import json
import logging

from google import genai
from google.genai import types

from app.config import settings
from app.file_handler import get_gemini_image_parts

logger = logging.getLogger(__name__)

VAT_RATE_TO_NUMBER = {25: "3", 15: "31", 12: "33", 0: "6"}


# ---------------------------------------------------------------------------
# Helper functions for API calls
# ---------------------------------------------------------------------------

def _tx_post(tx, path, body):
    """POST and return the created entity (with id). Raises on failure."""
    result = json.loads(tx.execute("POST", path, json_body=body))
    status = result["status_code"]
    logger.info(f"  Template: POST {path} -> {status}")
    if status >= 400:
        # Try auto-recover for "already exists"
        error_text = json.dumps(result.get("body", {}), ensure_ascii=False).lower()
        if any(kw in error_text for kw in ("allerede", "already", "i bruk", "in use", "finnes")):
            logger.info(f"  Template: entity already exists, trying GET...")
            # Build search params from body
            search = {"fields": "*", "count": "1"}
            base = path.split("/")[1] if "/" in path else path
            if base == "employee" and body.get("email"):
                search["email"] = body["email"]
            elif base in ("customer", "supplier") and body.get("name"):
                search["name"] = body["name"]
            elif base == "product" and body.get("number"):
                search["number"] = body["number"]
            elif base == "activity" and body.get("name"):
                search["name"] = body["name"]
            else:
                raise Exception(f"POST {path} failed: {status} {result['body']}")
            get_r = json.loads(tx.execute("GET", f"/{base}", params=search))
            if get_r["status_code"] == 200 and get_r["body"].get("values"):
                return get_r["body"]["values"][0]
        raise Exception(f"POST {path} failed: {status} {result['body']}")
    return result["body"].get("value", result["body"])


def _tx_put(tx, path, params=None, body=None):
    """PUT and return result. Raises on failure."""
    result = json.loads(tx.execute("PUT", path, params=params, json_body=body))
    status = result["status_code"]
    logger.info(f"  Template: PUT {path} -> {status}")
    if status >= 400:
        raise Exception(f"PUT {path} failed: {status} {result['body']}")
    return result["body"].get("value", result["body"])


def _tx_get(tx, path, params=None):
    """GET and return body. Raises on failure."""
    result = json.loads(tx.execute("GET", path, params=params))
    status = result["status_code"]
    logger.info(f"  Template: GET {path} -> {status}")
    if status >= 400:
        raise Exception(f"GET {path} failed: {status} {result['body']}")
    return result["body"]


def _tx_delete(tx, path):
    """DELETE. Raises on failure."""
    result = json.loads(tx.execute("DELETE", path))
    status = result["status_code"]
    logger.info(f"  Template: DELETE {path} -> {status}")
    if status >= 400:
        raise Exception(f"DELETE {path} failed: {status} {result['body']}")
    return result["body"]


# ---------------------------------------------------------------------------
# Classifier prompt
# ---------------------------------------------------------------------------

CLASSIFY_PROMPT = """You are a task classifier for Tripletex (Norwegian accounting). Given a task prompt in any language (NO, EN, ES, PT, DE, FR, NN), output ONLY a JSON object:

{"task_type": "<type>", "params": {<all extracted parameters>}}

## Task types:

"create_employee" — Create a new employee
  params: {firstName, lastName, email, dateOfBirth (YYYY-MM-DD or null), isAdmin (bool)}

"create_customer" — Create a new customer
  params: {name, email, organizationNumber, phone, postalAddress: {addressLine1, postalCode, city} or null}

"create_invoice" — Create an invoice (preliminary, no payment)
  params: {customer: {name, organizationNumber, email}, products: [{name, number, price, vatRate, quantity}], invoiceDate, dueDate}

"invoice_payment" — Create invoice AND register payment
  params: {customer: {name, organizationNumber, email}, products: [{name, number, price, vatRate, quantity}], invoiceDate, dueDate, paymentDate, paymentAmount}

"invoice_payment_creditnote" — Create invoice + payment + credit note
  params: {customer: {name, organizationNumber, email}, products: [{name, number, price, vatRate, quantity}], invoiceDate, dueDate, paymentDate, paymentAmount, creditDate}

"credit_note_existing" — Credit note for an EXISTING invoice (complaint/reklamasjon)
  params: {creditDate}

"create_order" — Create order with products (NO invoice)
  params: {customer: {name, organizationNumber, email}, products: [{name, number, price, vatRate, quantity}], orderDate}

"create_employee_employment" — Create employee WITH employment contract and salary
  params: {firstName, lastName, email, dateOfBirth, startDate, annualSalary, monthlySalary, percentage, hourlyWage}

"supplier_invoice" — Book a supplier invoice as voucher
  params: {supplier: {name, organizationNumber}, description, amount, expenseAccount (number like 6540), date}

"create_supplier" — Create a supplier
  params: {name, email, organizationNumber, postalAddress: {addressLine1, postalCode, city} or null}

"UNKNOWN" — Use this if the task doesn't match any above
  params: {}

## Rules:
- Extract EVERY value from the prompt. Missing optional fields = null.
- Dates must be YYYY-MM-DD format.
- Amounts must be numbers (not strings).
- Product numbers: use the EXACT number from the prompt (e.g., "4537", not "PROD001").
- vatRate: 25, 15, 12, or 0. If not specified, use null.
- quantity: default 1 if not specified.
- For "invoice_payment": paymentAmount = total invoice amount including VAT (calculate if needed).
- For credit notes about complaints/existing invoices: use "credit_note_existing".
- For tasks mentioning "faktura" + "betaling"/"payment": use "invoice_payment".
- For tasks mentioning "kreditnota"/"credit note" + "faktura" + "betaling": use "invoice_payment_creditnote".
- For "bestilling"/"order" without "faktura"/"invoice": use "create_order".
- For "ansatt"/"employee" with "ansettelse"/"employment"/"lønn"/"salary": use "create_employee_employment".
- For "leverandørfaktura"/"supplier invoice"/"bilag"/"voucher": use "supplier_invoice".
"""


# ---------------------------------------------------------------------------
# Template functions
# ---------------------------------------------------------------------------

def template_create_employee(params, tx, prefetch):
    body = {
        "firstName": params["firstName"],
        "lastName": params["lastName"],
        "email": params["email"],
        "dateOfBirth": params.get("dateOfBirth") or "1990-01-01",
        "userType": "STANDARD",
        "allowInformationRegistration": True,
        "department": {"id": prefetch["department_id"]},
    }
    _tx_post(tx, "/employee", body)
    logger.info("Template create_employee completed")


def template_create_customer(params, tx, prefetch):
    body = {"name": params["name"], "isCustomer": True}
    if params.get("email"):
        body["email"] = params["email"]
    if params.get("organizationNumber"):
        body["organizationNumber"] = params["organizationNumber"]
    if params.get("phone"):
        body["phoneNumber"] = params["phone"]
    if params.get("postalAddress"):
        addr = params["postalAddress"]
        body["postalAddress"] = {
            "addressLine1": addr.get("addressLine1", ""),
            "postalCode": addr.get("postalCode", ""),
            "city": addr.get("city", ""),
        }
    _tx_post(tx, "/customer", body)
    logger.info("Template create_customer completed")


def template_create_invoice(params, tx, prefetch):
    # 1. Create customer
    cust_body = {"name": params["customer"]["name"], "isCustomer": True}
    if params["customer"].get("organizationNumber"):
        cust_body["organizationNumber"] = params["customer"]["organizationNumber"]
    if params["customer"].get("email"):
        cust_body["email"] = params["customer"]["email"]
    cust = _tx_post(tx, "/customer", cust_body)

    # 2. Create products
    product_ids = []
    for p in params.get("products", []):
        prod_body = {
            "name": p["name"],
            "number": str(p["number"]),
            "priceExcludingVatCurrency": float(p["price"]),
        }
        if p.get("vatRate") is not None and prefetch.get("vat_types"):
            vat_num = VAT_RATE_TO_NUMBER.get(int(p["vatRate"]))
            if vat_num and str(vat_num) in prefetch["vat_types"]:
                prod_body["vatType"] = {"id": prefetch["vat_types"][str(vat_num)]}
        prod = _tx_post(tx, "/product", prod_body)
        product_ids.append({"id": prod["id"], "quantity": p.get("quantity", 1)})

    # 3. Create order (gets preliminary invoice automatically)
    order_date = params.get("invoiceDate") or params.get("orderDate") or params.get("dueDate") or "2026-03-20"
    order = _tx_post(tx, "/order", {
        "customer": {"id": cust["id"]},
        "orderDate": order_date,
        "deliveryDate": order_date,
    })

    # 4. Add orderlines (batch if multiple)
    orderlines = [
        {"order": {"id": order["id"]}, "product": {"id": p["id"]}, "count": p["quantity"]}
        for p in product_ids
    ]
    if len(orderlines) > 1:
        _tx_post(tx, "/order/orderline/list", orderlines)
    else:
        _tx_post(tx, "/order/orderline", orderlines[0])

    logger.info("Template create_invoice completed")


def _create_invoice_with_payment(params, tx, prefetch):
    """Shared logic for invoice_payment and invoice_payment_creditnote.

    Returns the created invoice entity so callers can add credit notes etc.
    """
    # 1. Create customer
    cust_body = {"name": params["customer"]["name"], "isCustomer": True}
    if params["customer"].get("organizationNumber"):
        cust_body["organizationNumber"] = params["customer"]["organizationNumber"]
    if params["customer"].get("email"):
        cust_body["email"] = params["customer"]["email"]
    cust = _tx_post(tx, "/customer", cust_body)

    # 2. Create products
    product_ids = []
    for p in params.get("products", []):
        prod_body = {
            "name": p["name"],
            "number": str(p["number"]),
            "priceExcludingVatCurrency": float(p["price"]),
        }
        if p.get("vatRate") is not None and prefetch.get("vat_types"):
            vat_num = VAT_RATE_TO_NUMBER.get(int(p["vatRate"]))
            if vat_num and str(vat_num) in prefetch["vat_types"]:
                prod_body["vatType"] = {"id": prefetch["vat_types"][str(vat_num)]}
        prod = _tx_post(tx, "/product", prod_body)
        product_ids.append({"id": prod["id"], "quantity": p.get("quantity", 1)})

    # 3. Create order
    order_date = params.get("invoiceDate") or params.get("orderDate") or params.get("dueDate") or "2026-03-20"
    order = _tx_post(tx, "/order", {
        "customer": {"id": cust["id"]},
        "orderDate": order_date,
        "deliveryDate": order_date,
    })

    # 4. Add orderlines
    orderlines = [
        {"order": {"id": order["id"]}, "product": {"id": p["id"]}, "count": p["quantity"]}
        for p in product_ids
    ]
    if len(orderlines) > 1:
        _tx_post(tx, "/order/orderline/list", orderlines)
    else:
        _tx_post(tx, "/order/orderline", orderlines[0])

    # 5. Pre-register bank account
    try:
        acc_r = _tx_get(tx, "/ledger/account", params={
            "number": "1920",
            "fields": "id,version,number,name,bankAccountNumber",
        })
        if acc_r.get("values"):
            acc = acc_r["values"][0]
            if not acc.get("bankAccountNumber"):
                _tx_put(tx, f"/ledger/account/{acc['id']}", body={
                    "id": acc["id"],
                    "version": acc.get("version", 0),
                    "number": 1920,
                    "name": acc.get("name", "Bankinnskudd"),
                    "bankAccountNumber": "86011117947",
                })
    except Exception:
        pass

    # 6. Create real invoice
    invoice = _tx_post(tx, "/invoice", {
        "invoiceDate": params.get("invoiceDate", "2026-03-20"),
        "invoiceDueDate": params.get("dueDate", params.get("invoiceDate", "2026-04-20")),
        "orders": [{"id": order["id"]}],
    })

    # 7. Register payment
    pay_type_id = prefetch.get("payment_type_id")
    amount = params.get("paymentAmount", 0)
    _tx_put(tx, f"/invoice/{invoice['id']}/:payment", params={
        "paymentDate": params.get("paymentDate", params.get("invoiceDate", "2026-03-20")),
        "paymentTypeId": pay_type_id,
        "paidAmount": amount,
        "paidAmountCurrency": amount,
    })

    return invoice


def template_invoice_payment(params, tx, prefetch):
    _create_invoice_with_payment(params, tx, prefetch)
    logger.info("Template invoice_payment completed")


def template_invoice_payment_creditnote(params, tx, prefetch):
    invoice = _create_invoice_with_payment(params, tx, prefetch)

    # 8. Create credit note
    credit_date = params.get("creditDate", params.get("invoiceDate", "2026-03-20"))
    _tx_put(tx, f"/invoice/{invoice['id']}/:createCreditNote", params={"date": credit_date})
    logger.info("Template invoice_payment_creditnote completed")


# ---------------------------------------------------------------------------
# Additional templates
# ---------------------------------------------------------------------------


def template_create_order(params, tx, prefetch):
    """Create order with products, NO invoice."""
    cust_body = {"name": params["customer"]["name"], "isCustomer": True}
    if params["customer"].get("organizationNumber"):
        cust_body["organizationNumber"] = params["customer"]["organizationNumber"]
    if params["customer"].get("email"):
        cust_body["email"] = params["customer"]["email"]
    cust = _tx_post(tx, "/customer", cust_body)

    product_ids = []
    for p in params.get("products", []):
        prod_body = {"name": p["name"], "number": str(p["number"]), "priceExcludingVatCurrency": float(p["price"])}
        if p.get("vatRate") is not None and prefetch.get("vat_types"):
            vat_num = VAT_RATE_TO_NUMBER.get(int(p["vatRate"]))
            if vat_num and str(vat_num) in prefetch["vat_types"]:
                prod_body["vatType"] = {"id": prefetch["vat_types"][str(vat_num)]}
        prod = _tx_post(tx, "/product", prod_body)
        product_ids.append({"id": prod["id"], "quantity": p.get("quantity", 1)})

    order_date = params.get("orderDate") or params.get("invoiceDate") or "2026-03-20"
    order = _tx_post(tx, "/order", {
        "customer": {"id": cust["id"]},
        "orderDate": order_date,
        "deliveryDate": order_date,
    })

    orderlines = [{"order": {"id": order["id"]}, "product": {"id": p["id"]}, "count": p["quantity"]} for p in product_ids]
    if len(orderlines) > 1:
        _tx_post(tx, "/order/orderline/list", orderlines)
    else:
        _tx_post(tx, "/order/orderline", orderlines[0])
    logger.info("Template create_order completed")


def template_supplier_invoice(params, tx, prefetch):
    """Book a supplier invoice as a ledger voucher."""
    sup_body = {"name": params["supplier"]["name"], "isSupplier": True}
    if params["supplier"].get("organizationNumber"):
        sup_body["organizationNumber"] = params["supplier"]["organizationNumber"]
    supplier = _tx_post(tx, "/supplier", sup_body)

    exp_num = str(params.get("expenseAccount", "6540"))
    exp_acc = _tx_get(tx, "/ledger/account", params={"number": exp_num, "fields": "id,number,name"})
    if not exp_acc.get("values"):
        raise Exception(f"Expense account {exp_num} not found")
    exp_id = exp_acc["values"][0]["id"]

    sup_acc = _tx_get(tx, "/ledger/account", params={"number": "2400", "fields": "id,number,name"})
    if not sup_acc.get("values"):
        raise Exception("Account 2400 not found")
    sup_acc_id = sup_acc["values"][0]["id"]

    amount = float(params.get("amount") or 0)
    date = params.get("date") or params.get("invoiceDate") or "2026-03-20"
    _tx_post(tx, "/ledger/voucher", {
        "date": date,
        "description": params.get("description", "Supplier invoice"),
        "postings": [
            {"date": date, "account": {"id": exp_id}, "amountGross": amount, "amountGrossCurrency": amount, "currency": {"id": 1}, "row": 1, "supplier": {"id": supplier["id"]}},
            {"date": date, "account": {"id": sup_acc_id}, "amountGross": -amount, "amountGrossCurrency": -amount, "currency": {"id": 1}, "row": 2, "supplier": {"id": supplier["id"]}},
        ]
    })
    logger.info("Template supplier_invoice completed")


def template_credit_note_existing(params, tx, prefetch):
    """Credit note for an existing invoice (complaint/reklamasjon)."""
    invoices = _tx_get(tx, "/invoice", params={
        "invoiceDateFrom": "2024-01-01",
        "invoiceDateTo": "2026-12-31",
        "fields": "id,invoiceNumber,amount,amountCurrency,customer,isCreditNote",
    })

    target = None
    for inv in invoices.get("values", []):
        if not inv.get("isCreditNote"):
            target = inv
            break

    if not target:
        raise Exception("No existing invoice found for credit note")

    credit_date = params.get("creditDate", "2026-03-20")
    _tx_put(tx, f"/invoice/{target['id']}/:createCreditNote", params={"date": credit_date})
    logger.info(f"Template credit_note_existing completed (invoice {target['id']})")


def template_create_employee_employment(params, tx, prefetch):
    """Create employee with employment contract and salary details."""
    emp_body = {
        "firstName": params["firstName"],
        "lastName": params["lastName"],
        "email": params["email"],
        "dateOfBirth": params.get("dateOfBirth") or "1990-01-01",
        "userType": "STANDARD",
        "allowInformationRegistration": True,
        "department": {"id": prefetch["department_id"]},
    }
    employee = _tx_post(tx, "/employee", emp_body)

    start_date = params.get("startDate", "2026-01-15")
    employment = _tx_post(tx, "/employee/employment", {
        "employee": {"id": employee["id"]},
        "startDate": start_date,
    })

    details_body = {
        "employment": {"id": employment["id"]},
        "date": start_date,
        "percentageOfFullTimeEquivalent": float(params.get("percentage", 100)),
    }
    if params.get("annualSalary"):
        details_body["annualSalary"] = float(params["annualSalary"])
    if params.get("monthlySalary"):
        details_body["monthlySalary"] = float(params["monthlySalary"])
    if params.get("hourlyWage"):
        details_body["hourlyWage"] = float(params["hourlyWage"])

    _tx_post(tx, "/employee/employment/details", details_body)
    logger.info("Template create_employee_employment completed")


def template_create_supplier(params, tx, prefetch):
    """Create a supplier."""
    body = {"name": params["name"], "isSupplier": True}
    if params.get("email"):
        body["email"] = params["email"]
    if params.get("organizationNumber"):
        body["organizationNumber"] = params["organizationNumber"]
    if params.get("postalAddress"):
        addr = params["postalAddress"]
        body["postalAddress"] = {
            "addressLine1": addr.get("addressLine1", ""),
            "postalCode": addr.get("postalCode", ""),
            "city": addr.get("city", ""),
        }
    _tx_post(tx, "/supplier", body)
    logger.info("Template create_supplier completed")


# ---------------------------------------------------------------------------
# Template router
# ---------------------------------------------------------------------------

TEMPLATE_MAP = {
    "create_employee": template_create_employee,
    "create_customer": template_create_customer,
    "create_invoice": template_create_invoice,
    "invoice_payment": template_invoice_payment,
    "invoice_payment_creditnote": template_invoice_payment_creditnote,
    "create_order": template_create_order,
    "supplier_invoice": template_supplier_invoice,
    "credit_note_existing": template_credit_note_existing,
    "create_employee_employment": template_create_employee_employment,
    "create_supplier": template_create_supplier,
}


async def classify_and_extract(prompt, files):
    """Use Gemini to classify task type and extract parameters."""
    if not settings.use_gemini or not settings.gemini_api_key:
        return None, None

    client = genai.Client(api_key=settings.gemini_api_key)

    content_parts = [prompt]
    # Add image parts from files if any
    content_parts.extend(get_gemini_image_parts(files))

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",  # Fast model for classification (simpler task)
            contents=content_parts,
            config=types.GenerateContentConfig(
                system_instruction=CLASSIFY_PROMPT,
                response_mime_type="application/json",
                max_output_tokens=4096,
            ),
        )
        if not response.text:
            return None, None

        result = json.loads(response.text)
        task_type = result.get("task_type", "UNKNOWN")
        params = result.get("params", {})
        logger.info(f"Classified as: {task_type}")
        return task_type, params
    except Exception as e:
        logger.warning(f"Classification failed: {e}")
        return None, None


async def try_template_execution(prompt, files, tx, prefetch, saved):
    """Try to execute via template. Returns True if handled, False to fall back to LLM."""
    task_type, params = await classify_and_extract(prompt, files)

    if not task_type or task_type == "UNKNOWN" or task_type not in TEMPLATE_MAP:
        logger.info(f"No template for task type '{task_type}' — falling back to LLM")
        return False

    # Validate critical params — fall back to LLM if key data is missing
    if task_type in ("supplier_invoice",) and (not params.get("supplier") or not params["supplier"].get("name")):
        logger.info(f"Template {task_type}: missing supplier name — falling back to LLM")
        return False
    if task_type in ("create_invoice", "invoice_payment", "invoice_payment_creditnote", "create_order") and not params.get("products"):
        logger.info(f"Template {task_type}: missing products — falling back to LLM")
        return False
    if task_type in ("create_employee", "create_employee_employment") and (not params.get("firstName") or not params.get("lastName")):
        logger.info(f"Template {task_type}: missing employee name — falling back to LLM")
        return False

    template_fn = TEMPLATE_MAP[task_type]
    logger.info(f"Executing template: {task_type} with params: {json.dumps(params, ensure_ascii=False)[:300]}")

    try:
        template_fn(params, tx, prefetch)
        return True
    except Exception as e:
        logger.warning(f"Template execution failed: {e} — falling back to LLM")
        return False
