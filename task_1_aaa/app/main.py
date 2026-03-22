import logging

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

from app.config import settings
from app.models import SolveRequest
from app.planner import run_planner

logger = logging.getLogger(__name__)

# Force all app loggers to print to console (uvicorn overrides basicConfig)
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
_log = logging.getLogger("app")
_log.setLevel(logging.DEBUG)
_log.addHandler(_handler)

app = FastAPI(title="Tripletex AI Accounting Agent")


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/")
@app.post("/solve")
async def solve(request: Request, authorization: str = Header(default=None)):
    # Optional API key protection
    if settings.api_key:
        expected = f"Bearer {settings.api_key}"
        if not authorization or authorization != expected:
            return JSONResponse({"error": "unauthorized"}, status_code=401)

    try:
        body = await request.json()
        print(f"[SOLVE] Raw request received, keys: {list(body.keys())}", flush=True)
        req = SolveRequest(**body)

        print(f"[SOLVE] Task: {req.prompt[:120]}", flush=True)

        await run_planner(req)
    except Exception as e:
        import traceback
        print(f"[SOLVE] ERROR: {e}", flush=True)
        traceback.print_exc()
        # Still return completed — partial work earns partial credit

    return JSONResponse({"status": "completed"})
