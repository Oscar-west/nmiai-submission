@echo off
REM Start the Tripletex AI agent locally with a cloudflared tunnel.
REM The tunnel URL must be submitted at https://app.ainm.no/submit/tripletex

set PORT=8000

echo Starting uvicorn on port %PORT% (3 workers)...
start "uvicorn" cmd /c python -m uvicorn app.main:app --host 0.0.0.0 --port %PORT%

timeout /t 3 /nobreak >nul

echo Starting cloudflared tunnel -^> http://127.0.0.1:%PORT%
echo Copy the HTTPS URL below and paste it at https://app.ainm.no/submit/tripletex
echo ---
npx cloudflared tunnel --url http://127.0.0.1:%PORT%
