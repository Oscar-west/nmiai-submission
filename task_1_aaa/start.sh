#!/bin/bash
# Start the Tripletex AI agent locally with a cloudflared tunnel.
# The tunnel URL must be submitted at https://app.ainm.no/submit/tripletex

PORT=${PORT:-8000}

echo "Starting uvicorn on port $PORT..."
uvicorn app.main:app --host 0.0.0.0 --port "$PORT" --workers 1 &
UVICORN_PID=$!

# Give uvicorn a moment to bind the port
sleep 2

echo "Starting cloudflared tunnel -> http://localhost:$PORT"
echo "Copy the HTTPS URL below and paste it at https://app.ainm.no/submit/tripletex"
echo "---"
npx cloudflared tunnel --url "http://localhost:$PORT"

# Cleanup on exit
kill $UVICORN_PID 2>/dev/null
