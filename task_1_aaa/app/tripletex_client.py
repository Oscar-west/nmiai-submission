import json
import logging

import requests

logger = logging.getLogger(__name__)


class TripletexClient:
    def __init__(self, base_url: str, session_token: str):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.auth = ("0", session_token)
        self.session.headers.update({"Content-Type": "application/json"})

    def execute(
        self,
        method: str,
        path: str,
        params: dict | None = None,
        json_body: dict | None = None,
    ) -> str:
        """Execute a Tripletex API call and return a JSON string for Claude."""
        url = f"{self.base_url}{path}"

        try:
            response = self.session.request(
                method=method,
                url=url,
                params=params,
                json=json_body,
                timeout=30,
            )

            status = response.status_code
            try:
                body = response.json()
            except ValueError:
                body = response.text[:500]

            result = {"status_code": status, "body": body}
            logger.info(f"{method} {path} -> {status}")
            return json.dumps(result, ensure_ascii=False)

        except requests.Timeout:
            logger.warning(f"{method} {path} -> timeout")
            return json.dumps({"status_code": 408, "body": {"error": "Request timed out after 30s"}})
        except Exception as e:
            logger.exception(f"{method} {path} -> error")
            return json.dumps({"status_code": 500, "body": {"error": str(e)}})
