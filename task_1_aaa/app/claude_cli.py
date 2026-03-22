"""Async wrapper for the Claude CLI — uses Claude Code subscription instead of Anthropic API."""
import asyncio
import json
import logging

from app.config import settings

logger = logging.getLogger(__name__)


async def call_claude_cli(
    system_prompt: str,
    user_message: str,
    json_schema: dict,
    model: str | None = None,
    timeout: int | None = None,
) -> dict | None:
    """Call the claude CLI in print mode and return the parsed JSON response.

    Returns the full response dict on success, or None on failure.
    The plan steps are in response["structured_output"]["steps"].
    """
    model = model or settings.claude_model
    timeout = timeout or settings.claude_cli_timeout

    # CLI uses short aliases (e.g., "sonnet"), not full API model names
    cli_model = model
    if "sonnet" in model.lower():
        cli_model = "sonnet"
    elif "opus" in model.lower():
        cli_model = "opus"
    elif "haiku" in model.lower():
        cli_model = "haiku"

    cmd = [
        "claude",
        "-p",
        "--output-format", "json",
        "--no-session-persistence",
        "--model", cli_model,
        "--system-prompt", system_prompt,
        "--json-schema", json.dumps(json_schema),
        "--tools", "",
        "--effort", "high",
    ]

    logger.info(f"Calling claude CLI (model={cli_model}, timeout={timeout}s)")
    logger.debug(f"User message length: {len(user_message)} chars")

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(input=user_message.encode("utf-8")),
            timeout=timeout,
        )

        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")

        if proc.returncode != 0:
            logger.error(f"claude CLI exited with code {proc.returncode}")
            if stderr:
                logger.error(f"stderr: {stderr[:500]}")
            return None

        if stderr:
            logger.debug(f"claude CLI stderr: {stderr[:300]}")

        response = json.loads(stdout)

        if response.get("is_error"):
            logger.error(f"claude CLI returned error: {response.get('result', '')[:500]}")
            return None

        cost = response.get("cost_usd", 0)
        duration = response.get("duration_ms", 0)
        logger.info(f"claude CLI response: cost=${cost:.4f}, duration={duration}ms")

        return response

    except asyncio.TimeoutError:
        logger.error(f"claude CLI timed out after {timeout}s")
        try:
            proc.kill()
        except Exception:
            pass
        return None
    except FileNotFoundError:
        logger.error("claude CLI not found — is it installed and in PATH?")
        return None
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse claude CLI output as JSON: {e}")
        return None
    except Exception as e:
        logger.error(f"Unexpected error calling claude CLI: {e}")
        return None


def get_plan_from_cli_response(response: dict) -> list | None:
    """Extract plan steps from the CLI response.

    Tries structured_output first, then falls back to parsing the result text.
    """
    # Primary: structured_output from --json-schema
    structured = response.get("structured_output")
    if isinstance(structured, dict) and "steps" in structured:
        return structured["steps"]

    # Fallback: parse the text result as JSON
    result_text = response.get("result", "")
    if not result_text:
        return None

    try:
        parsed = json.loads(result_text)
        if isinstance(parsed, dict) and "steps" in parsed:
            return parsed["steps"]
        if isinstance(parsed, list):
            return parsed
    except (json.JSONDecodeError, TypeError):
        pass

    # Last resort: try to find JSON array in the text
    try:
        start = result_text.index("[")
        end = result_text.rindex("]") + 1
        parsed = json.loads(result_text[start:end])
        if isinstance(parsed, list):
            return parsed
    except (ValueError, json.JSONDecodeError):
        pass

    logger.error(f"Could not extract plan from CLI response. Result preview: {result_text[:300]}")
    return None
