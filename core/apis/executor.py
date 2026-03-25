"""Executes API calls (HTTP and LOCAL) based on loaded configurations.

This module is intentionally synchronous — ``ToolExecutor.execute()`` in
``core.voice.tools`` is synchronous, and mixing in async would add
complexity without benefit given the Realtime API's threading model.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from core.apis.loader import ApiEndpoint

logger = logging.getLogger(__name__)

_MAX_RESPONSE_CHARS = 2000


class ApiExecutor:
    """Executes HTTP API calls based on loaded configurations.

    Parameters
    ----------
    endpoint_map : dict[str, ApiEndpoint]
        Mapping of tool name to its parsed endpoint config, as returned by
        ``ApiLoader.load_all()``.
    timeout : float
        Default HTTP timeout in seconds, used when the endpoint config
        does not specify one.
    """

    def __init__(
        self,
        endpoint_map: dict[str, ApiEndpoint],
        timeout: float = 10.0,
    ) -> None:
        self._endpoints = endpoint_map
        self._timeout = timeout
        self._lock = threading.Lock()
        self._rate_trackers: dict[str, deque[float]] = {}

        # Built-in LOCAL handlers
        self._local_handlers: dict[str, Any] = {
            "current_time": self._handle_current_time,
            "current_date": self._handle_current_date,
        }

    # ── public interface ──────────────────────────────────────────────

    def can_handle(self, tool_name: str) -> bool:
        """Return ``True`` if *tool_name* is a registered API endpoint."""
        return tool_name in self._endpoints

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Execute an API call synchronously.

        Returns a JSON string suitable for returning as a function-call
        output to the Realtime API.
        """
        endpoint = self._endpoints.get(tool_name)
        if endpoint is None:
            return json.dumps({"error": f"Unknown API tool: {tool_name}"})

        # ── Rate limiting ─────────────────────────────────────────
        if endpoint.rate_limit_per_min > 0:
            error = self._check_rate_limit(tool_name, endpoint.rate_limit_per_min)
            if error:
                return error

        # ── Dispatch ──────────────────────────────────────────────
        try:
            if endpoint.method == "LOCAL":
                return self._dispatch_local(endpoint, arguments)
            return self._dispatch_http(endpoint, arguments)
        except Exception as exc:
            logger.exception("API executor error for '%s'", tool_name)
            return json.dumps({"error": f"Execution failed: {exc}"})

    # ── rate limiting ─────────────────────────────────────────────────

    def _check_rate_limit(self, tool_name: str, limit_per_min: int) -> str | None:
        """Return an error JSON string if rate limit is exceeded, else ``None``."""
        now = time.monotonic()
        with self._lock:
            tracker = self._rate_trackers.setdefault(tool_name, deque())
            # Prune entries older than 60 seconds
            while tracker and (now - tracker[0]) > 60.0:
                tracker.popleft()
            if len(tracker) >= limit_per_min:
                logger.warning(
                    "Rate limit hit for '%s' (%d/min)", tool_name, limit_per_min
                )
                return json.dumps({
                    "error": f"Rate limit exceeded for {tool_name}. "
                    f"Max {limit_per_min} calls per minute."
                })
            tracker.append(now)
        return None

    # ── LOCAL dispatch ────────────────────────────────────────────────

    def _dispatch_local(
        self, endpoint: ApiEndpoint, arguments: dict[str, Any]
    ) -> str:
        """Route to a built-in local handler."""
        handler_name = endpoint.handler
        if not handler_name:
            return json.dumps({"error": f"No handler specified for LOCAL endpoint '{endpoint.name}'"})

        handler = self._local_handlers.get(handler_name)
        if handler is None:
            return json.dumps({"error": f"Unknown local handler: '{handler_name}'"})

        return handler(**arguments)

    # ── HTTP dispatch ─────────────────────────────────────────────────

    def _dispatch_http(
        self, endpoint: ApiEndpoint, arguments: dict[str, Any]
    ) -> str:
        """Build and execute an HTTP request."""
        url = endpoint.base_url + endpoint.path
        headers: dict[str, str] = {}
        params: dict[str, Any] = {}
        body: dict[str, Any] | None = None
        timeout = endpoint.timeout_s or self._timeout

        # ── Auth ──────────────────────────────────────────────────
        if endpoint.auth:
            self._apply_auth(endpoint.auth, headers, params)

        # ── Build request params / body ───────────────────────────
        if endpoint.method in ("GET", "DELETE"):
            # All arguments go as query parameters
            for key, value in arguments.items():
                params[key] = value
        else:
            # POST, PUT, PATCH — arguments go in the JSON body
            body = arguments

        # ── Execute ───────────────────────────────────────────────
        try:
            with httpx.Client(timeout=timeout) as client:
                response = client.request(
                    method=endpoint.method,
                    url=url,
                    headers=headers,
                    params=params,
                    json=body,
                )
                response.raise_for_status()
                text = response.text
        except httpx.TimeoutException:
            return json.dumps({"error": f"Request to {endpoint.name} timed out after {timeout}s"})
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            detail = exc.response.text[:500]
            logger.warning(
                "HTTP %d from '%s': %s", status, endpoint.name, detail
            )
            return json.dumps({"error": f"HTTP {status}", "detail": detail})
        except httpx.HTTPError as exc:
            return json.dumps({"error": f"HTTP request failed: {exc}"})

        # ── Truncate for AI context ───────────────────────────────
        if len(text) > _MAX_RESPONSE_CHARS:
            text = text[:_MAX_RESPONSE_CHARS] + "... [truncated]"

        return text

    # ── auth helpers ──────────────────────────────────────────────────

    @staticmethod
    def _apply_auth(
        auth: dict[str, str],
        headers: dict[str, str],
        params: dict[str, Any],
    ) -> None:
        """Apply authentication to the request based on auth config."""
        auth_type = auth.get("type", "")
        value: str | None = None

        if "value_env" in auth:
            value = os.getenv(auth["value_env"])
            if not value:
                logger.debug(
                    "Auth env var '%s' not set — skipping auth",
                    auth["value_env"],
                )
                return
        elif "value" in auth:
            value = auth["value"]
        else:
            return

        if auth_type == "header":
            key = auth.get("key", "Authorization")
            headers[key] = value
        elif auth_type == "bearer_token":
            headers["Authorization"] = f"Bearer {value}"
        elif auth_type == "query_param":
            key = auth.get("key", "api_key")
            params[key] = value
        else:
            logger.warning("Unknown auth type: '%s'", auth_type)

    # ── LOCAL handler implementations ─────────────────────────────────

    @staticmethod
    def _handle_current_time() -> str:
        """Return current local time with timezone info."""
        try:
            local_tz = datetime.now(timezone.utc).astimezone().tzinfo
            now = datetime.now(local_tz)
            tz_name = str(local_tz)
            # Attempt to get a proper IANA timezone name
            try:
                import tzlocal
                tz_name = str(tzlocal.get_localzone())
            except ImportError:
                pass
        except Exception:
            now = datetime.now()
            tz_name = "local"

        return json.dumps({
            "time": now.strftime("%H:%M:%S"),
            "timezone": tz_name,
            "iso": now.isoformat(),
        })

    @staticmethod
    def _handle_current_date() -> str:
        """Return current date in a readable format."""
        now = datetime.now()
        return json.dumps({
            "date": now.strftime("%B %d, %Y"),
            "day": now.strftime("%A"),
            "iso": now.strftime("%Y-%m-%d"),
        })
