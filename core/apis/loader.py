"""Loads API configurations from JSON files and generates tool definitions.

Each JSON file in the apis/ directory defines one API service with its
endpoints.  The loader parses these into ``ApiEndpoint`` dataclasses and
matching OpenAI function-calling tool schemas so the Realtime API can
invoke them.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from config import API_DEFAULT_TIMEOUT_S

logger = logging.getLogger(__name__)

# JSON type -> OpenAI JSON Schema type mapping
_TYPE_MAP: dict[str, str] = {
    "string": "string",
    "integer": "integer",
    "number": "number",
    "boolean": "boolean",
    "array": "array",
    "object": "object",
}


@dataclass(frozen=True)
class ApiEndpoint:
    """Parsed endpoint configuration."""

    name: str
    description: str
    method: str  # GET, POST, PUT, DELETE, LOCAL
    base_url: str
    path: str
    parameters: dict[str, dict[str, Any]]  # name -> {type, description, required}
    auth: Optional[dict[str, str]]  # {type, key, value_env}
    handler: Optional[str]  # For LOCAL methods
    rate_limit_per_min: int
    timeout_s: float


class ApiLoader:
    """Loads API configurations from JSON files in a directory."""

    def load_all(
        self, apis_dir: Path
    ) -> tuple[list[dict[str, Any]], dict[str, ApiEndpoint]]:
        """Load all ``.json`` files in *apis_dir*.

        Returns
        -------
        tuple[list[dict], dict[str, ApiEndpoint]]
            ``(tool_definitions, endpoint_map)`` where *tool_definitions*
            is a list of OpenAI function-calling schemas and
            *endpoint_map* maps tool name to its ``ApiEndpoint``.
        """
        tool_definitions: list[dict[str, Any]] = []
        endpoint_map: dict[str, ApiEndpoint] = {}

        if not apis_dir.exists():
            logger.warning("APIs directory does not exist: %s", apis_dir)
            return tool_definitions, endpoint_map

        json_files = sorted(apis_dir.glob("*.json"))
        if not json_files:
            logger.info("No API config files found in %s", apis_dir)
            return tool_definitions, endpoint_map

        for path in json_files:
            try:
                tools, endpoints = self._load_file(path)
                tool_definitions.extend(tools)
                endpoint_map.update(endpoints)
                logger.info(
                    "Loaded API config '%s' with %d endpoint(s)",
                    path.stem,
                    len(tools),
                )
            except Exception:
                logger.exception("Failed to load API config: %s", path)

        return tool_definitions, endpoint_map

    # ── internal helpers ──────────────────────────────────────────────

    def _load_file(
        self, path: Path
    ) -> tuple[list[dict[str, Any]], dict[str, ApiEndpoint]]:
        """Parse a single JSON config file."""
        with open(path, "r", encoding="utf-8") as f:
            config = json.load(f)

        self._validate_config(config, path)

        base_url: str = config.get("base_url", "")
        auth: Optional[dict[str, str]] = config.get("auth")
        rate_limit: int = config.get("rate_limit_per_min", 0)
        default_timeout: float = config.get("timeout_s", API_DEFAULT_TIMEOUT_S)

        tools: list[dict[str, Any]] = []
        endpoints: dict[str, ApiEndpoint] = {}

        for ep_cfg in config["endpoints"]:
            name = ep_cfg["name"]
            method = ep_cfg["method"].upper()
            params: dict[str, dict[str, Any]] = ep_cfg.get("parameters", {})

            endpoint = ApiEndpoint(
                name=name,
                description=ep_cfg["description"],
                method=method,
                base_url=base_url,
                path=ep_cfg.get("path", ""),
                parameters=params,
                auth=auth,
                handler=ep_cfg.get("handler"),
                rate_limit_per_min=rate_limit,
                timeout_s=ep_cfg.get("timeout_s", default_timeout),
            )

            tool_def = self._build_tool_definition(endpoint)
            tools.append(tool_def)
            endpoints[name] = endpoint

        return tools, endpoints

    @staticmethod
    def _validate_config(config: dict[str, Any], path: Path) -> None:
        """Raise ``ValueError`` if required top-level fields are missing."""
        for key in ("name", "endpoints"):
            if key not in config:
                raise ValueError(
                    f"API config '{path.name}' missing required field: '{key}'"
                )

        if not isinstance(config["endpoints"], list) or not config["endpoints"]:
            raise ValueError(
                f"API config '{path.name}' must have at least one endpoint"
            )

        for idx, ep in enumerate(config["endpoints"]):
            for field_name in ("name", "description", "method"):
                if field_name not in ep:
                    raise ValueError(
                        f"Endpoint #{idx} in '{path.name}' missing field: '{field_name}'"
                    )

    @staticmethod
    def _build_tool_definition(endpoint: ApiEndpoint) -> dict[str, Any]:
        """Build an OpenAI function-calling tool schema from an endpoint."""
        properties: dict[str, dict[str, Any]] = {}
        required: list[str] = []

        for param_name, param_cfg in endpoint.parameters.items():
            param_type = _TYPE_MAP.get(param_cfg.get("type", "string"), "string")
            prop: dict[str, Any] = {
                "type": param_type,
                "description": param_cfg.get("description", ""),
            }

            # Propagate enum values if specified
            if "enum" in param_cfg:
                prop["enum"] = param_cfg["enum"]

            properties[param_name] = prop

            if param_cfg.get("required", False):
                required.append(param_name)

        return {
            "type": "function",
            "name": endpoint.name,
            "description": endpoint.description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }
