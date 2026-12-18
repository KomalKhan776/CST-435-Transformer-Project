"""Read settings from Streamlit secrets and refuse anything that is not read-only.

Locally the values come from ui/.streamlit/secrets.toml (git-ignored).
On Streamlit Community Cloud they come from the app's Secrets manager.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from typing import Any, Mapping


class ConfigError(RuntimeError):
    """Raised when a secret is missing or is not safe to use in the interface tier."""


@dataclass(frozen=True)
class Settings:
    api_base_url: str
    supabase_url: str
    supabase_anon_key: str
    benchmarks_view: str = "benchmarks"
    request_timeout_s: float = 120.0


def _jwt_role(key: str) -> str | None:
    """Return the 'role' claim of a legacy Supabase JWT key, or None if it is not a JWT."""
    parts = key.split(".")
    if len(parts) != 3:
        return None
    payload = parts[1] + "=" * (-len(parts[1]) % 4)
    try:
        claims = json.loads(base64.urlsafe_b64decode(payload.encode()))
    except (ValueError, json.JSONDecodeError):
        return None
    role = claims.get("role")
    return str(role) if role is not None else None


def assert_read_only_key(key: str) -> None:
    """Stop the app if someone pastes a Supabase service-role / secret key.

    Supabase has two key formats:
    * legacy JWT keys, whose payload has role = "anon" or "service_role";
    * new keys that start with "sb_publishable_" (safe) or "sb_secret_" (never here).
    """
    if key.startswith("sb_secret_"):
        raise ConfigError("SUPABASE_ANON_KEY is a Supabase *secret* key. Use the anon / publishable key.")
    role = _jwt_role(key)
    if role is not None and role != "anon":
        raise ConfigError(
            f"SUPABASE_ANON_KEY has role '{role}'. The Streamlit tier may only hold the anon key."
        )
    if role is None and not key.startswith("sb_publishable_"):
        raise ConfigError("SUPABASE_ANON_KEY does not look like a Supabase anon or publishable key.")


def load_settings(secrets: Mapping[str, Any]) -> Settings:
    """Build Settings from st.secrets (or any mapping, so it can be unit-tested)."""
    missing = [k for k in ("API_BASE_URL", "SUPABASE_URL", "SUPABASE_ANON_KEY") if not secrets.get(k)]
    if missing:
        raise ConfigError("Missing secrets: " + ", ".join(missing))
    if "SUPABASE_SERVICE_ROLE_KEY" in secrets or "SUPABASE_SERVICE_KEY" in secrets:
        raise ConfigError("Remove the service-role key from the Streamlit secrets. It belongs only on Render.")
    key = str(secrets["SUPABASE_ANON_KEY"]).strip()
    assert_read_only_key(key)
    return Settings(
        api_base_url=str(secrets["API_BASE_URL"]).strip().rstrip("/"),
        supabase_url=str(secrets["SUPABASE_URL"]).strip().rstrip("/"),
        supabase_anon_key=key,
        benchmarks_view=str(secrets.get("BENCHMARKS_VIEW", "benchmarks")),
        request_timeout_s=float(secrets.get("REQUEST_TIMEOUT_S", 120)),
    )
