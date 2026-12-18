import base64
import json

import pytest

from triodeck.config import ConfigError, load_settings


def fake_jwt(role: str) -> str:
    enc = lambda d: base64.urlsafe_b64encode(json.dumps(d).encode()).decode().rstrip("=")
    return f"{enc({'alg': 'HS256'})}.{enc({'role': role, 'iss': 'supabase'})}.signature"


BASE = {"API_BASE_URL": "https://x.onrender.com/", "SUPABASE_URL": "https://abc.supabase.co"}


def test_anon_jwt_is_accepted():
    s = load_settings({**BASE, "SUPABASE_ANON_KEY": fake_jwt("anon")})
    assert s.api_base_url == "https://x.onrender.com"  # trailing slash removed


def test_publishable_key_is_accepted():
    load_settings({**BASE, "SUPABASE_ANON_KEY": "sb_publishable_abc123"})


@pytest.mark.parametrize("key", [fake_jwt("service_role"), "sb_secret_abc123", "not-a-key"])
def test_write_capable_or_unknown_keys_are_refused(key):
    with pytest.raises(ConfigError):
        load_settings({**BASE, "SUPABASE_ANON_KEY": key})


def test_service_role_secret_present_is_refused():
    with pytest.raises(ConfigError):
        load_settings({**BASE, "SUPABASE_ANON_KEY": fake_jwt("anon"), "SUPABASE_SERVICE_ROLE_KEY": "x"})


def test_missing_secrets_are_reported():
    with pytest.raises(ConfigError, match="API_BASE_URL"):
        load_settings({"SUPABASE_URL": "u", "SUPABASE_ANON_KEY": "sb_publishable_x"})
