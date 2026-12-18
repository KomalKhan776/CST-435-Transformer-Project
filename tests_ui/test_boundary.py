"""The three-cloud boundary, checked automatically: no model code and no SQL writes in ui/."""
import re
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / "ui"
SOURCES = {p: p.read_text(encoding="utf-8") for p in UI.rglob("*.py")}

MODEL_LIBS = re.compile(r"^\s*(import|from)\s+(torch|transformers|tensorflow|jax|sentencepiece|onnxruntime)\b", re.M)
WRITE_PATTERNS = re.compile(
    r"\.(insert|upsert|update|delete|rpc)\(|requests\.(post|put|patch|delete)\(|"
    r"\b(INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|CREATE\s+TABLE|DROP\s+)|psycopg|sqlalchemy|supabase\s+import",
    re.I)


def test_no_model_code_in_ui():
    offenders = [str(p) for p, s in SOURCES.items() if MODEL_LIBS.search(s)]
    assert not offenders, offenders


def test_no_sql_write_path_in_ui():
    offenders = [str(p) for p, s in SOURCES.items() if WRITE_PATTERNS.search(s)]
    assert not offenders, offenders


def test_requirements_have_no_model_or_db_driver():
    reqs = (UI / "requirements.txt").read_text().lower()
    for banned in ("torch", "transformers", "psycopg", "sqlalchemy", "supabase"):
        assert banned not in reqs


def test_no_secrets_committed():
    assert not (UI / ".streamlit" / "secrets.toml").exists() or "secrets.toml" in \
        (UI / ".gitignore").read_text()
    for p, s in SOURCES.items():
        assert "service_role" not in s or p.name == "config.py", p
