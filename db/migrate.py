"""Apply db/migrations/*.sql to the database in DATABASE_URL (your Supabase session-pooler URI).

    python -m db.migrate

The easier way for Supabase: open SQL Editor, paste db/migrations/001_trioformer.sql, press Run.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MIGRATIONS = ROOT / "db" / "migrations"


def load_dotenv() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            line = line.split("#", 1)[0].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def migrate(url: str) -> list[str]:
    import psycopg

    applied = []
    with psycopg.connect(url, autocommit=True, prepare_threshold=None) as conn:
        for f in sorted(MIGRATIONS.glob("*.sql")):
            conn.execute(f.read_text())
            applied.append(f.name)
    return applied


def main() -> None:
    load_dotenv()
    url = os.getenv("DATABASE_URL")
    if not url:
        sys.exit("DATABASE_URL is not set. Put it in .env (see .env.example).")
    for name in migrate(url):
        print(f"applied {name}")


if __name__ == "__main__":
    main()
