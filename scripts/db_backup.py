"""Backup and restore helper for the LGPD AI Gateway PostgreSQL database."""

import argparse
from datetime import datetime, timezone
import gzip
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BACKUP_DIR = ROOT / "backups"
_IDENT_RE = re.compile(r"^[A-Za-z0-9_]{1,63}$")


def _validate_ident(value: str, label: str) -> str:
    if not _IDENT_RE.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def _compose_db(args: list[str], *, input_bytes: bytes | None = None) -> bytes:
    cmd = ["docker", "compose", "exec", "-T", "db", *args]
    res = subprocess.run(cmd, cwd=str(ROOT), input=input_bytes, capture_output=True)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Command {' '.join(cmd)} failed: {err}")
    return res.stdout


def backup(out_path: Path | None, db_name: str, db_user: str) -> Path:
    _validate_ident(db_name, "database name")
    _validate_ident(db_user, "database user")
    DEFAULT_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    if out_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        out_path = DEFAULT_BACKUP_DIR / f"{db_name}-{stamp}.sql.gz"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_sql = _compose_db(
        ["pg_dump", "-U", db_user, "-d", db_name, "--clean", "--if-exists", "--no-owner"]
    )
    if not raw_sql.strip():
        raise RuntimeError("pg_dump produced empty output")
    out_path.write_bytes(gzip.compress(raw_sql, compresslevel=6))
    return out_path


def restore(backup_path: Path, db_name: str, db_user: str) -> None:
    _validate_ident(db_name, "database name")
    _validate_ident(db_user, "database user")
    if not backup_path.is_file():
        raise FileNotFoundError(f"Backup file not found: {backup_path}")
    raw = backup_path.read_bytes()
    sql_bytes = gzip.decompress(raw) if backup_path.suffix == ".gz" else raw
    if not sql_bytes.strip():
        raise RuntimeError("Backup file is empty")
    _compose_db(
        ["psql", "-v", "ON_ERROR_STOP=1", "-U", db_user, "-d", db_name],
        input_bytes=sql_bytes,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PostgreSQL backup/restore via docker compose")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bak = sub.add_parser("backup", help="Dump database to compressed .sql.gz")
    p_bak.add_argument("--out", type=Path, default=None, help="Output file path")
    p_bak.add_argument("--db", default="gateway", help="Database name (default: gateway)")
    p_bak.add_argument("--user", default="gateway", help="Database user (default: gateway)")

    p_res = sub.add_parser("restore", help="Restore database from .sql or .sql.gz")
    p_res.add_argument("--file", type=Path, required=True, help="Backup file path")
    p_res.add_argument("--db", default="gateway", help="Target database (default: gateway)")
    p_res.add_argument("--user", default="gateway", help="Database user (default: gateway)")

    args = parser.parse_args(argv)
    if args.command == "backup":
        path = backup(args.out, args.db, args.user)
        print(f"Backup saved: {path} ({path.stat().st_size} bytes)")
        return 0
    restore(args.file, args.db, args.user)
    print(f"Restore completed into database '{args.db}' from {args.file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
