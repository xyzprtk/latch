from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from latch.core.sqlite_connection import connect_sqlite
from latch.private import private_file


@dataclass(frozen=True)
class Migration:
    version: int
    description: str
    sql: str


MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        description="create events table",
        sql="""
CREATE TABLE events (
    session_id TEXT NOT NULL,
    seq INTEGER NOT NULL CHECK (seq >= 1),
    timestamp TEXT NOT NULL,
    schema_version INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (session_id, seq)
);
CREATE INDEX idx_events_event_type ON events(event_type);
""",
    ),
)


def apply_migrations(db_path: Path) -> None:
    db_path = Path(db_path)
    private_file(db_path)
    conn = connect_sqlite(db_path)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version INTEGER PRIMARY KEY, "
            "description TEXT NOT NULL, "
            "applied_at TEXT NOT NULL)"
        )
        applied = {
            row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
        }
        for migration in sorted(MIGRATIONS, key=lambda item: item.version):
            if migration.version in applied:
                continue
            now = datetime.now(UTC).isoformat()
            description = migration.description.replace("'", "''")
            script = (
                "BEGIN IMMEDIATE;\n"
                f"{migration.sql}\n"
                "INSERT INTO schema_migrations (version, description, applied_at) "
                f"VALUES ({migration.version}, '{description}', '{now}');\n"
                "COMMIT;\n"
            )
            conn.executescript(script)
            applied.add(migration.version)
    finally:
        conn.close()
