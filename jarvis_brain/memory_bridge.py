"""3-Tier Infinite Memory Bridge (Zero KV bloat, zero system-prompt mutation).

- Tier A: Direct shared Mnemosyne (`~/.hermes/state/mnemosyne`, `link_profiles: true`).
- Tier B: Cross-channel June history via read-only SQLite URI (`~/.hermes/state.db`, `messages_fts` + `sessions`).
"""
from __future__ import annotations

import json
import re
import sqlite3
import time
import urllib.parse
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

MNEMOSYNE_DIR = Path.home() / ".hermes" / "state" / "mnemosyne"
REAL_MNEMOSYNE_DB = Path.home() / ".hermes" / "mnemosyne" / "data" / "mnemosyne.db"
HERMES_STATE_DB = Path.home() / ".hermes" / "state.db"

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_CANDIDATE_DB_NAMES = (
    "mnemosyne.db",
    "memory.db",
    "memories.db",
    "state.db",
    "store.sqlite",
    "mnemosyne.sqlite",
)


def _sqlite_ro_uri(db_path: Path) -> str:
    quoted = urllib.parse.quote(str(db_path.resolve()))
    return f"file:{quoted}?mode=ro"


def _resolve_mnemosyne_db(mnemosyne_path: Optional[Path] = None) -> Optional[Path]:
    """Locate the shared Mnemosyne SQLite database (real Hermes DB first, then fallback dir)."""
    if mnemosyne_path is None and REAL_MNEMOSYNE_DB.is_file():
        return REAL_MNEMOSYNE_DB
    base = Path(mnemosyne_path) if mnemosyne_path is not None else MNEMOSYNE_DIR
    if base.is_file():
        return base
    if not base.exists() or not base.is_dir():
        return None
    for name in _CANDIDATE_DB_NAMES:
        cand = base / name
        if cand.is_file():
            return cand
    for pattern in ("*.db", "*.sqlite", "*.sqlite3"):
        found = sorted(base.glob(pattern))
        if found:
            return found[0]
    return None


def _ensure_mnemosyne_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT '',
            profile TEXT NOT NULL DEFAULT 'shared',
            link_profiles INTEGER NOT NULL DEFAULT 1,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            content, tags, content='memories', content_rowid='id'
        )
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
            INSERT INTO memories_fts(rowid, content, tags) VALUES (new.id, new.content, new.tags);
        END
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, tags) VALUES ('delete', old.id, old.content, old.tags);
        END
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
            INSERT INTO memories_fts(memories_fts, rowid, content, tags) VALUES ('delete', old.id, old.content, old.tags);
            INSERT INTO memories_fts(rowid, content, tags) VALUES (new.id, new.content, new.tags);
        END
        """
    )
    conn.commit()


def _safe_fts_query(query: str) -> str:
    tokens = _TOKEN_RE.findall(query or "")
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"*' if len(t) >= 3 else f'"{t}"' for t in tokens[:8])


def _detect_memory_table(conn: sqlite3.Connection) -> Optional[tuple[str, str, str]]:
    """Detect (table_name, content_col, tags_col) for existing Mnemosyne schemas."""
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    tables = [r[0] for r in rows]
    preferred = ("memories", "facts", "entries", "items", "notes")
    ordered = [t for t in preferred if t in tables] + [
        t for t in tables if t not in preferred and not t.endswith("_fts") and "_fts_" not in t
    ]
    for tbl in ordered:
        cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
        col_low = {c.lower(): c for c in cols}
        content_col = next(
            (col_low[k] for k in ("content", "fact", "text", "memory", "body", "value") if k in col_low),
            None,
        )
        if not content_col:
            continue
        tags_col = next((col_low[k] for k in ("tags", "tag", "labels", "category") if k in col_low), "")
        return tbl, content_col, tags_col
    return None


def jarvis_recall(
    query: str,
    *,
    limit: int = 6,
    mnemosyne_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Recall shared facts from Mnemosyne (`link_profiles: true`). Handles missing DB gracefully."""
    t0 = time.perf_counter()
    q = (query or "").strip()
    db = _resolve_mnemosyne_db(mnemosyne_path)
    if db is None:
        return {
            "ok": False,
            "error": "mnemosyne_unavailable",
            "link_profiles": True,
            "results": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    try:
        conn = sqlite3.connect(_sqlite_ro_uri(db), uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "error": f"mnemosyne_open_failed: {exc}",
            "link_profiles": True,
            "results": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    try:
        table_names = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table','virtual table')").fetchall()
        }
        results: list[dict[str, Any]] = []

        if "memories" in table_names and "memories_fts" in table_names and q:
            fts_q = _safe_fts_query(q)
            if fts_q:
                try:
                    rows = conn.execute(
                        """
                        SELECT m.id, m.content, m.tags, m.profile, m.created_at
                        FROM memories_fts f
                        JOIN memories m ON m.id = f.rowid
                        WHERE memories_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (fts_q, max(1, int(limit))),
                    ).fetchall()
                    results = [dict(r) for r in rows]
                except sqlite3.Error:
                    results = []

        if not results:
            detected = _detect_memory_table(conn)
            if detected is None:
                return {
                    "ok": True,
                    "link_profiles": True,
                    "db": str(db),
                    "results": [],
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            tbl, content_col, tags_col = detected
            cols = [r[1] for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
            col_low = {c.lower() for c in cols}
            ts_col = "created_at" if "created_at" in col_low else ("ts" if "ts" in col_low else "")
            id_col = "id" if "id" in col_low else "rowid"
            select_tags = f"{tags_col} AS tags" if tags_col else "'' AS tags"
            select_ts = f"{ts_col} AS created_at" if ts_col else "NULL AS created_at"
            order_sql = f"ORDER BY {ts_col} DESC" if ts_col else f"ORDER BY {id_col} DESC"

            if q:
                tokens = _TOKEN_RE.findall(q.lower())[:6]
                if tokens:
                    where_clauses = []
                    params: list[Any] = []
                    for tok in tokens:
                        like_val = f"%{tok}%"
                        if tags_col:
                            where_clauses.append(f"(LOWER({content_col}) LIKE ? OR LOWER({tags_col}) LIKE ?)")
                            params.extend([like_val, like_val])
                        else:
                            where_clauses.append(f"LOWER({content_col}) LIKE ?")
                            params.append(like_val)
                    where_sql = " OR ".join(where_clauses)
                    params.append(max(1, int(limit)))
                    rows = conn.execute(
                        f"SELECT {id_col} AS id, {content_col} AS content, {select_tags}, {select_ts} "
                        f"FROM {tbl} WHERE {where_sql} {order_sql} LIMIT ?",
                        params,
                    ).fetchall()
                    results = [dict(r) for r in rows]
            else:
                rows = conn.execute(
                    f"SELECT {id_col} AS id, {content_col} AS content, {select_tags}, {select_ts} "
                    f"FROM {tbl} {order_sql} LIMIT ?",
                    (max(1, int(limit)),),
                ).fetchall()
                results = [dict(r) for r in rows]

        return {
            "ok": True,
            "link_profiles": True,
            "db": str(db),
            "results": results,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "error": f"mnemosyne_query_failed: {exc}",
            "link_profiles": True,
            "results": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        conn.close()


def jarvis_remember(
    fact: str,
    tags: str = "",
    *,
    mnemosyne_path: Optional[Path] = None,
    profile: str = "jarvis",
    create_if_missing: bool = False,
) -> dict[str, Any]:
    """Store a shared fact into Mnemosyne (`link_profiles: true`). Handles missing DB gracefully."""
    t0 = time.perf_counter()
    clean_fact = (fact or "").strip()
    if not clean_fact:
        return {"ok": False, "error": "empty_fact", "link_profiles": True}

    db = _resolve_mnemosyne_db(mnemosyne_path)
    if db is None:
        if not create_if_missing:
            return {
                "ok": False,
                "error": "mnemosyne_unavailable",
                "link_profiles": True,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        base = Path(mnemosyne_path) if mnemosyne_path is not None else MNEMOSYNE_DIR
        db = base if base.suffix in (".db", ".sqlite", ".sqlite3") else (base / "mnemosyne.db")
        db.parent.mkdir(parents=True, exist_ok=True)

    try:
        conn = sqlite3.connect(str(db), timeout=2.0)
        existing_tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        now = time.time()
        detected = _detect_memory_table(conn) if existing_tables else None
        if detected is not None and detected[0] != "memories":
            tbl, content_col, tags_col = detected
            if tags_col:
                cur = conn.execute(
                    f"INSERT INTO {tbl} ({content_col}, {tags_col}) VALUES (?, ?)",
                    (clean_fact, (tags or "").strip()),
                )
            else:
                cur = conn.execute(f"INSERT INTO {tbl} ({content_col}) VALUES (?)", (clean_fact,))
            row_id = cur.lastrowid
        elif "memories" in existing_tables:
            m_cols = {r[1] for r in conn.execute("PRAGMA table_info(memories)").fetchall()}
            if "tags" in m_cols and "link_profiles" in m_cols:
                cur = conn.execute(
                    "INSERT INTO memories (content, tags, profile, link_profiles, created_at, updated_at) "
                    "VALUES (?, ?, ?, 1, ?, ?)",
                    (clean_fact, (tags or "").strip(), profile, now, now),
                )
                row_id = cur.lastrowid
            else:
                # Real Hermes Mnemosyne schema (TEXT id, source, timestamp, session_id, importance, metadata_json)
                row_id = uuid.uuid4().hex[:16]
                iso_ts = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
                meta = json.dumps({"tags": (tags or "").strip(), "profile": profile, "link_profiles": True})
                conn.execute(
                    "INSERT INTO memories (id, content, source, timestamp, session_id, importance, metadata_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (row_id, clean_fact, "jarvis", iso_ts, profile, 0.7, meta),
                )
        else:
            _ensure_mnemosyne_schema(conn)
            cur = conn.execute(
                "INSERT INTO memories (content, tags, profile, link_profiles, created_at, updated_at) "
                "VALUES (?, ?, ?, 1, ?, ?)",
                (clean_fact, (tags or "").strip(), profile, now, now),
            )
            row_id = cur.lastrowid
        conn.commit()
        conn.close()
        return {
            "ok": True,
            "id": row_id,
            "content": clean_fact,
            "tags": (tags or "").strip(),
            "link_profiles": True,
            "db": str(db),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "error": f"mnemosyne_write_failed: {exc}",
            "link_profiles": True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def jarvis_past_chats(
    query: str,
    days: int = 7,
    *,
    limit: int = 8,
    state_db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Query `~/.hermes/state.db` (`messages_fts` + `sessions`) via read-only SQLite URI (`mode=ro`)."""
    t0 = time.perf_counter()
    db = Path(state_db_path) if state_db_path is not None else HERMES_STATE_DB
    if not db.is_file():
        return {
            "ok": False,
            "error": "state_db_unavailable",
            "mode": "ro",
            "results": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    q = (query or "").strip()
    cutoff_ts = time.time() - (max(1, int(days)) * 86400.0)
    uri = _sqlite_ro_uri(db)

    try:
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "error": f"state_db_open_failed: {exc}",
            "mode": "ro",
            "results": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    try:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table','virtual table')"
            ).fetchall()
        }
        has_sessions = "sessions" in tables
        has_messages = "messages" in tables
        has_fts = "messages_fts" in tables

        msg_cols = {r[1] for r in conn.execute("PRAGMA table_info(messages)").fetchall()} if has_messages else set()
        sess_cols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()} if has_sessions else set()

        ts_expr = "m.timestamp" if "timestamp" in msg_cols else ("m.created_at" if "created_at" in msg_cols else "0")
        role_expr = "m.role" if "role" in msg_cols else "''"
        content_col = "content" if "content" in msg_cols else ("text" if "text" in msg_cols else "body")
        sess_title_expr = "s.title" if "title" in sess_cols else "''"
        sess_src_expr = "s.source" if "source" in sess_cols else ("s.platform" if "platform" in sess_cols else "''")
        join_sql = (
            "LEFT JOIN sessions s ON s.id = m.session_id"
            if (has_sessions and "session_id" in msg_cols and "id" in sess_cols)
            else ""
        )

        rows: list[sqlite3.Row] = []
        if has_fts and has_messages and q:
            fts_q = _safe_fts_query(q)
            if fts_q:
                try:
                    sql = (
                        f"SELECT m.id, m.session_id, {role_expr} AS role, m.{content_col} AS content, "
                        f"{ts_expr} AS ts, {sess_title_expr} AS session_title, {sess_src_expr} AS source "
                        f"FROM messages_fts f "
                        f"JOIN messages m ON m.id = f.rowid "
                        f"{join_sql} "
                        f"WHERE messages_fts MATCH ? "
                        f"AND ({ts_expr} IS NULL OR {ts_expr} >= ?) "
                        f"ORDER BY {ts_expr} DESC LIMIT ?"
                    )
                    rows = conn.execute(sql, (fts_q, cutoff_ts, max(1, int(limit)))).fetchall()
                except sqlite3.Error:
                    rows = []

        if not rows and has_messages:
            if q:
                sql = (
                    f"SELECT m.id, m.session_id, {role_expr} AS role, m.{content_col} AS content, "
                    f"{ts_expr} AS ts, {sess_title_expr} AS session_title, {sess_src_expr} AS source "
                    f"FROM messages m {join_sql} "
                    f"WHERE LOWER(m.{content_col}) LIKE ? "
                    f"AND ({ts_expr} IS NULL OR {ts_expr} >= ?) "
                    f"ORDER BY {ts_expr} DESC LIMIT ?"
                )
                rows = conn.execute(sql, (f"%{q.lower()}%", cutoff_ts, max(1, int(limit)))).fetchall()
            else:
                sql = (
                    f"SELECT m.id, m.session_id, {role_expr} AS role, m.{content_col} AS content, "
                    f"{ts_expr} AS ts, {sess_title_expr} AS session_title, {sess_src_expr} AS source "
                    f"FROM messages m {join_sql} "
                    f"WHERE ({ts_expr} IS NULL OR {ts_expr} >= ?) "
                    f"ORDER BY {ts_expr} DESC LIMIT ?"
                )
                rows = conn.execute(sql, (cutoff_ts, max(1, int(limit)))).fetchall()

        results = []
        for r in rows:
            snippet = " ".join(str(r["content"] or "").split())[:240]
            results.append(
                {
                    "id": r["id"],
                    "session_id": r["session_id"],
                    "role": r["role"],
                    "snippet": snippet,
                    "ts": r["ts"],
                    "session_title": r["session_title"] or "",
                    "source": r["source"] or "",
                }
            )

        return {
            "ok": True,
            "mode": "ro",
            "db": str(db),
            "days": int(days),
            "results": results,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "error": f"state_db_query_failed: {exc}",
            "mode": "ro",
            "results": [],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
    finally:
        conn.close()


def get_top_cross_channel_highlight(
    *,
    days: int = 2,
    state_db_path: Optional[Path] = None,
) -> str:
    """Return a tiny 1-line highlight from recent cross-channel chats (for Turn-1 Continuity Capsule)."""
    res = jarvis_past_chats("", days=days, limit=1, state_db_path=state_db_path)
    if not res.get("ok") or not res.get("results"):
        return ""
    item = res["results"][0]
    src = item.get("source") or item.get("session_title") or "chat"
    snip = " ".join(str(item.get("snippet") or "").split())[:80]
    if not snip:
        return ""
    return f"{src}: {snip}"


def format_result_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False)
