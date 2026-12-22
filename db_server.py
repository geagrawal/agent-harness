"""MCP server exposing read-only SQLite tools over stdio.

Usage: python db_server.py path/to/database.sqlite
Transport: one JSON-RPC 2.0 message per line on stdin/stdout. Standard library only.
"""
import json
import re
import sqlite3
import sys
import time

SERVER_INFO = {"name": "devpilot-db", "version": "0.1.0"}
DEFAULT_PROTOCOL = "2025-06-18"
MAX_ROWS = 50
QUERY_SECONDS = 3.0


def connect(path):
    return sqlite3.connect("file:" + path + "?mode=ro", uri=True)          # read-only at the engine level


def table_names(con):
    return [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]


def check_table(con, table):
    if table not in table_names(con):
        raise ValueError("unknown table '%s'. Tables: %s" % (table, ", ".join(table_names(con))))
    return '"' + table + '"'


def check_select(sql):
    """Accept exactly one statement that starts with SELECT or WITH."""
    text = re.sub(r"--[^\n]*", " ", str(sql))
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S).strip().rstrip(";").strip()
    if ";" in text:
        raise ValueError("only one statement is allowed")
    if not re.match(r"(?is)^(select|with)\b", text):
        raise ValueError("only SELECT queries are allowed")
    return text


def format_rows(columns, rows, truncated=False):
    lines = [" | ".join(columns)] + [" | ".join("NULL" if v is None else str(v) for v in row) for row in rows]
    note = "(%d rows%s)" % (len(rows), ", truncated to the first %d" % MAX_ROWS if truncated else "")
    return "\n".join(lines + [note])


def list_tables(con):
    return "\n".join("%s (%d rows)" % (t, con.execute('SELECT COUNT(*) FROM "%s"' % t).fetchone()[0]) for t in table_names(con))


def describe_table(con, table):
    quoted = check_table(con, table)
    cols = ["%s %s%s" % (r[1], r[2] or "", " PRIMARY KEY" if r[5] else "") for r in con.execute("PRAGMA table_info(%s)" % quoted)]
    fks = ["%s -> %s.%s" % (r[3], r[2], r[4]) for r in con.execute("PRAGMA foreign_key_list(%s)" % quoted)]
    return "columns:\n  " + "\n  ".join(cols) + ("\nforeign keys:\n  " + "\n  ".join(fks) if fks else "")


def sample_rows(con, table, n=3):
    quoted = check_table(con, table)
    cur = con.execute("SELECT * FROM %s LIMIT ?" % quoted, (max(1, min(int(n), 10)),))
    return format_rows([d[0] for d in cur.description], cur.fetchall())


def run_query(con, sql):
    text = check_select(sql)
    deadline = time.time() + QUERY_SECONDS
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)   # non-zero return interrupts the query
    try:
        cur = con.execute(text)
        rows = cur.fetchmany(MAX_ROWS + 1)
        return format_rows([d[0] for d in cur.description], rows[:MAX_ROWS], truncated=len(rows) > MAX_ROWS)
    finally:
        con.set_progress_handler(None, 0)


def _obj(properties=None, required=None):
    return {"type": "object", "properties": properties or {}, "required": required or []}


TABLE_ARG = {"table": {"type": "string", "description": "Exact table name"}}
TOOLS = {
    "list_tables": (list_tables, "List the tables in the database with their row counts.", _obj()),
    "describe_table": (describe_table, "Show the columns, types, and foreign keys of one table.", _obj(TABLE_ARG, ["table"])),
    "sample_rows": (sample_rows, "Show a few example rows from one table.",
                    _obj(dict(TABLE_ARG, n={"type": "integer", "description": "Number of rows, 1 to 10"}), ["table"])),
    "run_query": (run_query, "Run one read-only SQL SELECT query (SQLite dialect). Returns at most %d rows." % MAX_ROWS,
                  _obj({"sql": {"type": "string", "description": "A single SELECT statement"}}, ["sql"])),
}


def handle(con, method, params):
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion", DEFAULT_PROTOCOL),
                "capabilities": {"tools": {}}, "serverInfo": SERVER_INFO}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [{"name": n, "description": d, "inputSchema": s} for n, (_, d, s) in TOOLS.items()]}
    if method == "tools/call":
        name = params.get("name")
        if name not in TOOLS:
            raise LookupError("unknown tool: %s" % name)
        try:
            text, is_error = TOOLS[name][0](con, **(params.get("arguments") or {})), False
        except Exception as e:                       # tool failures go back to the model as readable text
            text, is_error = "ERROR: %s" % e, True
        return {"content": [{"type": "text", "text": text}], "isError": is_error}
    raise LookupError("method not found: %s" % method)


def main():
    con = connect(sys.argv[1])
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if "id" not in msg:                          # a notification: nothing to answer
            continue
        try:
            reply = {"jsonrpc": "2.0", "id": msg["id"], "result": handle(con, msg.get("method"), msg.get("params") or {})}
        except LookupError as e:
            reply = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": str(e)}}
        except Exception as e:
            reply = {"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603, "message": str(e)}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
