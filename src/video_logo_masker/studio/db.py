"""SQLite persistence: jobs (the queue), job events, datasets, models, exports. WAL mode, one connection per call."""
from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path

SCHEMA = """
create table if not exists jobs(
  id integer primary key, kind text not null, queue text not null, status text not null, title text,
  params text, progress text, result text, error text, log_path text,
  created real, started real, finished real, updated real, worker_pid integer, cancel_requested integer default 0,
  parent_id integer);
create index if not exists jobs_queue_status on jobs(queue, status);
create table if not exists events(id integer primary key, job_id integer, ts real, level text, message text);
create index if not exists events_job on events(job_id);
create table if not exists datasets(
  id integer primary key, name text unique not null, kind text, path text unique not null, source text,
  class_map text, stats text, status text, created real, job_id integer);
create table if not exists models(
  id integer primary key, name text not null, path text unique not null, sha256 text, kind text, source text,
  created real, metrics text, meta text, approved integer default 0, job_id integer);
create table if not exists exports(
  id integer primary key, job_id integer, input text, output text, status text, error text, report text,
  model text, model_sha text, config text, elapsed_s real, speed real, created real);
create table if not exists kv(key text primary key, value text, updated real);
create table if not exists model_events(id integer primary key, model_id integer, ts real, action text, detail text);
"""
MIGRATIONS = {"models": [("version", "integer"), ("parent_id", "integer"), ("notes", "text"), ("tags", "text"),
                         ("lineage", "text"), ("deleted", "integer default 0")],
              "jobs": [("priority", "integer default 0"), ("vram_need_mb", "real"), ("gpu", "text"), ("seq", "real")]}

JSON_COLS = {"params", "progress", "result", "source", "class_map", "stats", "metrics", "meta", "config", "value",
             "tags", "lineage", "detail", "gpu"}
QUEUE_OF = {"train": "train", "eval": "train", "compare": "train", "video": "video", "dataset_import": "cpu",
            "dataset_validate": "cpu", "dataset_analyze": "cpu", "dataset_build": "cpu", "dataset_preview": "cpu"}
ACTIVE = ("queued", "starting", "waiting_gpu", "running")


class DB:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.conn() as c:
            c.executescript(SCHEMA)
            for table, cols in MIGRATIONS.items():   # additive schema migrations (older studio.db files)
                have = {r[1] for r in c.execute(f"pragma table_info({table})")}
                for name, decl in cols:
                    if name not in have:
                        c.execute(f"alter table {table} add column {name} {decl}")

    def conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        c.execute("pragma journal_mode=wal")
        c.execute("pragma busy_timeout=30000")
        return c

    @staticmethod
    def row(r: sqlite3.Row | None) -> dict | None:
        if r is None:
            return None
        d = dict(r)
        for k in JSON_COLS & d.keys():
            if d[k] is not None:
                try:
                    d[k] = json.loads(d[k])
                except ValueError:
                    pass
        return d

    def q(self, sql: str, args: tuple = ()) -> list[dict]:
        with self.conn() as c:
            return [self.row(r) for r in c.execute(sql, args).fetchall()]

    def one(self, sql: str, args: tuple = ()) -> dict | None:
        r = self.q(sql, args)
        return r[0] if r else None

    def exec(self, sql: str, args: tuple = ()) -> int:
        with self.conn() as c:
            cur = c.execute(sql, args)
            return cur.lastrowid

    # ---- jobs -------------------------------------------------------------------------------------------------
    def create_job(self, kind: str, params: dict, title: str | None = None, parent_id: int | None = None,
                   priority: int = 0, vram_need_mb: float | None = None) -> int:
        now = time.time()
        return self.exec("insert into jobs(kind, queue, status, title, params, progress, created, updated, parent_id, "
                         "priority, vram_need_mb) values(?,?,?,?,?,?,?,?,?,?,?)",
                         (kind, QUEUE_OF[kind], "queued", title or kind, json.dumps(params), json.dumps({}), now, now,
                          parent_id, int(priority), vram_need_mb))

    ORDER = "priority desc, coalesce(seq, id), id"

    def move_job(self, job_id: int, direction: str) -> dict | None:
        """Move a queued job one place up/down in its queue's claim order (priority desc, then position).
        Crossing into a neighbour of another priority adopts that priority, so the order stays consistent."""
        c = self.conn()
        try:
            c.execute("begin immediate")
            j = c.execute("select * from jobs where id=?", (job_id,)).fetchone()
            if j is None or j["status"] != "queued":
                c.execute("commit")
                return None
            order = [dict(r) for r in c.execute("select id, priority, coalesce(seq, id) as pos from jobs where queue=? "
                                                 f"and status='queued' order by {self.ORDER}", (j["queue"],)).fetchall()]
            i = next(k for k, r in enumerate(order) if r["id"] == job_id)
            k = i - 1 if direction == "up" else i + 1
            if 0 <= k < len(order):
                me, other = order[i], order[k]
                if me["priority"] == other["priority"]:
                    c.execute("update jobs set seq=? where id=?", (other["pos"], me["id"]))
                    c.execute("update jobs set seq=? where id=?", (me["pos"], other["id"]))
                else:
                    pos = other["pos"] - 0.5 if direction == "up" else other["pos"] + 0.5
                    c.execute("update jobs set priority=?, seq=? where id=?", (other["priority"], pos, me["id"]))
                c.execute("update jobs set updated=? where id in (?,?)", (time.time(), me["id"], other["id"]))
            c.execute("commit")
        except Exception:
            c.execute("rollback")
            raise
        finally:
            c.close()
        return self.job(job_id)

    def job(self, job_id: int) -> dict | None:
        return self.one("select * from jobs where id=?", (job_id,))

    def jobs(self, kind: str | None = None, limit: int = 50, since: float | None = None) -> list[dict]:
        sql, args = "select * from jobs where 1=1", []
        if kind:
            sql += " and kind in (%s)" % ",".join("?" * len(kind.split(",")))
            args += kind.split(",")
        if since is not None:
            sql += " and updated > ?"
            args.append(since)
        return self.q(sql + " order by id desc limit ?", (*args, limit))

    def claim(self, queue: str, pid: int) -> dict | None:
        c = self.conn()
        try:
            c.execute("begin immediate")
            r = c.execute(f"select id from jobs where queue=? and status='queued' order by {self.ORDER} limit 1", (queue,)).fetchone()
            if r is None:
                c.execute("commit")
                return None
            now = time.time()
            c.execute("update jobs set status='starting', worker_pid=?, started=?, updated=? where id=?",
                      (pid, now, now, r["id"]))
            c.execute("commit")
        except Exception:
            c.execute("rollback")
            raise
        finally:
            c.close()
        return self.job(r["id"])

    def update_job(self, job_id: int, **fields) -> None:
        if not fields:
            return
        fields["updated"] = time.time()
        cols = ", ".join(f"{k}=?" for k in fields)
        vals = [json.dumps(v, default=str) if k in JSON_COLS and v is not None else v for k, v in fields.items()]
        self.exec(f"update jobs set {cols} where id=?", (*vals, job_id))

    def request_cancel(self, job_id: int) -> dict | None:
        j = self.job(job_id)
        if j is None:
            return None
        if j["status"] == "queued":
            self.update_job(job_id, status="cancelled", cancel_requested=1, finished=time.time(),
                            error="cancelled before start")
            self.event(job_id, "cancelled before start")
        elif j["status"] in ACTIVE:
            self.update_job(job_id, cancel_requested=1)
            self.event(job_id, "cancel requested")
        return self.job(job_id)

    def cancel_requested(self, job_id: int) -> bool:
        r = self.one("select cancel_requested from jobs where id=?", (job_id,))
        return bool(r and r["cancel_requested"])

    def event(self, job_id: int | None, message: str, level: str = "info") -> None:
        self.exec("insert into events(job_id, ts, level, message) values(?,?,?,?)", (job_id, time.time(), level, message))

    def events(self, job_id: int | None = None, limit: int = 50) -> list[dict]:
        if job_id is None:
            return self.q("select e.*, j.kind, j.title from events e left join jobs j on j.id=e.job_id "
                          "order by e.id desc limit ?", (limit,))
        return self.q("select * from events where job_id=? order by id desc limit ?", (job_id, limit))

    def recover(self, queue: str) -> list[int]:
        """Mark jobs of this queue whose worker process is gone as interrupted (failure recovery after a crash)."""
        lost = []
        for j in self.q("select * from jobs where queue=? and status in ('starting','waiting_gpu','running')", (queue,)):
            pid = j.get("worker_pid")
            if pid and _alive(pid) and pid != os.getpid():
                continue
            self.update_job(j["id"], status="interrupted", finished=time.time(),
                            error="worker stopped while the job was running; resume or resubmit it")
            self.event(j["id"], "marked interrupted (worker restarted)", "warning")
            lost.append(j["id"])
        return lost

    # ---- kv (worker heartbeats, approved model) ---------------------------------------------------------------
    def kv_set(self, key: str, value) -> None:
        self.exec("insert into kv(key, value, updated) values(?,?,?) on conflict(key) do update set value=excluded.value,"
                  " updated=excluded.updated", (key, json.dumps(value, default=str), time.time()))

    def kv_get(self, key: str):
        r = self.one("select * from kv where key=?", (key,))
        return r["value"] if r else None

    def kv_prefix(self, prefix: str) -> list[dict]:
        return self.q("select * from kv where key like ?", (prefix + "%",))


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
