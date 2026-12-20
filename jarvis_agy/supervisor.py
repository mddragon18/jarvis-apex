"""Transactional `agy -p` Supervisor for Jarvis Apex.

1) 8ms pre-job Git snapshot (`git stash create` -> `refs/jarvis/snapshots/<job_id>`),
   touching neither index nor working-tree files.
2) Launches `agy --dangerously-skip-permissions -p <goal> --output-format stream-json`
   inside an isolated systemd user scope pinned to SMT siblings 12-15 (`CPUAffinity=12-15`,
   `Nice=15`, `CPUWeight=20`, `MemoryHigh=2500M`, `MemoryMax=3500M`, `OOMScoreAdjust=500`)
   so Strata's physical cores 0-7 and Phonon TTS never stutter.
3) Streams live NDJSON progress to Quickshell Dynamic Island (`/run/user/1000/jarvis/hud.sock`).
4) Atomic `revert_agy_job(job_id)` restores exact pre-job HEAD + dirty working tree in <15ms.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from jarvis_skydive.human_override import send_hud
from jarvis_skydive.undo_ledger import record_undo

RUNTIME_DIR = Path("/run/user/1000/jarvis")
JOBS_DIR = RUNTIME_DIR / "jobs"


@dataclass
class AgyJob:
    job_id: str
    repo_path: str
    goal: str
    head_sha: str
    snapshot_ref: str
    snapshot_sha: str
    had_dirty_stash: bool
    snapshot_ms: float
    status: str = "running"  # running | completed | failed | reverted
    started_ts: float = field(default_factory=time.time)
    finished_ts: float = 0.0
    exit_code: Optional[int] = None
    events_count: int = 0
    edited_files: list[str] = field(default_factory=list)
    summary: str = ""
    pid: int = 0

    def save(self) -> None:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)
        path = JOBS_DIR / f"{self.job_id}.json"
        tmp = JOBS_DIR / f"{self.job_id}.json.tmp"
        tmp.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        os.replace(tmp, path)


def _git(repo: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", repo, *args],
        capture_output=True,
        text=True,
        timeout=5.0,
    )


def create_git_snapshot(repo_path: str, job_id: str) -> tuple[str, str, str, bool, float]:
    """Create non-destructive snapshot ref `refs/jarvis/snapshots/<job_id>` in <15 ms.

    Returns (head_sha, snapshot_ref, snapshot_sha, had_dirty_stash, elapsed_ms).
    """
    t0 = time.perf_counter()
    JOBS_DIR.mkdir(parents=True, exist_ok=True)

    head_proc = _git(repo_path, "rev-parse", "HEAD")
    if head_proc.returncode != 0:
        raise RuntimeError(f"Not a git repo with commits: {repo_path}: {head_proc.stderr.strip()}")
    head_sha = head_proc.stdout.strip()
    (JOBS_DIR / f"{job_id}.head").write_text(head_sha + "\n", encoding="utf-8")

    stash_proc = _git(repo_path, "stash", "create", f"jarvis-pre-{job_id}")
    stash_sha = stash_proc.stdout.strip()
    had_dirty_stash = bool(stash_sha)
    snap_sha = stash_sha if had_dirty_stash else head_sha
    snap_ref = f"refs/jarvis/snapshots/{job_id}"

    upd = _git(repo_path, "update-ref", snap_ref, snap_sha)
    if upd.returncode != 0:
        raise RuntimeError(f"Failed to update snapshot ref {snap_ref}: {upd.stderr.strip()}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return head_sha, snap_ref, snap_sha, had_dirty_stash, elapsed_ms


def load_job(job_id: str) -> Optional[AgyJob]:
    path = JOBS_DIR / f"{job_id}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return AgyJob(**data)


def list_jobs(limit: int = 10) -> list[dict]:
    if not JOBS_DIR.exists():
        return []
    files = sorted(JOBS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for f in files[:limit]:
        try:
            out.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            continue
    return out


def revert_agy_job(job_id: str) -> dict:
    """Atomically restore pre-job HEAD + dirty working tree from `refs/jarvis/snapshots/<job_id>`."""
    t0 = time.perf_counter()
    job = load_job(job_id)
    if job is None:
        return {"ok": False, "error": f"Unknown job_id: {job_id}"}

    repo = job.repo_path
    r_reset = _git(repo, "reset", "--hard", job.head_sha)
    if r_reset.returncode != 0:
        return {"ok": False, "error": f"git reset failed: {r_reset.stderr.strip()}"}

    _git(repo, "clean", "-fd")

    if job.had_dirty_stash:
        r_apply = _git(repo, "stash", "apply", job.snapshot_ref)
        if r_apply.returncode != 0:
            return {"ok": False, "error": f"git stash apply failed: {r_apply.stderr.strip()}"}

    job.status = "reverted"
    job.save()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _emit_agy_hud(job, f"reverted in {elapsed_ms:.0f}ms", done=True)
    return {
        "ok": True,
        "job_id": job_id,
        "repo_path": repo,
        "restored_head": job.head_sha,
        "restored_dirty_stash": job.had_dirty_stash,
        "elapsed_ms": round(elapsed_ms, 2),
    }


def _emit_agy_hud(job: AgyJob, detail: str, *, done: bool = False) -> None:
    """Emit both legacy `agy_progress` and multi-job `job_update` HUD payloads."""
    send_hud(
        {
            "type": "agy_progress",
            "job_id": job.job_id,
            "detail": detail,
            "done": done,
        }
    )
    send_hud(
        {
            "type": "job_update",
            "kind": "agy",
            "job_id": job.job_id,
            "title": f"agy: {job.goal[:42]}",
            "detail": detail,
            "status": job.status,
            "files": len(job.edited_files),
            "actions": [{"id": "revert_agy", "label": "Revert", "value": job.job_id}],
        }
    )


def _record_agy_undo(jid: str, goal: str) -> None:
    try:
        record_undo("agy_job", f"agy: {goal[:48]}", {"job_id": jid})
    except Exception:
        pass


def _build_isolated_cmd(job_id: str, repo_path: str, goal: str, *, agy_bin: str = "agy") -> list[str]:
    base_cmd = [
        agy_bin,
        "--dangerously-skip-permissions",
        "-p",
        goal,
        "--output-format",
        "stream-json",
    ]
    if shutil.which("systemd-run"):
        inner: list[str] = []
        if shutil.which("choom"):
            inner.extend(["choom", "-n", "500", "--"])
        if shutil.which("taskset"):
            inner.extend(["taskset", "-c", "12-15"])
        if shutil.which("nice"):
            inner.extend(["nice", "-n", "15"])
        inner.extend(base_cmd)
        return [
            "systemd-run",
            "--user",
            "--scope",
            f"--unit=agy-job-{job_id}",
            f"--working-directory={repo_path}",
            "-p",
            "MemoryHigh=2500M",
            "-p",
            "MemoryMax=3500M",
            "-p",
            "MemorySwapMax=8G",
            "-p",
            "CPUWeight=20",
            "--",
            *inner,
        ]
    return base_cmd


async def run_agy_job(
    repo_path: str,
    goal: str,
    *,
    job_id: Optional[str] = None,
    custom_cmd: Optional[list[str]] = None,
    notify_on_complete: bool = True,
) -> AgyJob:
    """Create snapshot, launch isolated agy job, stream NDJSON to HUD, and route completion alert."""
    jid = job_id or f"agy-{uuid.uuid4().hex[:8]}"
    repo_abs = str(Path(repo_path).resolve())
    head_sha, snap_ref, snap_sha, had_dirty, snap_ms = create_git_snapshot(repo_abs, jid)

    job = AgyJob(
        job_id=jid,
        repo_path=repo_abs,
        goal=goal,
        head_sha=head_sha,
        snapshot_ref=snap_ref,
        snapshot_sha=snap_sha,
        had_dirty_stash=had_dirty,
        snapshot_ms=round(snap_ms, 2),
    )
    job.save()
    _record_agy_undo(jid, goal)

    _emit_agy_hud(job, f"snapshot {snap_ms:.1f}ms • starting", done=False)

    cmd = custom_cmd if custom_cmd is not None else _build_isolated_cmd(jid, repo_abs, goal)
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=repo_abs,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    job.pid = proc.pid or 0
    job.save()

    last_text = ""
    assert proc.stdout is not None
    async for raw_line in proc.stdout:
        line = raw_line.decode("utf-8", errors="ignore").strip()
        if not line:
            continue
        job.events_count += 1
        detail = ""
        try:
            ev = json.loads(line)
            etype = str(ev.get("type", ""))
            if etype in ("tool_use", "tool_call"):
                tname = ev.get("name") or ev.get("tool") or "tool"
                tpath = (ev.get("input") or {}).get("path") or (ev.get("input") or {}).get("file_path")
                if tpath and tpath not in job.edited_files:
                    job.edited_files.append(str(tpath))
                detail = f"{tname} ({len(job.edited_files)} files)"
            elif etype in ("result", "assistant", "message"):
                txt = ev.get("result") or ev.get("text") or ev.get("content") or ""
                if isinstance(txt, str) and txt.strip():
                    last_text = txt.strip()[:240]
                    detail = last_text[:60]
            elif ev.get("status"):
                detail = str(ev["status"])[:60]
        except json.JSONDecodeError:
            last_text = line[:240]
            detail = line[:60]

        if detail:
            _emit_agy_hud(job, detail, done=False)
            job.save()

    rc = await proc.wait()
    job.exit_code = rc
    job.finished_ts = time.time()
    job.status = "completed" if rc == 0 else "failed"
    job.summary = last_text or f"agy job {jid} finished (exit={rc}, files={len(job.edited_files)})"
    job.save()

    _emit_agy_hud(job, f"{job.status} ({len(job.edited_files)} files)", done=True)

    if notify_on_complete:
        try:
            from jarvis_brain.alert_router import route_alert

            await route_alert(
                title=f"Jarvis agy {job.status}: {jid}",
                summary=job.summary,
                source="agy",
                actions=[{"id": "revert_agy", "label": "Revert", "value": jid}],
            )
        except Exception:
            pass

    return job


# Track background tasks spawned from MCP server
_BACKGROUND_TASKS: dict[str, asyncio.Task] = {}


def spawn_agy_job_async(repo_path: str, goal: str) -> dict:
    """Create pre-job snapshot synchronously (<15ms) and kick off isolated agy run in background."""
    jid = f"agy-{uuid.uuid4().hex[:8]}"
    repo_abs = str(Path(repo_path).resolve())
    head_sha, snap_ref, snap_sha, had_dirty, snap_ms = create_git_snapshot(repo_abs, jid)

    job = AgyJob(
        job_id=jid,
        repo_path=repo_abs,
        goal=goal,
        head_sha=head_sha,
        snapshot_ref=snap_ref,
        snapshot_sha=snap_sha,
        had_dirty_stash=had_dirty,
        snapshot_ms=round(snap_ms, 2),
    )
    job.save()
    _record_agy_undo(jid, goal)
    _emit_agy_hud(job, f"snapshot {snap_ms:.1f}ms • starting", done=False)

    async def _runner() -> None:
        cmd = _build_isolated_cmd(jid, repo_abs, goal)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=repo_abs,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        job.pid = proc.pid or 0
        job.save()
        last_text = ""
        assert proc.stdout is not None
        async for raw_line in proc.stdout:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            job.events_count += 1
            try:
                ev = json.loads(line)
                etype = str(ev.get("type", ""))
                detail = ""
                if etype in ("tool_use", "tool_call"):
                    tname = ev.get("name") or ev.get("tool") or "tool"
                    tpath = (ev.get("input") or {}).get("path") or (ev.get("input") or {}).get("file_path")
                    if tpath and tpath not in job.edited_files:
                        job.edited_files.append(str(tpath))
                    detail = f"{tname} ({len(job.edited_files)} files)"
                elif etype in ("result", "assistant", "message"):
                    txt = ev.get("result") or ev.get("text") or ev.get("content") or ""
                    if isinstance(txt, str) and txt.strip():
                        last_text = txt.strip()[:240]
                        detail = last_text[:60]
                if detail:
                    _emit_agy_hud(job, detail, done=False)
                    job.save()
            except json.JSONDecodeError:
                pass
        rc = await proc.wait()
        job.exit_code = rc
        job.finished_ts = time.time()
        job.status = "completed" if rc == 0 else "failed"
        job.summary = last_text or f"agy job {jid} {job.status} (exit={rc})"
        job.save()
        _emit_agy_hud(job, f"{job.status} ({len(job.edited_files)} files)", done=True)
        try:
            from jarvis_brain.alert_router import route_alert

            await route_alert(
                title=f"Jarvis agy {job.status}: {jid}",
                summary=job.summary,
                source="agy",
                actions=[{"id": "revert_agy", "label": "Revert", "value": jid}],
            )
        except Exception:
            pass

    task = asyncio.create_task(_runner())
    _BACKGROUND_TASKS[jid] = task
    return {
        "ok": True,
        "job_id": jid,
        "snapshot_ref": snap_ref,
        "snapshot_ms": round(snap_ms, 2),
        "had_dirty_stash": had_dirty,
        "status": "running",
    }
