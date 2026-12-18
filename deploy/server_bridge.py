"""SSH/SFTP bridge to run the experiment suite on the school server without sshpass.

Credentials are supplied via environment variables (never hardcoded in the repo):
    set FEDDRL_SSH_HOST=10.13.0.201
    set FEDDRL_SSH_PORT=2225
    set FEDDRL_SSH_USER=houssam
    set FEDDRL_SSH_PASS=...

Usage:
    python deploy/server_bridge.py sync
    python deploy/server_bridge.py verify
    python deploy/server_bridge.py run --workers 96
    python deploy/server_bridge.py fetch
    python deploy/server_bridge.py all --workers 96
"""

import argparse
import fnmatch
import os
import posixpath
import stat
import sys
import time
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REMOTE = "/home/houssam/feddrl_rsma"
EXCLUDE_DIRS = {".git", "results", ".tmp_papers", "__pycache__", ".venv", "venv", ".idea", ".vscode"}
EXCLUDE_GLOBS = ["*.pyc", "*.pyo", "*.tmp", ".env*"]


def connect() -> paramiko.SSHClient:
    host = os.environ.get("FEDDRL_SSH_HOST", "10.13.0.201")
    port = int(os.environ.get("FEDDRL_SSH_PORT", "2225"))
    user = os.environ.get("FEDDRL_SSH_USER", "houssam")
    pwd = os.environ.get("FEDDRL_SSH_PASS")
    if not pwd:
        raise SystemExit("Set FEDDRL_SSH_PASS environment variable.")
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(host, port=port, username=user, password=pwd, timeout=20)
    c.get_transport().set_keepalive(30)
    return c


def _excluded(name: str) -> bool:
    return any(fnmatch.fnmatch(name, g) for g in EXCLUDE_GLOBS)


def _mkdirs(sftp: paramiko.SFTPClient, rpath: str):
    parts = rpath.strip("/").split("/")
    cur = ""
    for p in parts:
        cur += "/" + p
        try:
            sftp.stat(cur)
        except FileNotFoundError:
            sftp.mkdir(cur)


def sync(remote_dir: str):
    c = connect()
    sftp = c.open_sftp()
    _mkdirs(sftp, remote_dir)
    n_files = 0
    for local_dir, dirnames, filenames in os.walk(ROOT):
        rel_dir = Path(local_dir).relative_to(ROOT)
        dirnames[:] = [d for d in dirnames if d not in EXCLUDE_DIRS]
        for fn in filenames:
            if _excluded(fn):
                continue
            lp = Path(local_dir) / fn
            rp = posixpath.join(remote_dir, rel_dir.as_posix(), fn).replace("/./", "/")
            _mkdirs(sftp, posixpath.dirname(rp))
            sftp.put(str(lp), rp)
            n_files += 1
    # Ensure shell scripts have LF endings and executable bit
    for sh in ["deploy/setup_server.sh", "deploy/run_server.sh"]:
        rp = posixpath.join(remote_dir, sh)
        try:
            sftp.chmod(rp, stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        except FileNotFoundError:
            pass
    sftp.close()
    c.close()
    print(f"[sync] uploaded {n_files} files -> {remote_dir}")


def run_cmd(cmd: str, timeout: int = 300) -> int:
    c = connect()
    stdin, stdout, stderr = c.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    c.close()
    if out:
        print(out)
    if err:
        print(err, file=sys.stderr)
    return rc


def verify(remote_dir: str):
    rc = run_cmd(f"cd {remote_dir} && OMP_NUM_THREADS=1 python3 experiments/verify.py", timeout=300)
    if rc != 0:
        raise SystemExit(f"[verify] failed with exit code {rc}")
    print("[verify] server verification passed")


def launch(remote_dir: str, workers: int, extra_args: str = "", runner_only: bool = False):
    log_rel = "results/logs/server_run.log"
    done_rel = "results/logs/server_run.exit"
    entry = "python3 -m experiments.runner" if runner_only else "python3 main.py"
    cmd = (
        f"cd {remote_dir} && mkdir -p results/logs && rm -f {done_rel} && "
        f"setsid nohup bash -c 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
        f"MPLBACKEND=Agg PYTHONUNBUFFERED=1; {entry} --config config.yaml --out results "
        f"--workers {workers} {extra_args}; echo $? > {done_rel}' > {log_rel} 2>&1 < /dev/null & "
        f"echo $!"
    )
    c = connect()
    transport = c.get_transport()
    chan = transport.open_session(timeout=15)
    chan.exec_command(cmd)
    import time as _t
    _t.sleep(1.0)
    pid = ""
    if chan.recv_ready():
        pid = chan.recv(4096).decode().strip()
    chan.close()
    c.close()
    print(f"[launch] started detached session (pid={pid or 'detached'}) on {remote_dir}; log={log_rel}")


def _sftp_get_tree(sftp: paramiko.SFTPClient, rdir: str, ldir: Path):
    ldir.mkdir(parents=True, exist_ok=True)
    for entry in sftp.listdir_attr(rdir):
        rp = posixpath.join(rdir, entry.filename)
        lp = ldir / entry.filename
        if stat.S_ISDIR(entry.st_mode):
            if entry.filename in {"__pycache__"}:
                continue
            _sftp_get_tree(sftp, rp, lp)
        else:
            sftp.get(rp, str(lp))


def fetch(remote_dir: str, local_out: str = "results"):
    c = connect()
    sftp = c.open_sftp()
    _sftp_get_tree(sftp, posixpath.join(remote_dir, "results"), Path(local_out))
    for doc in ["REPORT.md"]:
        try:
            sftp.get(posixpath.join(remote_dir, doc), doc)
        except FileNotFoundError:
            pass
    sftp.close()
    c.close()
    print(f"[fetch] downloaded remote results/ -> {local_out}/")


def wait_and_fetch(remote_dir: str, local_out: str = "results", poll_s: int = 20, max_wait_s: int = 21600):
    done_rel = "results/logs/server_run.exit"
    log_rel = "results/logs/server_run.log"
    t0 = time.time()
    last_lines = 0
    while True:
        c = connect()
        cmd = f"cd {remote_dir} && cat {done_rel} 2>/dev/null || true; echo '---LOG---'; tail -n 8 {log_rel} 2>/dev/null || true"
        stdin, stdout, _ = c.exec_command(cmd, timeout=30)
        txt = stdout.read().decode("utf-8", errors="replace")
        c.close()
        head, _, tail = txt.partition("---LOG---")
        exit_code = head.strip()
        lines = tail.strip().splitlines()
        if lines:
            print(f"[{int(time.time()-t0):4d}s] " + "\n".join(lines[-4:]), flush=True)
        if exit_code != "":
            print(f"[wait] remote finished with exit code {exit_code}")
            fetch(remote_dir, local_out)
            return int(exit_code)
        if time.time() - t0 > max_wait_s:
            raise SystemExit("[wait] timed out waiting for remote job")
        time.sleep(poll_s)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["sync", "verify", "run", "fetch", "wait", "all"])
    p.add_argument("--remote", default=DEFAULT_REMOTE)
    p.add_argument("--out", default="results")
    p.add_argument("--workers", type=int, default=96)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--extra", default="")
    p.add_argument("--runner-only", action="store_true")
    args = p.parse_args()

    extra = ("--quick " if args.quick else "") + args.extra
    if args.action in ("sync", "all"):
        sync(args.remote)
    if args.action == "verify":
        verify(args.remote)
    if args.action in ("run", "all"):
        launch(args.remote, args.workers, extra, runner_only=args.runner_only)
    if args.action in ("wait", "all"):
        rc = wait_and_fetch(args.remote, args.out)
        if rc != 0:
            raise SystemExit(rc)
    if args.action == "fetch":
        fetch(args.remote, args.out)


if __name__ == "__main__":
    main()
