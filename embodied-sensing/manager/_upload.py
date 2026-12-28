import os
import posixpath
import sys

sys.path.insert(0, ".")
from deploy.server_bridge import connect

c = connect()
sftp = c.open_sftp()
BS = chr(92)  # backslash without literal escaping issues
removed = 0
for f in sftp.listdir("/home/houssam"):
    if BS in f:
        sftp.remove("/home/houssam/" + f)
        removed += 1
print("stray removed:", removed)

base = "/home/houssam/embodied_sensing"
for d in ["/manager", "/sim", "/sim/experiments"]:
    try:
        sftp.mkdir(base + d)
    except Exception:
        pass
n = 0
for root, dirs, files in os.walk("embodied-sensing"):
    if "__pycache__" in root:
        continue
    rel = os.path.relpath(root, "embodied-sensing").replace(os.sep, "/")
    for f in files:
        if f.endswith((".json", ".jsonl", ".pyc")) and rel.startswith("results"):
            continue
        lp = os.path.join(root, f)
        parts = [] if rel == "." else rel.split("/")
        rp = posixpath.join(base, *parts, f)
        try:
            sftp.put(lp, rp)
            n += 1
        except Exception as e:
            print("FAILED:", repr(rp), type(e).__name__, e)
            raise
print("uploaded", n, "files")
_, out, _ = c.exec_command(
    "ls /home/houssam/embodied_sensing/manager; echo ---; ls /home/houssam/embodied_sensing/sim; "
    "echo ---; ls /home/houssam/ | grep -c 'embodied_sensing.' ; true", timeout=30)
print(out.read().decode("ascii", "ignore"))
c.close()
