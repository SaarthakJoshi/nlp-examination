"""Runs a project script with the .venv interpreter, streams output to the VS Code terminal AND to
logs/<script>.log, and returns the script's own exit code (so chained tasks stop only on real errors)."""
import os
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
script, args = sys.argv[1], sys.argv[2:]
target = root / script if script == "app.py" else root / "scripts" / script
log = root / "logs" / (Path(script).stem + ".log")
log.parent.mkdir(exist_ok=True)
env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", HF_HUB_DISABLE_SYMLINKS_WARNING="1",
           TOKENIZERS_PARALLELISM="false")
with open(log, "w", encoding="utf-8") as fh:
    p = subprocess.Popen([sys.executable, "-u", str(target), *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         cwd=str(root), env=env, text=True, encoding="utf-8", errors="replace", bufsize=1)
    for line in p.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        fh.write(line)
        fh.flush()
    rc = p.wait()
    fh.write(f"\n[exit code {rc}]\n")
print(f"\n[{script} finished with exit code {rc}]")
sys.exit(rc)
