"""Record a bounded QA command without changing the experiment archives."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from zoneinfo import ZoneInfo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cwd", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Provide a command after --")
    stem = args.record.resolve()
    stem.parent.mkdir(parents=True, exist_ok=True)
    if stem.with_suffix(".json").exists() or stem.with_suffix(".log").exists():
        parser.error("Use a fresh record name; existing evidence is preserved")
    started = datetime.now(ZoneInfo("America/Los_Angeles")).isoformat()
    timer = time.monotonic()
    environment = os.environ.copy()
    environment.update({"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                        "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1"})
    try:
        result = subprocess.run(command, cwd=args.cwd, env=environment,
                                capture_output=True, text=True, timeout=args.timeout)
        output = result.stdout + result.stderr
        exit_code = result.returncode
    except subprocess.TimeoutExpired as error:
        def as_text(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""
        output = as_text(error.stdout) + as_text(error.stderr) + "\nQA command timed out.\n"
        exit_code = 124
    # Retain useful diagnostics without publishing personal absolute paths.
    def portable(text):
        value = str(text).replace(str(args.cwd.resolve()), "${QA_CLONE}").replace(
            str(Path(__file__).resolve().parents[2]), "${REPO}").replace(str(Path.home()), "${HOME}")
        return value.replace(tempfile.gettempdir(), "${TMPDIR}").replace(
            "pytest-of-" + Path.home().name, "pytest-of-user")
    duration = round(time.monotonic() - timer, 3)
    metadata = {"started_at": started, "duration_seconds": duration,
                "command": [portable(value) for value in command], "cwd": "${QA_CLONE}",
                "exit_code": exit_code, "log": stem.with_suffix(".log").name}
    stem.with_suffix(".log").write_text(portable(output))
    stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    print(portable(output[-3500:]))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
