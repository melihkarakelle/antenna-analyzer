"""Run one full-wave board simulation in its own process.

    python -m core.fdtd_job '<spec json>'

Prints JSON progress lines on stdout and writes the result to the cache. The
server starts it with a low CPU priority; the solver limits its GPU memory
and keeps the GPU partly idle (see core.fdtd).
"""
from __future__ import annotations

import json
import os
import sys
import traceback


def main():
    spec = json.loads(sys.argv[1])
    try:
        os.nice(10)
    except OSError:
        pass
    from core import fdtd_run as R

    def progress(n, nmax, db, elapsed):
        print(json.dumps({"event": "progress", "step": n, "max": nmax, "decay_db": round(db, 1),
                          "elapsed": round(elapsed, 1)}), flush=True)

    try:
        print(json.dumps({"event": "start"}), flush=True)
        R.simulate(spec, progress=progress)
        print(json.dumps({"event": "done"}), flush=True)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({"event": "error", "error": str(exc)}), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
