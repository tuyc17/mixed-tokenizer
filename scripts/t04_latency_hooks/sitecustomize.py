"""Test-only bootstrap; enabled solely by T04_LATENCY_TRACE_DIR."""

# Python site.py swallows ordinary exceptions, so every failure must abort.
# ruff: noqa: BLE001

import os

if os.environ.get("T04_LATENCY_TRACE_DIR"):
    try:
        import sys
        from pathlib import Path

        scripts = str(Path(__file__).resolve().parents[1])
        if scripts not in sys.path:
            sys.path.insert(0, scripts)
        import t04_latency_probe

        t04_latency_probe.install()
    except BaseException as error:
        # site.py catches ordinary startup exceptions and continues. A traced
        # run must instead fail visibly and must never proceed without probes.
        import json
        import traceback

        try:
            directory = Path(os.environ["T04_LATENCY_TRACE_DIR"])
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f"error-{os.getpid()}.json"
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps({"pid": os.getpid(), "status": "ERROR",
                                             "phase": "sitecustomize", "error": repr(error),
                                             "traceback": traceback.format_exc()}) + "\n")
            os.replace(temporary, target)
        except BaseException:
            traceback.print_exc()
        traceback.print_exc()
        os._exit(70)
