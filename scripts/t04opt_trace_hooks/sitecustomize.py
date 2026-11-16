"""Load diagnostics only in explicitly opted-in test service processes."""
import os

if os.environ.get("T04OPT_TRACE_DIR"):
    try:
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import t04opt_trace
        t04opt_trace.install()
    except BaseException:  # noqa: BLE001 -- a failed probe must stop the test service visibly.
        import traceback
        traceback.print_exc()
        os._exit(70)
