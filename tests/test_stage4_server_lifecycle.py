"""Regression for owned process-group cleanup after API-parent death."""

from __future__ import annotations

import ast
import os
import signal
import sys
import tempfile
import time
import unittest
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_stage4_service import Stage4Driver
from run_task02_e2e import free_port, server

if not __debug__:
    raise RuntimeError("Stage-4 lifecycle evidence requires assertions enabled")


class Stage4ServerLifecycleTests(unittest.TestCase):
    def test_log_checks_are_outside_server_contexts(self):
        tree = ast.parse((ROOT / "scripts/run_stage4_service.py").read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.With):
                continue
            if not any(
                isinstance(item.context_expr, ast.Call)
                and isinstance(item.context_expr.func, ast.Name)
                and item.context_expr.func.id == "server"
                for item in node.items
            ):
                continue
            for child in ast.walk(node):
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr == "check_log"
                ):
                    self.fail("check_log must run only after server shutdown")

    def test_post_shutdown_resource_warnings_are_counted(self):
        with tempfile.TemporaryDirectory(prefix="stage4-log-evidence-") as temp:
            root = Path(temp)
            driver = Stage4Driver.__new__(Stage4Driver)
            driver.output = root
            driver.report = {"services": []}
            log = root / "shutdown.log"
            log.write_bytes(
                b"There appear to be 1 leaked semaphore objects to clean up\n"
                b"There appear to be 2 leaked shared_memory objects to clean up\n"
            )
            driver.check_log(log)
            service = driver.report["services"][0]
            self.assertEqual(
                service["resource_tracker_leaked_objects"],
                {"semaphore": 1, "shared_memory": 2},
            )
            self.assertFalse(service["resource_cleanup_clean"])

    def test_parent_death_still_kills_owned_child_process_group(self):
        with tempfile.TemporaryDirectory(prefix="stage4-server-lifecycle-") as temp:
            root = Path(temp)
            child_pid_path = root / "child.pid"
            parent_script = root / "parent.py"
            parent_script.write_text(
                "import subprocess, sys\n"
                "from pathlib import Path\n"
                "child = subprocess.Popen("
                "[sys.executable, '-c', 'import time; time.sleep(300)'])\n"
                "Path(sys.argv[1]).write_text(str(child.pid))\n"
            )
            command = [
                sys.executable,
                str(parent_script),
                str(child_pid_path),
                "--port",
                str(free_port()),
            ]
            child_pid = None
            try:
                with (
                    self.assertRaisesRegex(
                        RuntimeError, "server exited before readiness"
                    ),
                    server(command, dict(os.environ), root / "server.log"),
                ):
                    self.fail("unready parent-dead server must not yield")
                child_pid = int(child_pid_path.read_text())
                deadline = time.monotonic() + 10
                surviving = True
                while time.monotonic() < deadline:
                    try:
                        surviving = (
                            psutil.pid_exists(child_pid)
                            and psutil.Process(child_pid).status()
                            != psutil.STATUS_ZOMBIE
                        )
                    except psutil.NoSuchProcess:
                        surviving = False
                    if not surviving:
                        break
                    time.sleep(0.05)
                self.assertFalse(surviving, "owned child survived API-parent death")
            finally:
                if child_pid is not None:
                    try:
                        if (
                            psutil.pid_exists(child_pid)
                            and psutil.Process(child_pid).status()
                            != psutil.STATUS_ZOMBIE
                        ):
                            os.kill(child_pid, signal.SIGKILL)
                    except (ProcessLookupError, psutil.NoSuchProcess):
                        pass


if __name__ == "__main__":
    unittest.main()
