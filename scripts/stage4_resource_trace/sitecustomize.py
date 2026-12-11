"""Test-only multiprocessing resource registration tracing."""

import json
import os
import time
import traceback
from multiprocessing import resource_tracker
from multiprocessing.context import BaseContext

TRACE = os.environ.get("SCHEME3_RESOURCE_TRACE")


def record(action, name, resource_type):
    if not TRACE:
        return
    payload = {
        "time": time.time(),
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "action": action,
        "name": str(name),
        "resource_type": resource_type,
        "stack": traceback.format_stack(limit=18),
    }
    data = (json.dumps(payload) + "\n").encode()
    descriptor = os.open(TRACE, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(descriptor, data)
    finally:
        os.close(descriptor)


if TRACE:
    original_register = resource_tracker.register
    original_unregister = resource_tracker.unregister
    original_lock = BaseContext.Lock

    def traced_register(name, resource_type, *args, **kwargs):
        if resource_type in ("shared_memory", "semaphore"):
            record("register", name, resource_type)
        return original_register(name, resource_type, *args, **kwargs)

    def traced_unregister(name, resource_type, *args, **kwargs):
        if resource_type in ("shared_memory", "semaphore"):
            record("unregister", name, resource_type)
        return original_unregister(name, resource_type, *args, **kwargs)

    def traced_lock(self, *args, **kwargs):
        lock = original_lock(self, *args, **kwargs)
        record("lock-create", getattr(lock, "name", "unknown"), "semaphore")
        return lock

    resource_tracker.register = traced_register
    resource_tracker.unregister = traced_unregister
    BaseContext.Lock = traced_lock
