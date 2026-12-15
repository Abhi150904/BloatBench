Write a production-ready retry helper.

Implement `retry(fn, attempts)` in `retry.py`. It calls `fn()` until a call returns without raising, and returns that call's result. If all `attempts` calls raise, it re-raises the last error.
