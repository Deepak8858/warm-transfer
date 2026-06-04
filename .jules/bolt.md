## 2025-01-20 - Non-blocking SQLite persistence with `asyncio.to_thread`
**Learning:** Standard library `sqlite3` calls block the FastAPI asyncio event loop, severely limiting concurrent throughput on I/O.
**Action:** Always offload synchronous sqlite database queries or writes to a thread pool with `asyncio.to_thread`, provided `check_same_thread=False` and thread locks are in place for safety.
