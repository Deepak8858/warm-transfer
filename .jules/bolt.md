## 2025-06-21 - [Offloading SQLite synchronous calls to prevent FastAPI event loop blocking]
**Learning:** Standard library `sqlite3` operations are fully synchronous and block the single asyncio thread in FastAPI, which harms throughput under load.
**Action:** Always offload SQLite database access using `await asyncio.to_thread` and ensure `check_same_thread=False` with appropriate locking when using SQLite in a FastAPI environment.
