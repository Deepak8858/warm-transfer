## 2024-05-24 - Prevent Event Loop Blocking in FastAPI
**Learning:** Synchronous operations, specifically SQLite queries wrapped in a `threading.Lock()` (like those in `backend/persistence.py`), will severely block the FastAPI asyncio event loop when called directly from an `async def` route endpoint. This creates significant latency and bottlenecks under concurrent load.
**Action:** Always explicitly wrap synchronous database calls or blocking I/O in `await asyncio.to_thread(...)` when executing inside an `async def` FastAPI endpoint to ensure concurrency is maintained.
