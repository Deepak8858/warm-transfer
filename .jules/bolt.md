## 2023-10-27 - Offload synchronous database calls to prevent event loop blocking
**Learning:** Calling synchronous blocking functions (like `sqlite3` persistence queries) directly inside FastAPI `async def` route handlers blocks the entire asyncio event loop, causing requests to queue up and dramatically reducing concurrency.
**Action:** Always wrap synchronous file I/O or database operations with `await asyncio.to_thread(func, *args)` when inside an asynchronous context in FastAPI to offload them to a separate thread pool.
