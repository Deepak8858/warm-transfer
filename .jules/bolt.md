## 2024-05-24 - AsyncGroq in FastAPI
**Learning:** Using the synchronous `Groq` client inside a FastAPI async endpoint without `asyncio.to_thread` blocks the event loop, causing poor performance and potential hangs.
**Action:** Always use asynchronous clients (like `AsyncGroq`) with `await` for I/O bound operations in FastAPI endpoints to maintain non-blocking performance.
