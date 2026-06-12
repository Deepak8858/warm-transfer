
## 2026-06-12 - [FastAPI Event Loop Unblocking]
**Learning:** Using synchronous clients (like `Groq`) for network I/O in `async def` FastAPI endpoints completely blocks the main event loop, significantly degrading concurrency and increasing request latency during heavy load.
**Action:** Always utilize the asynchronous variant of networking clients (e.g., `AsyncGroq` with `await`) inside `async` route handlers to allow other requests to process during network I/O.
