## 2024-06-15 - Prevent Blocking Synchronous I/O in FastAPI endpoints
**Learning:** Using synchronous clients (like the default `Groq` client) for network calls inside FastAPI asynchronous (`async def`) endpoints blocks the main event loop, significantly reducing concurrency and degrading response times for all users.
**Action:** Always use asynchronous equivalents (like `AsyncGroq`) and `await` their network requests inside FastAPI `async def` route handlers to avoid blocking the event loop and to maintain high performance.
