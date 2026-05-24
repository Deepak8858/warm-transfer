## 2024-05-24 - Async API calls in FastAPI
**Learning:** Using synchronous clients (like `Groq`) inside `async def` endpoints in FastAPI blocks the event loop, preventing the server from handling other requests concurrently while waiting for network I/O.
**Action:** Always use asynchronous clients (like `AsyncGroq`) with `await` in FastAPI endpoints to maintain high concurrency.
