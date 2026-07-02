## 2024-11-20 - Non-blocking Network I/O in FastAPI
**Learning:** Using synchronous network clients (like the default `Groq` client) inside `async def` endpoints in FastAPI blocks the asyncio event loop, severely degrading performance for concurrent requests.
**Action:** Always use asynchronous clients (e.g., `AsyncGroq` instead of `Groq`) with `await` for I/O bound operations in async endpoints to preserve event loop concurrency.
