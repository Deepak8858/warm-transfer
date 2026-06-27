## 2026-06-27 - Prevent Blocking FastAPI Event Loop with AsyncGroq
**Learning:** Using synchronous clients (like `Groq`) inside asynchronous endpoints (like `async def initiate_transfer`) blocks the entire FastAPI asyncio event loop during network I/O, crippling concurrent request handling.
**Action:** Always use asynchronous equivalents (like `AsyncGroq`) and `await` for network or I/O-bound operations within async endpoints to ensure high concurrency.
