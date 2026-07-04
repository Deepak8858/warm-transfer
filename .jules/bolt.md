
## 2026-07-04 - [Prevent Event Loop Blocking with Async API Clients]
**Learning:** Network I/O operations from synchronous clients (like the standard `Groq` client) block the FastAPI asyncio event loop, severely degrading concurrency and performance for other requests.
**Action:** Always use the asynchronous version of API clients (e.g., `AsyncGroq`) and `await` their network-bound methods when operating within a FastAPI async route handler.
