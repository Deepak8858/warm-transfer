## 2026-07-05 - [Async network clients in FastAPI]
**Learning:** Synchronous network operations (like the Groq API client) block the FastAPI event loop, severely degrading concurrency.
**Action:** Always use async API clients (e.g., AsyncGroq) with `await` to prevent blocking the event loop.
