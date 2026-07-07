## 2026-07-07 - [Use Async Clients for Network IO in FastAPI]
**Learning:** The FastAPI app was originally blocking its event loop when calling standard synchronous `Groq` client APIs, which severely hurts concurrency.
**Action:** Use an asynchronous API client (e.g., `AsyncGroq`) with `await` instead of synchronous ones to offload network I/O correctly in async endpoints.
