## 2025-02-18 - Prevent FastAPI event loop blocking by switching Groq client to AsyncGroq
**Learning:** Using synchronous API clients like `Groq` in FastAPI `async def` endpoints will block the underlying asynchronous event loop, preventing other connections from being processed concurrently. Network I/O operations must be non-blocking.
**Action:** When implementing external service calls in an `async` context, always use the asynchronous version of the client library (e.g., `AsyncGroq`) with `await`, or offload strictly synchronous work to a separate thread pool.
