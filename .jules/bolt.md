
## 2024-05-18 - Replacing synchronous API clients with asynchronous clients in FastAPI endpoints
**Learning:** Using synchronous clients (like the default `Groq` client) inside FastAPI asynchronous endpoint functions blocks the event loop while waiting for network I/O. This significantly degrades the performance of the server, preventing it from handling concurrent requests effectively.
**Action:** Always use the asynchronous equivalent (`AsyncGroq`) with `await` when calling out to external services in `async def` endpoints, to ensure the main thread can serve other requests during the blocking I/O operation.
