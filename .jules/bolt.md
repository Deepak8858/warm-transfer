## 2024-06-05 - Avoid Blocking FastAPI Event Loop with Async Clients
**Learning:** Using synchronous clients (like `Groq`) inside FastAPI `async def` endpoints blocks the main event loop during network I/O, drastically reducing throughput and concurrency.
**Action:** Always use the asynchronous versions of network clients (like `AsyncGroq`) and `await` their calls inside `async def` endpoints, or explicitly wrap synchronous calls in `asyncio.to_thread`.
