## 2026-06-16 - Prevent Asyncio Blocking with Async clients
**Learning:** Using synchronous clients (like `Groq`) inside FastAPI's async endpoints blocks the event loop during network I/O, bottlenecking concurrent requests.
**Action:** Always prefer asynchronous API clients (like `AsyncGroq`) and `await` network calls in async contexts to optimize backend performance and concurrency.
