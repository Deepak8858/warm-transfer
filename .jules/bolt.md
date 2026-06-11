## 2024-06-11 - Use Async LLM Clients in FastAPI
**Learning:** Using synchronous LLM clients (like `Groq`) inside FastAPI async endpoints blocks the event loop during network I/O, severely degrading performance for concurrent users. The standard library `asyncio` or asynchronous clients should be favored.
**Action:** Always prefer asynchronous API clients (e.g., `AsyncGroq` instead of `Groq`) with `await` for LLM completions in async frameworks to prevent blocking the event loop and improve application scalability.
