## 2024-05-24 - AsyncGroq over Groq
**Learning:** Using synchronous `Groq` client in FastAPI endpoints blocks the asyncio event loop during network I/O, reducing concurrency and application throughput.
**Action:** Always use `AsyncGroq` and `await` for LLM completions in FastAPI asynchronous routes.
