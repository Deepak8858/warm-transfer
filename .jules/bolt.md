## 2024-06-30 - Prevent synchronous I/O from blocking FastAPI event loop
**Learning:** Groq API calls in endpoints like `/ai-voice` and `/initiate-transfer` were using the synchronous `Groq` client, which blocks the FastAPI asynchronous event loop, creating a bottleneck specific to this backend architecture.
**Action:** Always use the `AsyncGroq` client and `await` completions in async route handlers to maintain high concurrency and prevent blocking the main thread.
