## 2026-05-17 - [Async Groq for AI endpoints]
**Learning:** The FastAPI backend uses synchronous `Groq` client calls within `async def` endpoints (`/ai-voice` and `/initiate-transfer`). This blocks the FastAPI asyncio event loop and prevents concurrent request handling, limiting throughput.
**Action:** Update the `backend/main.py` to use `AsyncGroq` instead of `Groq` and `await` the completions to ensure non-blocking network I/O in async context.
