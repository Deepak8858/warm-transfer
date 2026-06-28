## 2024-05-24 - Async Persistence Operations
**Learning:** SQLite persistence functions were being called synchronously in the FastAPI event loop, potentially blocking it on heavy load. `check_same_thread=False` and threading lock were already implemented in `persistence.py`.
**Action:** Wrapped all `persistence` calls in `backend/main.py` using `asyncio.to_thread` to maintain a non-blocking async event loop.

## 2024-05-24 - Async Groq Client
**Learning:** `Groq` client was used synchronously for LLM completions in FastAPI endpoints, blocking the main event loop.
**Action:** Replaced `Groq` with `AsyncGroq` from the same package and awaited `chat.completions.create` to ensure non-blocking network I/O.
