
## $(date +%Y-%m-%d) - Prevent Event Loop Blocking in FastAPI
**Learning:** Synchronous standard library I/O calls (like `sqlite3` and `pyttsx3`) and blocking network clients (like `Groq`) inside FastAPI `async def` endpoints block the main event loop, significantly degrading concurrency. SQLite in `backend/persistence.py` already uses `check_same_thread=False` and a `threading.Lock`, meaning it is safe to execute asynchronously in a separate thread.
**Action:** Always verify if blocking I/O calls can be wrapped in `await asyncio.to_thread(...)` (ensuring kwargs match correctly) or updated to an asynchronous library variant (e.g., `AsyncGroq` instead of `Groq`) to improve concurrency and performance.
