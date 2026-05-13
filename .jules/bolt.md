
## 2024-05-18 - Prevent FastAPI Event Loop Blocking
**Learning:** Synchronous network operations (like `groq.chat.completions.create`) and disk I/O (like SQLite queries in `persistence.py`) directly block the main asyncio event loop in FastAPI, severely limiting concurrency under load.
**Action:** Always use asynchronous equivalents (e.g., `AsyncGroq`) for external API clients. Wrap any remaining blocking synchronous calls (like lightweight local DB operations) in `asyncio.to_thread` to offload them from the main event loop.
