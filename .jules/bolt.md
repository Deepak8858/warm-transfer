## 2026-06-09 - SQLite Blocking FastAPI Event Loop
**Learning:** Synchronous blocking operations, specifically all SQLite persistence calls in `backend/main.py`, block the main thread and the FastAPI asyncio event loop. Under load, this causes a significant performance bottleneck for the entire API.
**Action:** When making synchronous library calls (like SQLite `sqlite3` operations) from within async FastAPI endpoints, they must be explicitly wrapped in `asyncio.to_thread` to prevent blocking the event loop.

## 2026-06-09 - List Comprehension for Pydantic Models
**Learning:** To optimize room and participant listing logic in `backend/main.py`, using list comprehensions to map API responses to Pydantic models provides a measurable performance gain over iterative `.append()` calls. Generator initialization overhead makes generators slower for small lists, but list comprehensions are faster than append loops.
**Action:** Always prefer list comprehensions over `for ... .append()` loops when constructing lists of Pydantic models from iterable data sources.
