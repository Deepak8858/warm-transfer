## 2024-05-10 - Asynchronous Network I/O in FastAPI
**Learning:** Using synchronous API clients (like `Groq`) inside `async def` route handlers blocks the FastAPI event loop, severely degrading concurrent performance under load.
**Action:** Always use asynchronous clients (e.g., `AsyncGroq` instead of `Groq`) and `await` their network requests when operating within `async def` endpoints.
