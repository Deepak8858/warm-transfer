## 2024-05-18 - Non-blocking Network I/O in FastAPI
**Learning:** Synchronous API clients (`Groq`) block the asyncio event loop in FastAPI, degrading concurrency and performance for endpoints.
**Action:** Always use asynchronous clients (`AsyncGroq`) and `await` for network requests inside `async def` route handlers.
