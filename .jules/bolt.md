## 2024-07-06 - Blocking FastAPI Event Loop with Synchronous HTTP Clients
**Learning:** Using the synchronous `Groq()` client inside `async def` endpoints in FastAPI directly blocks the main asyncio event loop, severely degrading concurrent request handling.
**Action:** Always use the asynchronous equivalent (`AsyncGroq`) with `await` to prevent blocking the event loop when making network calls in async endpoints.
