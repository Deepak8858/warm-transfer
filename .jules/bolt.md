
## 2024-05-18 - [FastAPI Event Loop Blocking by Synchronous Network Calls]
**Learning:** In FastAPI, performing synchronous network I/O operations (like calling `groq_client.chat.completions.create` using the synchronous `Groq` client) directly inside `async def` route handlers blocks the application's underlying asyncio event loop, severely degrading concurrent request handling capabilities.
**Action:** Always use asynchronous clients (e.g., `AsyncGroq`) and `await` their network-bound methods to maintain non-blocking asynchronous execution paths in FastAPI, explicitly optimizing highly concurrent APIs.
