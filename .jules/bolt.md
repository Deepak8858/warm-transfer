## 2024-05-29 - Non-blocking Network I/O in Async APIs
**Learning:** Using synchronous network clients (like `Groq`) inside a FastAPI `async def` endpoint completely blocks the event loop while waiting for the network response. This means the server can't process any other concurrent requests (like health checks or token generation) during this time, severely degrading overall performance and concurrency.
**Action:** Always use asynchronous clients (like `AsyncGroq`) and `await` their methods in `async def` endpoints to ensure the event loop remains unblocked during I/O operations.
