## 2024-05-30 - Synchronous Network Calls in FastAPI Async Endpoints
**Learning:** Using the synchronous `Groq` client inside an `async def` FastAPI endpoint without offloading it blocks the entire event loop, causing poor concurrency and performance bottlenecks under load. This was discovered in `backend/main.py`.
**Action:** Always use the asynchronous counterpart (`AsyncGroq`) in FastAPI async endpoints for network-bound operations to prevent blocking the event loop and ensure optimal concurrent request handling.
