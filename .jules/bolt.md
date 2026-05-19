## 2025-05-19 - Use Async API Clients for Non-Blocking FastAPI Endpoints
**Learning:** Using synchronous clients (like `Groq`) inside a FastAPI async route (like `/initiate-transfer` and `/ai-voice`) blocks the entire asyncio event loop, causing severe latency and throughput issues for the web server during network calls.
**Action:** Replace synchronous `Groq` with `AsyncGroq` and use `await` to ensure non-blocking network I/O in the backend async endpoints.
