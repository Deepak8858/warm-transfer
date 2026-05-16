## 2024-05-16 - Async I/O for FastAPI Network Calls
**Learning:** In FastAPI, synchronous network calls (like standard `Groq()` API requests) block the main event loop, significantly degrading performance under load by stalling other concurrent requests.
**Action:** Always use asynchronous clients (e.g., `AsyncGroq`) and `await` their network I/O methods inside async FastAPI endpoint handlers to ensure the event loop remains unblocked.
