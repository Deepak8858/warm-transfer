## 2024-06-02 - Async Groq Client
**Learning:** Synchronous API clients (like `Groq`) inside FastAPI async endpoints block the event loop, causing performance bottlenecks for all concurrent requests.
**Action:** Always use the asynchronous equivalent (like `AsyncGroq`) and `await` network I/O calls to keep the FastAPI event loop unblocked.
