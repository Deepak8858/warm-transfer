## 2026-05-26 - Blocking Sync API Clients in FastAPI
**Learning:** Using synchronous API clients like `Groq` directly within FastAPI async endpoints blocks the main event loop, causing severe latency spikes during network I/O.
**Action:** Always use non-blocking asynchronous clients like `AsyncGroq` with `await` to ensure concurrent request handling and optimal performance.
