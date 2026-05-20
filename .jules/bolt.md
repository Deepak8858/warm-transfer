## 2024-05-20 - Use AsyncGroq to Prevent Event Loop Blocking
**Learning:** Calling synchronous LLM APIs (like `Groq`) inside FastAPI async endpoints blocks the entire event loop, preventing concurrent handling of other incoming requests until the API call completes.
**Action:** Always prefer the asynchronous version of network-bound API clients (e.g., `AsyncGroq` instead of `Groq`) and `await` the completions in FastAPI async endpoints to maximize concurrent throughput.
