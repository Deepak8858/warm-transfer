## 2024-XX-XX - [AsyncGroq for Non-Blocking AI Calls]
**Learning:** Found that `backend/main.py` was using the synchronous `Groq` client for its AI-driven voice and transfer completion endpoints (`/ai-voice` and `/initiate-transfer`). This blocks the FastAPI event loop during network requests, bottlenecking the entire backend on concurrent operations.
**Action:** Replaced `from groq import Groq` with `from groq import AsyncGroq` and used `await groq_client.chat.completions.create` to ensure the server can handle other requests concurrently while waiting for LLM completions.
