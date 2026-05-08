## 2023-10-27 - [Non-blocking Network I/O for LLMs]
**Learning:** Found a synchronous `Groq` client used inside an `async def` FastAPI route, meaning network latency would stall the entire server thread event loop. Discovered that the `groq` python package includes an `AsyncGroq` client specifically designed to run on the `asyncio` event loop without blocking it.
**Action:** Replaced `Groq` with `AsyncGroq` and awaited `chat.completions.create` to ensure the application maintains high throughput and low latency, especially when handling requests concurrently.
