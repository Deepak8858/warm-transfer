## 2024-05-15 - LiveKit API Participant Removal Network Optimization
**Learning:** LiveKit's `lk_api.room.remove_participant` API inherently handles missing participants by throwing an exception (expected 404 behavior). Prior logic performed a full `list_participants` network request and client-side loop just to verify existence before removal, effectively doubling network overhead for transfer completions.
**Action:** When working with external RPC/REST APIs, prefer direct action with graceful exception handling over pre-flight lookup checks to minimize redundant network round-trips.
