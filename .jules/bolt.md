## 2024-06-07 - LiveKit Participant Removal Bottleneck
**Learning:** When removing a participant using the LiveKit SDK, calling `list_participants` first to verify their presence adds an unnecessary network round-trip. The `remove_participant` API call natively handles missing participants by raising an expected exception (e.g., 404).
**Action:** Rely on exception handling (`try...except`) to catch missing participant errors instead of preemptively querying state over the network.
