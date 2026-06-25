## 2024-05-18 - Optimize LiveKit Participant Removal
**Learning:** Checking existence before acting ("check then act") with network calls adds unnecessary latency. Calling `list_participants` just to find if a participant exists before calling `remove_participant` adds an extra round-trip. LiveKit SDK safely throws a 404 (or similar exception) if the participant does not exist.
**Action:** Always prefer direct SDK state-mutating calls and handle the "not found" exception gracefully over querying for existence first, saving a network roundtrip and O(N) iteration.
