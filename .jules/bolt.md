## 2024-12-04 - LiveKit Participant Removal Optimization
**Learning:** LiveKit's `remove_participant` API handles non-existent participants gracefully and throws an exception if they are not found. Previously, we were doing a redundant `list_participants` network round-trip just to check if the participant existed before calling `remove_participant`.
**Action:** When working with LiveKit APIs or similar REST/RPC APIs, directly execute the action and handle the potential "not found" exception instead of preemptively fetching state, saving a full network round trip.
