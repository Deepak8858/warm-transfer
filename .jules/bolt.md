
## 2024-06-26 - [Removed Participant List Network Round-Trip in Backend]
**Learning:** Found an unnecessary network round-trip in the backend `remove_participant_from_room` function. It used a two-step approach: first listing all participants, then conditionally calling `remove_participant`. Because the LiveKit SDK handles the "not found" exception gracefully when directly calling `remove_participant`, the prior listing step was redundant and added latency.
**Action:** Always favor direct action and handling exceptions over checking for existence first when interacting with remote APIs or database systems, to save a network round-trip. Catch and gracefully handle expected 'not found' exceptions.
