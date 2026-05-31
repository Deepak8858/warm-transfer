## 2026-05-31 - Optimize LiveKit Participant Removal
**Learning:** Removing a participant from a LiveKit room can be done directly by catching exceptions rather than listing all participants first, saving a network round trip.
**Action:** Always attempt direct target removal in LiveKit rather than doing a list + find pattern.
