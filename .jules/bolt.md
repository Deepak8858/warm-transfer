## 2024-05-24 - Remove redundant LiveKit list_participants
**Learning:** LiveKit participant removal can be optimized by directly attempting deletion with `api.RoomParticipantIdentity` and catching the exception for missing participants. Listing participants before deletion introduces an unnecessary network round-trip.
**Action:** Always prefer direct deletion/manipulation API calls and catch expected 404/not-found exceptions rather than performing a preliminary fetch/check over the network.
