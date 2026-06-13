
## 2025-02-20 - Optimize API List Building
**Learning:** In CPython, iterative `list.append()` calls inside tight loops (like mapping LiveKit API responses to Pydantic models in `get_rooms` and `get_participants`) introduce measurable overhead due to repeated method lookup and Python-level bytecode evaluation.
**Action:** Always favor list comprehensions when building simple homogeneous lists from iterables. They run predominantly at C-level speed and avoid loop overhead. However, be cautious not to sacrifice readability if the mapping logic becomes overly complex.
