"""
HackerRank-Style Coding Exercise: Load-Balanced LLM Endpoint Router
Role: Senior AI Infrastructure Engineer (Fin - Intercom)

PROBLEM STATEMENT
-----------------
Fin's inference gateway routes incoming AI requests across a pool of model replicas.
Because LLM generation is memory- and compute-bound, each replica enforces a strict
maximum concurrency cap (`max_concurrent`), and traffic should be spread evenly to
avoid hot-spotting and KV-cache thrashing.

Implement the `ModelRouter` class with the following methods:

1. __init__(self, replicas: List[str]) -> None
   Initializes the router with a list of replica IDs.
   - Each replica starts with `active_count = 0`, `max_concurrent = 2`, and has
     never been assigned a request (`last_assigned_seq = -1`).

2. set_capacity(self, replica_id: str, max_concurrent: int) -> None
   Sets or updates the maximum concurrent requests allowed for `replica_id`.
   - If `replica_id` is not yet registered in the pool, adds it with
     `active_count = 0`, `last_assigned_seq = -1`, and `max_concurrent`.
   - If `max_concurrent` is lowered below `active_count`, do NOT preempt or cancel
     in-flight requests; simply block new assignments to `replica_id` until its
     `active_count` drops strictly below `max_concurrent`.

3. route(self, request_id: str) -> Optional[str]
   Assigns `request_id` to an available replica (`active_count < max_concurrent`)
   using the following priority rules:
   - Rule 1 (Least Loaded): Pick the available replica with the fewest `active_count`.
   - Rule 2 (Longest Waiting): Break ties by picking the replica that has waited
     the longest since its last assignment (lowest `last_assigned_seq`; replicas
     that have never been assigned have `-1` and beat any previously assigned replica).
   - Rule 3 (Deterministic Tie-Break): If still tied (e.g., multiple never-used
     replicas), pick the lexicographically smallest `replica_id`.
   - Updates the chosen replica's `active_count += 1` and `last_assigned_seq`,
     records `request_id -> replica_id`, and returns the chosen `replica_id`.
   - Returns `None` if no replica has available capacity.

4. complete(self, request_id: str) -> None
   Marks `request_id` as finished and frees its concurrency slot (`active_count -= 1`)
   on its assigned replica.
   - Note: Completing a request frees capacity, but does NOT change the replica's
     `last_assigned_seq` (which tracks when a request was last *assigned* to it).
   - If `request_id` is unknown or already completed, treat as a safe no-op.

5. preview_next(self, k: int) -> List[str]
   Simulates `k` consecutive `route()` calls (assuming no completions occur in
   between) and returns the ordered list of `replica_id`s that would be chosen,
   WITHOUT mutating the router's state.
   - If fewer than `k` total free slots exist across all replicas, stop early and
     return as many `replica_id`s as can be scheduled (`len(result) <= k`).

CONSTRAINTS & ASSUMPTIONS
-------------------------
- `0 <= len(replicas) <= 10^5`, `max_concurrent >= 0`, `k >= 0`.
- Active `request_id`s are unique strings.
- Target time complexity:
  - `route` and `complete`: O(log N) amortized, where N is the number of replicas.
  - `set_capacity`: O(log N).
  - `preview_next(k)`: O(k log N) without copying the entire heap.
"""

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

@dataclass(frozen=False)
class Replica:
    replica_id: str
    active_count: int = 0
    last_assigned_seq: int = -1
    max_concurrent: int = 2


class ModelRouter:
    def __init__(self, replicas: List[str]) -> None:
        # Source of truth: O(1) lookup by replica_id and request_id
        self.replicas: Dict[str, Replica] = {r_id: Replica(r_id) for r_id in replicas}
        self.active_requests: Dict[str, str] = {}  # request_id -> replica_id
        self.seq: int = 0

    def set_capacity(self, replica_id: str, max_concurrent: int) -> None:
        # TODO: Update capacity (or register new replica) and push updated heap entry
        if replica_id not in self.replicas.keys():
            self.replicas[replica_id] = Replica(replica_id)
        else:
            self.replicas[replica_id].max_concurrent = max_concurrent


    def route(self, request_id: str) -> Optional[str]:
        # TODO: Pop stale/full entries until finding the optimal available replica,
        #       assign request, update state, and push updated tuple back to heap
        potential_replicas = {r_id: self.replicas[r_id].active_count for r_id in self.replicas.keys() if self.replicas[r_id].active_count < self.replicas[r_id].max_concurrent}
        if len(potential_replicas) == 0:
            return None
        potential_replicas = {r_id: self.replicas[r_id].last_assigned_seq for (r_id, a_c) in potential_replicas.items() if a_c == min(potential_replicas.values())}
        potential_replicas = {r_id: l_a_s for (r_id, l_a_s) in potential_replicas.items() if l_a_s == min(potential_replicas.values())}
        optimal_replicas = min(potential_replicas.keys())
        self.replicas[optimal_replicas].active_count += 1
        self.replicas[optimal_replicas].last_assigned_seq = self.seq
        self.seq += 1
        self.active_requests[request_id] = optimal_replicas
        return optimal_replicas

    def complete(self, request_id: str) -> None:
        # TODO: Free concurrency slot for request_id and push updated tuple to heap
        if request_id in self.active_requests.keys():
            assigned_replica = self.active_requests[request_id]
            self.replicas[assigned_replica].active_count -= 1
            self.active_requests.pop(request_id)

    def preview_next(self, k: int) -> List[str]:
        # TODO: Simulate k assignments without mutating canonical state
        replicas = []
        requests = []
        for i in range(k):
            rep = self.route(f"req-{i}")
            requests.append(f"req-{i}")
            if rep is not None:
                replicas.append(rep)
        for request in requests:
            self.complete(request)
        return replicas


# =====================================================================
# TEST SUITE (HackerRank-style validation harness)
# =====================================================================
def run_tests() -> None:
    # --- Use Case 1: Least-loaded routing, tie-breaking, and full saturation ---
    router = ModelRouter(["rep-a", "rep-b", "rep-c"])  # default cap = 2 each

    # All at active=0, never used -> lexicographical order
    assert router.route("req-1") == "rep-a", "UC1.1 failed"
    assert router.route("req-2") == "rep-b", "UC1.2 failed"
    assert router.route("req-3") == "rep-c", "UC1.3 failed"

    # All at active=1 -> longest since last assignment wins (rep-a -> rep-b -> rep-c)
    assert router.route("req-4") == "rep-a", "UC1.4 failed"
    assert router.route("req-5") == "rep-b", "UC1.5 failed"
    assert router.route("req-6") == "rep-c", "UC1.6 failed"

    # All 3 replicas now at 2/2 capacity
    assert router.route("req-7") is None, "UC1.7 should return None when all at capacity"

    # --- Use Case 2: Completions & "longest since assignment" semantics ---
    # Complete req-3 (on rep-c) first, then req-2 (on rep-b) second.
    # Both now have active=1, but rep-b's last assignment (seq 5) < rep-c's (seq 6).
    router.complete("req-3")
    router.complete("req-2")
    assert router.route("req-8") == "rep-b", "UC2.1 rep-b waited longer since assignment"

    # --- Use Case 3: preview_next(k) non-mutation & early stop ---
    r_prev = ModelRouter(["r1", "r2"])  # 4 total slots
    assert r_prev.route("q1") == "r1", "UC3.1 failed"

    # Remaining slots: r2 (0/2, seq=-1), r1 (1/2, seq=1)
    # Simulated sequence: r2 -> r1 -> r2 -> (exhausted)
    assert r_prev.preview_next(5) == ["r2", "r1", "r2"], "UC3.2 preview mismatch"
    assert r_prev.preview_next(0) == [], "UC3.3 preview(0) should be empty"

    # Confirm preview_next did not mutate state
    assert r_prev.route("q2") == "r2", "UC3.4 state mutated by preview_next"

    # --- Use Case 4: Dynamic set_capacity (drain, restore, add new replica) ---
    r_cap = ModelRouter(["r1", "r2"])
    assert r_cap.route("q1") == "r1"  # r1: 1/2
    assert r_cap.route("q2") == "r2"  # r2: 1/2
    assert r_cap.route("q3") == "r1"  # r1: 2/2

    # Lower r1 capacity to 1 while it has 2 active requests (graceful drain)
    r_cap.set_capacity("r1", 1)
    r_cap.complete("q1")  # r1 drops to 1/1 -> still at capacity!
    assert r_cap.route("q4") == "r2", "UC4.1 r1 at 1/1 should be skipped"
    assert r_cap.route("q5") is None, "UC4.2 both r1 (1/1) and r2 (2/2) full"

    # Raise r1 capacity to 3 -> immediately becomes eligible again
    r_cap.set_capacity("r1", 3)
    assert r_cap.route("q6") == "r1", "UC4.3 raised capacity should unlock r1"

    # Dynamically register a brand-new replica via set_capacity
    r_cap.set_capacity("r3", 2)
    assert r_cap.preview_next(2) == ["r3", "r3"], "UC4.4 new replica at 0/2 should be picked twice"

    # --- Use Case 5: Zero capacity & idempotent/unknown completions ---
    r_edge = ModelRouter(["r1"])
    r_edge.set_capacity("r1", 0)
    assert r_edge.route("q1") is None, "UC5.1 zero capacity should reject"
    assert r_edge.preview_next(2) == [], "UC5.2 zero capacity preview should be empty"

    r_edge.complete("does_not_exist")  # Should not raise or corrupt state
    r_edge.set_capacity("r1", 1)
    assert r_edge.route("q1") == "r1", "UC5.3 failed"
    r_edge.complete("q1")
    r_edge.complete("q1")  # Duplicate complete must not decrement active_count below 0
    assert r_edge.route("q2") == "r1", "UC5.4 failed"
    assert r_edge.route("q3") is None, "UC5.5 duplicate complete corrupted active_count"

    print("All use cases passed!")


if __name__ == "__main__":
    run_tests()