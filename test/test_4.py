"""
HackerRank-Style Coding Exercise: GPU Inference Slot & Peak Concurrency Analyzer
Role: Senior AI Infrastructure Engineer (Fin - Intercom)

PROBLEM STATEMENT
-----------------
Fin's infrastructure team analyzes historical LLM inference traces to size
dedicated GPU clusters. Each historical request is represented as a tuple:
    `(request_id: str, start_ms: int, end_ms: int, memory_mb: int)`
representing a half-open execution interval `[start_ms, end_ms)`.

Implement the following three functions:

1. merge_busy_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]
   Given a list of `(start_ms, end_ms)` active periods (not necessarily sorted),
   merge all overlapping OR directly adjacent (`prev_end == next_start`) intervals
   into minimal disjoint busy periods, sorted ascending by start time.
   - Example: `[(30, 40), (10, 20), (20, 30)]` -> `[(10, 40)]`.

2. min_gpus_unit_capacity(requests: List[Tuple[str, int, int, int]]) -> int
   Assuming every request requires an entire dedicated GPU (1 unit of compute,
   ignoring `memory_mb`), return the minimum number of GPUs needed so that no
   request ever has to wait in a queue.
   - Because intervals are half-open `[start_ms, end_ms)`, a request ending at
     `t = 20` frees its GPU in time for a request starting at `t = 20`.
   - Return `0` if `requests` is empty.

3. min_gpus_with_memory(
       requests: List[Tuple[str, int, int, int]], gpu_memory_cap: int
   ) -> int
   Now multiple concurrent requests CAN share the same GPU as long as the sum of
   their `memory_mb` at any point in time does not exceed `gpu_memory_cap`.
   - Requests cannot be split across multiple GPUs. If any request has
     `memory_mb > gpu_memory_cap` or `memory_mb < 0`, raise `ValueError`.
   - Implement a **Chronological Best-Fit** heuristic:
     a) Sort requests by `(start_ms, -memory_mb)` (process earlier arrivals first;
        at the same start timestamp, place larger memory footprints first).
     b) Before placing a request at `start_ms`, release all finished requests
        (`end_ms <= start_ms`) across active GPUs.
     c) Assign the request to the existing GPU that has enough free memory
        (`free_mem >= memory_mb`) and leaves the **smallest remaining free memory**
        (`free_mem - memory_mb` minimized).
     d) If no existing GPU can fit the request, allocate a new GPU with capacity
        `gpu_memory_cap`.
   - Return the total number of GPUs allocated.

CONSTRAINTS & ASSUMPTIONS
-------------------------
- `0 <= len(requests) <= 10^5`
- `0 <= start_ms < end_ms <= 10^12`
- `gpu_memory_cap > 0`
- Target time complexity:
  - `merge_busy_intervals`: O(N log N)
  - `min_gpus_unit_capacity`: O(N log N)
  - `min_gpus_with_memory`: O(N log N + N * G), where G is GPUs allocated.
"""

import heapq
from typing import List, Tuple


def merge_busy_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    merged: List[Tuple[int, int]] = []
    # After sorting by start, an interval can only overlap/touch the LAST merged one.
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:  # "<=" also merges adjacent ones
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def min_gpus_unit_capacity(requests: List[Tuple[str, int, int, int]]) -> int:
    # Min-heap of end times: one entry per GPU, holding when that GPU becomes free.
    gpu_free_at: List[int] = []
    for _, start, end, _ in sorted(requests, key=lambda r: r[1]):
        if gpu_free_at and gpu_free_at[0] <= start:
            # Earliest-free GPU is already free ([start, end) is half-open): reuse it.
            heapq.heapreplace(gpu_free_at, end)
        else:
            heapq.heappush(gpu_free_at, end)  # every GPU is busy: add one
    return len(gpu_free_at)


def min_gpus_with_memory(
    requests: List[Tuple[str, int, int, int]], gpu_memory_cap: int
) -> int:
    for request_id, _, _, memory_mb in requests:
        if memory_mb < 0 or memory_mb > gpu_memory_cap:
            raise ValueError(
                f"request {request_id!r} needs {memory_mb} MB, "
                f"GPU capacity is {gpu_memory_cap} MB"
            )

    free_mem: List[int] = []  # free_mem[g] = free memory on GPU g right now
    running: List[Tuple[int, int, int]] = []  # min-heap of (end_ms, gpu, memory_mb)

    # a) earlier arrivals first; at the same start, larger footprints first
    for _, start, end, memory_mb in sorted(requests, key=lambda r: (r[1], -r[3])):
        # b) release every request that finished by now (half-open: end <= start)
        while running and running[0][0] <= start:
            _, gpu, released_mb = heapq.heappop(running)
            free_mem[gpu] += released_mb

        # c) best fit: the GPU that leaves the least free memory after placing it
        best_gpu = -1
        for gpu, free in enumerate(free_mem):
            if free >= memory_mb and (best_gpu == -1 or free < free_mem[best_gpu]):
                best_gpu = gpu

        # d) nothing fits: open a new GPU
        if best_gpu == -1:
            free_mem.append(gpu_memory_cap)
            best_gpu = len(free_mem) - 1

        free_mem[best_gpu] -= memory_mb
        heapq.heappush(running, (end, best_gpu, memory_mb))

    return len(free_mem)


# =====================================================================
# TEST SUITE (HackerRank-style validation harness)
# =====================================================================
def run_tests() -> None:
    # --- Use Case 1: merge_busy_intervals ---
    assert merge_busy_intervals([]) == [], "UC1.1 empty input failed"
    assert merge_busy_intervals([(10, 20)]) == [(10, 20)], "UC1.2 single interval failed"

    raw = [(30, 40), (10, 25), (20, 30), (50, 60), (52, 55)]
    assert merge_busy_intervals(raw) == [(10, 40), (50, 60)], "UC1.3 merge failed"

    # --- Use Case 2: min_gpus_unit_capacity ---
    assert min_gpus_unit_capacity([]) == 0, "UC2.1 empty requests should return 0"

    # Half-open boundary: [10, 20) and [20, 30) reuse the same GPU
    touching = [
        ("r1", 10, 20, 4000),
        ("r2", 20, 30, 4000),
        ("r3", 30, 40, 4000),
    ]
    assert min_gpus_unit_capacity(touching) == 1, "UC2.2 touching intervals need 1 GPU"

    # Peak concurrency = 3 during [20, 25)
    overlapping = [
        ("r1", 10, 30, 4000),
        ("r2", 15, 25, 4000),
        ("r3", 20, 40, 4000),
        ("r4", 30, 50, 4000),  # starts right as r1 ends
    ]
    assert min_gpus_unit_capacity(overlapping) == 3, "UC2.3 peak concurrency should be 3"

    # --- Use Case 3: min_gpus_with_memory (sharing & temporal reuse) ---
    # Two 8GB requests overlap, then finish at t=50; two more 8GB requests run at [50, 100)
    shared = [
        ("r1", 0, 50, 8000),
        ("r2", 10, 50, 8000),
        ("r3", 50, 100, 8000),
        ("r4", 50, 100, 8000),
    ]
    assert min_gpus_with_memory(shared, gpu_memory_cap=16000) == 1, "UC3.1 should fit on 1 GPU"

    # --- Use Case 4: Best-Fit vs. First-Fit verification ---
    # Cap = 16000:
    # - r1 (t=0, 4000MB) -> opens GPU 1 (free: 12000)
    # - r2 (t=5, 13000MB) -> doesn't fit GPU 1, opens GPU 2 (free: 3000)
    # - r3 (t=10, 3000MB) -> Best-Fit chooses GPU 2 (leaves 0 free) over GPU 1 (leaves 9000)
    # - r4 (t=15, 12000MB) -> fits cleanly into GPU 1's remaining 12000MB -> 2 GPUs total!
    best_fit_trace = [
        ("r1", 0, 100, 4000),
        ("r2", 5, 100, 13000),
        ("r3", 10, 100, 3000),
        ("r4", 15, 100, 12000),
    ]
    assert min_gpus_with_memory(best_fit_trace, gpu_memory_cap=16000) == 2, (
        "UC4.1 Best-Fit should pack trace into 2 GPUs"
    )

    # --- Use Case 5: Oversized request validation ---
    try:
        min_gpus_with_memory([("huge", 0, 10, 24000)], gpu_memory_cap=16000)
        assert False, "UC5.1 request exceeding gpu_memory_cap should raise ValueError"
    except ValueError:
        pass

    print("All Problem 4 use cases passed!")


if __name__ == "__main__":
    run_tests()