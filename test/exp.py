import heapq
from typing import List

class Solution:

    def getFinalState(
        self, nums: List[int], k: int, multiplier: int
    ) -> List[int]:
        MOD = 10**9 + 7

        # Edge case: multiplying by 1 never changes the array
        if multiplier == 1:
            return [x % MOD for x in nums]

        n = len(nums)
        max_val = max(nums)

        # Min-heap storing (current_value, original_index)
        heap = [(val, i) for i, val in enumerate(nums)]
        heapq.heapify(heap)

        # Phase 1: Simulate step-by-step using a min-heap ONLY until
        # the smallest element catches up to the initial maximum element.
        while k > 0 and heap[0][0] * multiplier <= max_val:
            val, idx = heapq.heappop(heap)
            heapq.heappush(heap, (val * multiplier, idx))
            k -= 1

        # Phase 2: Now every element is within one multiplication of each other.
        # Remaining k operations will cycle round-robin across the sorted heap!
        heap.sort()
        full_cycles, remainder = divmod(k, n)

        # Precompute the two possible multiplier powers using fast modular exponentiation
        pow_full = pow(multiplier, full_cycles, MOD)
        pow_rem = (pow_full * multiplier) % MOD

        res = [0] * n
        for i, (val, orig_idx) in enumerate(heap):
            # The first `remainder` smallest elements get 1 extra multiplication
            mult = pow_rem if i < remainder else pow_full
            res[orig_idx] = (val % MOD * mult) % MOD

        return res

nums = [2,1,1,1,3,5,6, 6]
k = 5
multiplier = 2
sol = Solution()
heapq.heapify(nums)
heapq.heappop(nums)
print(nums)
