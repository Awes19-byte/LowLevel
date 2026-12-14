"""
HackerRank-Style Coding Exercise: Multi-Tenant Rolling Token Rate Limiter
Role: Senior AI Infrastructure Engineer (Fin - Intercom)

PROBLEM STATEMENT
-----------------
Fin enforces per-workspace token budgets over a rolling time window so that a
traffic spike from one enterprise customer does not degrade LLM latency for others.

Implement the `TokenRateLimiter` class with the following methods:

1. __init__(self, window_sec: int) -> None
   Initializes the rate limiter with a rolling window duration of `window_sec`
   seconds (`window_ms = window_sec * 1000`).

2. set_limit(self, workspace_id: str, max_tokens: int) -> None
   Sets or updates the maximum allowed tokens per rolling window for `workspace_id`.
   - If `set_limit` has not been called for a workspace, its limit defaults to 0.
   - Lowering a limit does NOT retroactively cancel previously admitted requests;
     it simply blocks new requests until active usage drops below the new cap.

3. allow_request(self, workspace_id: str, timestamp_ms: int, estimated_tokens: int) -> bool
   Evaluates an incoming LLM request at `timestamp_ms`:
   - Evicts all recorded entries strictly outside the inclusive rolling window:
     `[timestamp_ms - window_ms, timestamp_ms]`.
   - If `current_tokens + estimated_tokens <= max_tokens`, records the token
     reservation at `timestamp_ms` and returns `True`.
   - Otherwise, leaves state unchanged (aside from evicting expired entries) and
     returns `False`.

4. adjust_tokens(self, workspace_id: str, timestamp_ms: int, delta: int) -> None
   Reconciles token usage once actual completion tokens are known, where
   `timestamp_ms` is the original request's timestamp and `delta` is
   `actual_tokens - estimated_tokens` (can be negative or positive):
   - If the entry at `timestamp_ms` has already expired relative to the
     workspace's latest observed timestamp (or does not exist), ignore the update.
   - Otherwise, update that request's recorded token count (clamped at >= 0) and
     update the workspace's running token total accordingly.
   - Note: A positive `delta` may temporarily push active usage above `max_tokens`
     (since the request already ran), which should block subsequent requests until
     enough tokens expire.

CONSTRAINTS & ASSUMPTIONS
-------------------------
- `window_sec >= 1`, `max_tokens >= 0`, `estimated_tokens >= 0`.
- Timestamps (`timestamp_ms`) for `allow_request` are monotonically
  non-decreasing per workspace (duplicate timestamps are possible).
- Target time complexity: O(1) amortized for `allow_request` and `set_limit`.
"""

from collections import deque
from typing import Deque, Dict, Tuple


class TokenRateLimiter:
    def __init__(self, window_sec: int) -> None:
        # TODO: Initialize data structures
        self.window_ms = window_sec * 1000
        self.workspaces_limit = {}

    def set_limit(self, workspace_id: str, max_tokens: int) -> None:
        # TODO: Set or update workspace rolling token limit
        self.workspaces_limit[workspace_id] = max_tokens

    def allow_request(
        self, workspace_id: str, timestamp_ms: int, estimated_tokens: int
    ) -> bool:
        # TODO: Evict expired entries, check quota, record if allowed
        pass

    def adjust_tokens(
        self, workspace_id: str, timestamp_ms: int, delta: int
    ) -> None:
        # TODO: Reconcile actual vs. estimated tokens for an active request
        pass


# =====================================================================
# TEST SUITE (HackerRank-style validation harness)
# =====================================================================
def run_tests() -> None:
    # --- Use Case 1: Basic admission, accumulation, and rejection ---
    limiter = TokenRateLimiter(window_sec=10)  # 10,000 ms window
    limiter.set_limit("ws_1", 1000)

    assert limiter.allow_request("ws_1", 1000, 400) is True, "UC1.1 failed"
    assert limiter.allow_request("ws_1", 5000, 500) is True, "UC1.2 failed"
    assert limiter.allow_request("ws_1", 6000, 101) is False, "UC1.3 should reject over-cap"
    assert limiter.allow_request("ws_1", 6000, 100) is True, "UC1.4 should allow exact cap"

    # --- Use Case 2: Exact rolling window boundary [t - window_ms, t] ---
    # At t = 11000, window is [1000, 11000]. Entry at t = 1000 is STILL active.
    assert limiter.allow_request("ws_1", 11000, 1) is False, "UC2.1 boundary should be inclusive"
    # At t = 11001, window is [1001, 11001]. Entry at t = 1000 (400 tokens) expires.
    assert limiter.allow_request("ws_1", 11001, 400) is True, "UC2.2 expired entry should free 400"

    # --- Use Case 3: Multi-tenant isolation & unconfigured workspaces ---
    limiter.set_limit("ws_2", 200)
    assert limiter.allow_request("ws_1", 11002, 1) is False, "UC3.1 ws_1 should still be full"
    assert limiter.allow_request("ws_2", 11002, 200) is True, "UC3.2 ws_2 should have isolated quota"
    assert limiter.allow_request("unknown_ws", 11002, 1) is False, "UC3.3 default limit should be 0"

    # --- Use Case 4: Dynamic set_limit updates mid-window ---
    limiter_dyn = TokenRateLimiter(window_sec=10)
    limiter_dyn.set_limit("ws_a", 1000)
    assert limiter_dyn.allow_request("ws_a", 1000, 800) is True, "UC4.1 failed"

    # Lower cap below current active usage (800 > 500)
    limiter_dyn.set_limit("ws_a", 500)
    assert limiter_dyn.allow_request("ws_a", 2000, 100) is False, "UC4.2 lowered cap should block"

    # Raise cap above current active usage
    limiter_dyn.set_limit("ws_a", 1200)
    assert limiter_dyn.allow_request("ws_a", 2000, 400) is True, "UC4.3 raised cap should allow"

    # --- Use Case 5: Token reconciliation (adjust_tokens) & expiration ---
    limiter_adj = TokenRateLimiter(window_sec=10)
    limiter_adj.set_limit("ws_b", 1000)

    # Reserve 600 at t=1000 and 300 at t=2000 (total = 900)
    assert limiter_adj.allow_request("ws_b", 1000, 600) is True, "UC5.1 failed"
    assert limiter_adj.allow_request("ws_b", 2000, 300) is True, "UC5.2 failed"

    # Req 1 used 350 fewer tokens than estimated -> actual = 250; total = 550
    limiter_adj.adjust_tokens("ws_b", 1000, -350)
    assert limiter_adj.allow_request("ws_b", 3000, 450) is True, "UC5.3 refund should free capacity"

    # Req 2 used 200 MORE tokens than estimated -> actual = 500; total = 1200 (> 1000 cap)
    limiter_adj.adjust_tokens("ws_b", 2000, 200)
    assert limiter_adj.allow_request("ws_b", 4000, 1) is False, "UC5.4 overage should block next req"

    # At t=11500, Req 1 (t=1000, adjusted to 250) expires -> remaining = 500 + 450 = 950
    assert limiter_adj.allow_request("ws_b", 11500, 50) is True, "UC5.5 only adjusted 250 should expire"

    # Late adjustment on already-expired Req 1 (t=1000) must be a no-op
    limiter_adj.adjust_tokens("ws_b", 1000, -250)
    assert limiter_adj.allow_request("ws_b", 11500, 1) is False, "UC5.6 expired adjustment ignored"

    # --- Use Case 6: Oversized single request & zero-token request ---
    limiter_edge = TokenRateLimiter(window_sec=5)
    limiter_edge.set_limit("ws_c", 500)
    assert limiter_edge.allow_request("ws_c", 1000, 501) is False, "UC6.1 single req > max_tokens"
    assert limiter_edge.allow_request("ws_c", 1000, 0) is True, "UC6.2 zero-token request"
    assert limiter_edge.allow_request("ws_c", 1000, 500) is True, "UC6.3 full capacity after zero-token"

    print("All use cases passed!")


if __name__ == "__main__":
    run_tests()