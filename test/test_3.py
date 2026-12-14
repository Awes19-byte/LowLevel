"""
HackerRank-Style Coding Exercise: Resumable AI Token Stream Buffer
Role: Senior AI Infrastructure Engineer (Fin - Intercom)

PROBLEM STATEMENT
-----------------
During Fin's streaming LLM responses, distributed inference workers may emit
token chunks slightly out of order (0-indexed by `seq_id`: 0, 1, 2, ...). At the
same time, end-user web/mobile clients occasionally drop their connection mid-stream
and reconnect asking to replay tokens from a specific offset.

Implement the `StreamSession` class with the following methods:

1. __init__(self, max_buffer_size: int) -> None
   Initializes a stream session:
   - `commit_cursor` starts at `0` (the next `seq_id` needed to extend the
     contiguous committed stream).
   - `read_cursor` starts at `0` (the next committed `seq_id` not yet returned
     by `consume_contiguous`).
   - `max_buffer_size >= 0` caps both how far ahead of `commit_cursor` an
     out-of-order chunk may arrive and how many out-of-order chunks may be held
     in memory simultaneously.

2. ingest(self, seq_id: int, chunk: str) -> bool
   Processes an incoming `(seq_id, chunk)` pair:
   - Invalid offset: If `seq_id < 0`, return `False`.
   - Idempotent duplicates: If `seq_id` has already been committed (`seq_id < commit_cursor`)
     or is already waiting in the out-of-order buffer, ignore it and return `True`.
   - Buffer bounds check (for out-of-order `seq_id > commit_cursor`):
     Reject and return `False` if `(seq_id - commit_cursor) > max_buffer_size` OR
     the number of currently buffered out-of-order chunks is already `>= max_buffer_size`.
   - Otherwise, accept the chunk (return `True`):
     - If `seq_id == commit_cursor`, commit this chunk AND immediately commit any
       consecutive chunks (`commit_cursor + 1`, `commit_cursor + 2`, ...) that were
       waiting in the out-of-order buffer, advancing `commit_cursor`.
     - If `seq_id > commit_cursor`, store it in the out-of-order buffer until the
       missing gap is filled.

3. consume_contiguous(self) -> str
   Returns all newly committed chunks from `read_cursor` up to `commit_cursor`
   concatenated as a single string, and advances `read_cursor = commit_cursor`.
   - If no new contiguous chunks have been committed since the last call, returns `""`.

4. replay_from(self, seq_id: int) -> List[str]
   Supports client reconnection by returning the list of **committed** chunks
   starting at `seq_id` through `commit_cursor - 1` (inclusive).
   - Note: `replay_from` reads from the committed history regardless of whether
     `consume_contiguous()` has already been called.
   - Out-of-order (uncommitted) chunks must NOT be included.
   - If `seq_id < 0`, raise `ValueError`.
   - If `seq_id >= commit_cursor`, return `[]`.

CONSTRAINTS & ASSUMPTIONS
-------------------------
- `0 <= max_buffer_size <= 10^5`
- Target time complexity:
  - `ingest`: O(1) amortized per chunk (each chunk enters and leaves the pending
    buffer at most once).
  - `consume_contiguous`: O(K) where K is the number of newly consumed chunks.
  - `replay_from`: O(R) where R is the number of replayed chunks (O(1) slice setup).
"""

from typing import Dict, List


class StreamSession:
    def __init__(self, max_buffer_size: int) -> None:
        # TODO: Initialize committed chunk log, out-of-order pending map,
        #       commit_cursor, and read_cursor
        pass

    def ingest(self, seq_id: int, chunk: str) -> bool:
        # TODO: Validate offset, handle duplicates idempotently, enforce
        #       max_buffer_size bounds, and advance commit_cursor when contiguous
        pass

    def consume_contiguous(self) -> str:
        # TODO: Join newly committed chunks since read_cursor and advance read_cursor
        pass

    def replay_from(self, seq_id: int) -> List[str]:
        # TODO: Return committed chunks from seq_id onward
        pass


# =====================================================================
# TEST SUITE (HackerRank-style validation harness)
# =====================================================================
def run_tests() -> None:
    # --- Use Case 1: Basic in-order streaming and cursor advancement ---
    s1 = StreamSession(max_buffer_size=5)
    assert s1.consume_contiguous() == "", "UC1.1 empty stream should return empty str"

    assert s1.ingest(0, "Hello") is True, "UC1.2 failed"
    assert s1.ingest(1, ", ") is True, "UC1.3 failed"
    assert s1.ingest(2, "world!") is True, "UC1.4 failed"

    assert s1.consume_contiguous() == "Hello, world!", "UC1.5 failed"
    assert s1.consume_contiguous() == "", "UC1.6 second consume should be empty"

    # --- Use Case 2: Out-of-order arrival and gap resolution ---
    s2 = StreamSession(max_buffer_size=5)
    assert s2.ingest(0, "A") is True, "UC2.1 failed"
    assert s2.consume_contiguous() == "A", "UC2.2 failed"

    # Chunks 2 and 3 arrive before chunk 1
    assert s2.ingest(2, "C") is True, "UC2.3 failed"
    assert s2.ingest(3, "D") is True, "UC2.4 failed"
    assert s2.consume_contiguous() == "", "UC2.5 blocked on missing seq_id=1"

    # Chunk 1 arrives -> unlocks 1, 2, and 3 all at once
    assert s2.ingest(1, "B") is True, "UC2.6 failed"
    assert s2.consume_contiguous() == "BCD", "UC2.7 gap fill should flush B, C, D"

    # --- Use Case 3: Buffer capacity and gap-distance enforcement ---
    s3 = StreamSession(max_buffer_size=2)

    # Gap too far ahead (seq_id=3 while commit_cursor=0 -> distance 3 > 2)
    assert s3.ingest(3, "D") is False, "UC3.1 should reject gap > max_buffer_size"

    # Fill out-of-order buffer to capacity (2 items: seq 1 and seq 2)
    assert s3.ingest(1, "B") is True, "UC3.2 failed"
    assert s3.ingest(2, "C") is True, "UC3.3 failed"

    # Now commit_cursor is still 0; filling 0 flushes 0, 1, 2 and frees buffer
    assert s3.ingest(0, "A") is True, "UC3.4 failed"
    assert s3.consume_contiguous() == "ABC", "UC3.5 failed"

    # Now commit_cursor is 3, so seq_id=3 is accepted
    assert s3.ingest(3, "D") is True, "UC3.6 failed"
    assert s3.consume_contiguous() == "D", "UC3.7 failed"

    # --- Use Case 4: Idempotent duplicate handling (committed & pending) ---
    s4 = StreamSession(max_buffer_size=1)
    assert s4.ingest(1, " second") is True, "UC4.1 failed"

    # Duplicate of pending seq_id=1 must return True even though buffer is full (1/1)
    assert s4.ingest(1, " second") is True, "UC4.2 duplicate pending should be idempotent"

    assert s4.ingest(0, "first") is True, "UC4.3 failed"
    # Duplicate of already-committed seq_id=0 must return True
    assert s4.ingest(0, "first") is True, "UC4.4 duplicate committed should be idempotent"
    assert s4.consume_contiguous() == "first second", "UC4.5 duplicate must not double-emit"

    # --- Use Case 5: Client disconnect & replay_from(seq_id) ---
    s5 = StreamSession(max_buffer_size=5)
    s5.ingest(0, "Tok0 ")
    s5.ingest(1, "Tok1 ")
    s5.ingest(3, "Tok3_uncommitted")  # Out-of-order: seq 2 is still missing

    # Primary consumer reads committed tokens
    assert s5.consume_contiguous() == "Tok0 Tok1 ", "UC5.1 failed"

    # Reconnecting client replays from seq_id=1 -> sees Tok1, NOT Tok3
    assert s5.replay_from(1) == ["Tok1 "], "UC5.2 should only replay committed chunks"
    assert s5.replay_from(0) == ["Tok0 ", "Tok1 "], "UC5.3 failed"
    assert s5.replay_from(2) == [], "UC5.4 uncommitted offset should return []"

    # Once seq 2 arrives, both 2 and 3 become committed and replayable
    s5.ingest(2, "Tok2 ")
    assert s5.replay_from(1) == ["Tok1 ", "Tok2 ", "Tok3_uncommitted"], "UC5.5 failed"

    try:
        s5.replay_from(-1)
        assert False, "UC5.6 negative seq_id should raise ValueError"
    except ValueError:
        pass

    # --- Use Case 6: Strict in-order mode (max_buffer_size = 0) ---
    s6 = StreamSession(max_buffer_size=0)
    assert s6.ingest(1, "skip") is False, "UC6.1 max_buffer_size=0 rejects out-of-order"
    assert s6.ingest(0, "ok") is True, "UC6.2 allows exact next expected seq_id"
    assert s6.ingest(0, "ok") is True, "UC6.3 duplicate still idempotent"
    assert s6.consume_contiguous() == "ok", "UC6.4 failed"

    print("All use cases passed!")


if __name__ == "__main__":
    run_tests()