"""
HackerRank-Style Coding Exercise: Hybrid RAG Candidate Merger & Deduplicator
Role: Senior AI Infrastructure Engineer (Fin - Intercom)

PROBLEM STATEMENT
-----------------
Fin's Retrieval-Augmented Generation (RAG) pipeline queries multiple search
indexes in parallel (e.g., dense vector search, BM25 keyword search, and recent
help-center article search). Each index returns a ranked list of `(doc_id, score)`
pairs sorted in **descending** order by `score`.

Before building the LLM prompt, you must merge these ranked lists into a single
deduplicated context list of size at most `top_k`.

Implement `merge_search_results`:

    merge_search_results(
        ranked_lists: List[List[Tuple[str, float]]],
        blocked_doc_ids: Set[str],
        top_k: int,
    ) -> List[Tuple[str, float]]

REQUIREMENTS
------------
1. Exclude Blocked Documents: Any `doc_id` present in `blocked_doc_ids` must be
   omitted from the output.
2. Deduplicate Across Lists: The same `doc_id` may appear in multiple lists with
   different scores. Include each `doc_id` at most once, keeping its **highest**
   score across all lists.
3. Ranking & Deterministic Tie-Breaking:
   - Order results by `score` **descending**.
   - If two distinct documents have the exact same `score`, break ties by `doc_id`
     **ascending** (lexicographical order).
4. Early Termination: Return at most `top_k` `(doc_id, score)` pairs. If fewer
   than `top_k` valid unique documents exist across all lists, return all of them.
   If `top_k <= 0`, return `[]`.

CONSTRAINTS & ASSUMPTIONS
-------------------------
- `0 <= len(ranked_lists) <= 50` (M lists)
- Total candidates across all lists `N <= 10^5`
- Each individual list in `ranked_lists` is already sorted by `(-score, doc_id)`.
- Target time complexity: **O((K + D) log M)** where `K = top_k`, `D` is the
  number of skipped duplicate/blocked entries encountered before reaching `K`,
  and `M = len(ranked_lists)` — avoiding an O(N log N) full sort of all candidates.
"""

import heapq
from typing import List, Set, Tuple


def merge_search_results(
    ranked_lists: List[List[Tuple[str, float]]],
    blocked_doc_ids: Set[str],
    top_k: int,
) -> List[Tuple[str, float]]:
    # TODO: Use a max-heap over the heads of the M sorted lists to extract the
    #       top_k unique, unblocked documents in O((K + D) log M) time
    if top_k <= 0:
        return []
    unique = {}
    for ranks in ranked_lists:
        for rank in ranks:
            if rank[0] in blocked_doc_ids:
                continue
            if rank[0] in unique.keys():
                unique[rank[0]] = max(unique[rank[0]], rank[1])
            else:
                unique[rank[0]] = rank[1]
    sorted_ranks = sorted(unique.items(), key=lambda item: item[1], reverse=True)[:top_k]
    if top_k > len(sorted_ranks):
        return sorted_ranks
    for i in range(0, top_k - 1, 2):
        if sorted_ranks[i][1] == sorted_ranks[i + 1][1]:
            doc_names = sorted((sorted_ranks[i][0], sorted_ranks[i + 1][0]))
            if doc_names[0] != sorted_ranks[i][0]:
                sorted_ranks[i] = (doc_names[0], sorted_ranks[i][1])
                sorted_ranks[i + 1] = (doc_names[1], sorted_ranks[i][1])

    return sorted_ranks



# =====================================================================
# TEST SUITE (HackerRank-style validation harness)
# =====================================================================
def run_tests() -> None:
    # --- Use Case 1: Multi-list merge, deduplication (keep max score), and blocklist ---
    vector_results = [("doc_a", 0.95), ("doc_b", 0.80), ("doc_c", 0.60)]
    bm25_results = [("doc_b", 0.90), ("doc_d", 0.85), ("doc_a", 0.50)]
    recency_results = [("doc_e", 0.88), ("doc_d", 0.70)]

    merged = merge_search_results(
        ranked_lists=[vector_results, bm25_results, recency_results],
        blocked_doc_ids={"doc_b"},
        top_k=3,
    )
    # Highest scores: doc_a (0.95), doc_b (0.90 - blocked), doc_e (0.88), doc_d (0.85)
    assert merged == [
        ("doc_a", 0.95),
        ("doc_e", 0.88),
        ("doc_d", 0.85),
    ], f"UC1.1 unexpected result: {merged}"

    # --- Use Case 2: Duplicate appearing first with lower score in one list ---
    # Even though list_1 has ("doc_x", 0.99) and list_2 has ("doc_x", 0.40),
    # max-heap pops ("doc_x", 0.99) first and skips ("doc_x", 0.40) later.
    l1 = [("doc_y", 0.92), ("doc_x", 0.91)]
    l2 = [("doc_x", 0.99), ("doc_z", 0.50)]
    assert merge_search_results([l1, l2], set(), top_k=3) == [
        ("doc_x", 0.99),
        ("doc_y", 0.92),
        ("doc_z", 0.50),
    ], "UC2.1 failed to retain highest score across lists"

    # --- Use Case 3: Deterministic tie-breaking on equal scores ---
    t1 = [("doc_z", 0.90), ("doc_a", 0.80)]
    t2 = [("doc_m", 0.90), ("doc_b", 0.80)]
    assert merge_search_results([t1, t2], set(), top_k=3) == [
        ("doc_m", 0.90),
        ("doc_z", 0.90),
        ("doc_a", 0.80),
    ], "UC3.1 score ties should break by doc_id ascending"

    # --- Use Case 4: top_k larger than available unique unblocked docs ---
    small = [[("d1", 0.7), ("d2", 0.6)], [("d1", 0.5)]]
    assert merge_search_results(small, blocked_doc_ids={"d2"}, top_k=10) == [
        ("d1", 0.7)
    ], "UC4.1 should return all available valid docs when < top_k"

    # --- Use Case 5: Empty lists, all blocked, and top_k = 0 ---
    assert merge_search_results([], set(), top_k=5) == [], "UC5.1 empty outer list"
    assert merge_search_results([[], [("d1", 0.8)], []], set(), top_k=5) == [
        ("d1", 0.8)
    ], "UC5.2 empty inner lists"
    assert merge_search_results([vector_results], {"doc_a", "doc_b", "doc_c"}, top_k=5) == [], (
        "UC5.3 all blocked"
    )
    assert merge_search_results([vector_results], set(), top_k=0) == [], "UC5.4 top_k=0"

    print("All Problem 5 use cases passed!")


if __name__ == "__main__":
    run_tests()