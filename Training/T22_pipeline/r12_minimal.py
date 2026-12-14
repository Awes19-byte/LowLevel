"""R12 interview answer: the smallest 1F1B simulator worth writing on a whiteboard (45 lines).

pp_sim.py is the full version (seven schedules, peak memory, P2P latency, MoE all-to-all).
    python r12_minimal.py      # prints 0.2188 = 7/32, the A14 bubble
"""
def one_f_one_b(p, m):
    """Per-GPU op lists: p-d-1 warm-up forwards, then F/B pairs, then the drain."""
    orders = []
    for d in range(p):
        warm = min(p - d - 1, m)
        ops = [("F", i) for i in range(warm)]
        f, b = warm, 0
        while f < m:
            ops += [("F", f), ("B", b)]
            f, b = f + 1, b + 1
        ops += [("B", j) for j in range(b, m)]
        orders.append(ops)
    return orders


def simulate(orders, tF=1.0, tB=2.0):
    """Each GPU runs its list in order; an op starts when the GPU is free AND its input exists."""
    p, m = len(orders), len(orders[0]) // 2
    done, free, ptr, n_done = {}, [0.0] * p, [0] * p, 0

    def ready(kind, d, i):                   # earliest start, or None if the input is missing
        if kind == "F":
            return 0.0 if d == 0 else done.get(("F", d - 1, i))
        need = [done.get(("F", d, i))] + ([done.get(("B", d + 1, i))] if d < p - 1 else [])
        return None if None in need else max(need)

    while n_done < sum(map(len, orders)):
        moved = False
        for d in range(p):
            while ptr[d] < len(orders[d]):
                kind, i = orders[d][ptr[d]]
                r = ready(kind, d, i)
                if r is None:
                    break                    # blocked on a "recv": let the other GPUs run
                free[d] = done[(kind, d, i)] = max(free[d], r) + (tF if kind == "F" else tB)
                ptr[d], n_done, moved = ptr[d] + 1, n_done + 1, True
        if not moved:
            raise RuntimeError("deadlock: every GPU waits for an input")
    makespan = max(free)
    return makespan / (m * (tF + tB)) - 1    # bubble as a fraction of ideal compute


if __name__ == "__main__":
    print(f"{simulate(one_f_one_b(8, 32)):.4f}")
