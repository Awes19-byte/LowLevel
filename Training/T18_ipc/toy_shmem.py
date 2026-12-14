"""A toy NVSHMEM on the CPU: a symmetric heap, one-sided puts, signals -- and MoE dispatch done two ways.

Every "PE" (processing element = one GPU in NVSHMEM) is a process. Each PE owns one heap (a shared-memory
segment). All PEs allocate the same objects in the same order, so an object lives at the SAME offset in every
heap: that is what "symmetric" means. A put writes straight into a peer's heap at that offset; the peer does
not post a receive. The peer learns that data arrived only from a signal written after the data.

Two dispatch layouts, mirroring DeepEP's two kernel families:
  * "counts"  (normal / high-throughput): first all-gather the per-destination counts, so every sender knows
               its exact write offset in each receiver's compact buffer. Two synchronisation rounds, and the
               receiver learns its exact size (in DeepEP the CPU waits for it: no CUDA graphs).
  * "slots"   (low-latency): each receiver reserves a fixed region per (local expert, sender) of max_tokens
               rows. Senders write one copy per (token, expert) without asking anyone. One round, static shapes,
               but the buffer is sized for the worst case.

Teaching shortcut: real NVSHMEM orders data before signal (putmem_signal / fence). Here we rely on x86 store
order and tiny copies. Run:  python toy_shmem.py
"""
import multiprocessing as mp
import time
import uuid
from multiprocessing import shared_memory

import numpy as np

HEAP_BYTES = 1 << 20          # per-PE symmetric heap (NVSHMEM_SYMMETRIC_SIZE plays this role)


class SymObj:
    """A symmetric object: same offset, shape and dtype on every PE."""

    def __init__(self, heap, offset, shape, dtype):
        self.heap, self.offset, self.shape, self.dtype = heap, offset, shape, dtype

    def on(self, pe):
        """View of this object inside PE `pe`'s heap (like nvshmem_ptr: load/store to a peer)."""
        buf = self.heap.shms[pe].buf
        return np.ndarray(self.shape, self.dtype, buffer=buf, offset=self.offset)

    def local(self):
        return self.on(self.heap.pe)


class SymmetricHeap:
    def __init__(self, tag, pe, npes, nbytes=HEAP_BYTES):
        self.pe, self.npes, self.nbytes, self.top = pe, npes, nbytes, 0
        self.shms = []
        for p in range(npes):                                # map every PE's heap into this process
            self.shms.append(shared_memory.SharedMemory(name=f"{tag}_{p}"))   # creator zero-fills + unlinks

    def malloc(self, shape, dtype):
        """Collective in spirit: every PE must call it with the same arguments in the same order."""
        dt = np.dtype(dtype)
        nbytes = int(np.prod(shape)) * dt.itemsize
        off = -(-self.top // 64) * 64                        # 64-byte alignment
        if off + nbytes > self.nbytes:
            raise MemoryError("symmetric heap exhausted")
        self.top = off + nbytes
        return SymObj(self, off, tuple(shape), dt)   # no zeroing here: a peer may already be writing to it

    def close(self):
        for s in self.shms:
            s.close()


def put(obj, rows, pe, at):
    """One-sided put: write `rows` into PE `pe`'s copy of obj, starting at index `at` (no receive needed)."""
    obj.on(pe)[at:at + len(rows)] = rows


def signal(sig, slot, pe, value=1):
    sig.on(pe)[slot] = value                                 # written AFTER the data it announces


def wait_until(sig, slot, value=1, timeout=20.0):
    """Spin on my own heap until sig[slot] == value (nvshmem_signal_wait_until)."""
    t0 = time.perf_counter()
    while sig.local()[slot] != value:
        if time.perf_counter() - t0 > timeout:
            raise TimeoutError(f"signal {slot} never arrived")
        time.sleep(0)


# --------------------------------------------------------------------------------------------- routing
def route(pe, n_tokens, n_experts, npes, topk, d, seed=0):
    """Deterministic tokens and top-k experts for one PE. Row = [src_pe, token_idx, payload...]."""
    rng = np.random.default_rng(seed * 1000 + pe)
    x = np.empty((n_tokens, d), np.float32)
    x[:, 0], x[:, 1] = pe, np.arange(n_tokens)
    x[:, 2:] = rng.standard_normal((n_tokens, d - 2))
    experts = np.stack([rng.choice(n_experts, topk, replace=False) for _ in range(n_tokens)])
    return x, experts


def expected(npes, n_tokens, n_experts, topk, d, seed=0):
    """Reference, computed without communication: per PE, (a) rows deduplicated per destination PE,
    (b) one (local_expert, row) copy per (token, expert) pair."""
    epp = n_experts // npes
    per_pe = [[] for _ in range(npes)]
    per_exp = [[] for _ in range(npes)]
    for src in range(npes):
        x, experts = route(src, n_tokens, n_experts, npes, topk, d, seed)
        for i, es in enumerate(experts):
            for dst in np.unique(es // epp):
                per_pe[dst].append(x[i])
            for e in es:
                per_exp[e // epp].append(np.concatenate([[e % epp], x[i]]))
    return [_sorted(np.array(w)) for w in per_pe], [_sorted(np.array(w)) for w in per_exp]


def _sorted(rows):
    keys = tuple(rows[:, c] for c in range(min(rows.shape[1], 3)))[::-1]
    return rows[np.lexsort(keys)] if len(rows) else rows


# --------------------------------------------------------------------------------------------- one PE
def _pe_main(tag, pe, npes, n_tokens, n_experts, topk, d, seed, out_q, barrier):
    heap = SymmetricHeap(tag, pe, npes)
    epp = n_experts // npes                                  # experts per PE ("local experts")
    x, experts = route(pe, n_tokens, n_experts, npes, topk, d, seed)
    dest = [np.unique(es // epp) for es in experts]          # dedup: one copy per destination PE
    per_dst = [np.array([x[i] for i, ds in enumerate(dest) if dst in ds], np.float32).reshape(-1, d)
               for dst in range(npes)]
    send_counts = np.array([len(r) for r in per_dst], np.int64)

    # Allocate everything first, in the same order on every PE (symmetric offsets).
    counts = heap.malloc((npes, npes), np.int64)             # layout 1: counts[src, dst], all-gathered
    cnt_sig = heap.malloc((npes,), np.uint64)
    recv_c = heap.malloc((npes * n_tokens, d), np.float32)   # bounded by npes*T rows; filled compactly
    dat_sig = heap.malloc((npes,), np.uint64)
    slots = heap.malloc((epp, npes, n_tokens, d), np.float32)   # layout 2: [local expert][src][slot]
    slot_cnt = heap.malloc((epp, npes), np.int64)
    slot_sig = heap.malloc((npes,), np.uint64)
    barrier.wait()        # nvshmem_malloc ends with a barrier: nobody puts into a heap that is not ready

    # ---- layout 1: "counts" (DeepEP normal mode): notify round, then data round.
    for dst in range(npes):                                  # round 1: put my counts row to everyone
        put(counts, send_counts[None, :], dst, at=pe)
        signal(cnt_sig, pe, dst)
    for src in range(npes):
        wait_until(cnt_sig, src)
    m = counts.local()                                       # now every PE knows the whole matrix
    for dst in range(npes):                                  # round 2: write at my exact offset
        off = int(m[:pe, dst].sum())                         # rows from lower-ranked senders come first
        put(recv_c, per_dst[dst], dst, at=off)
        signal(dat_sig, pe, dst)
    for src in range(npes):
        wait_until(dat_sig, src)
    total = int(m[:, pe].sum())                              # exact size (DeepEP: the CPU waits for this)
    got_counts = _sorted(recv_c.local()[:total].copy())

    # ---- layout 2: "slots" (DeepEP low-latency mode): one round, no offsets to negotiate.
    fill = np.zeros((npes, epp), np.int64)                   # next free slot per (dst, local expert)
    for i, es in enumerate(experts):                         # one copy per (token, expert): no dedup
        for e in es:
            dst, le = divmod(int(e), epp)
            slots.on(dst)[le, pe, fill[dst, le]] = x[i]      # my private region on dst
            fill[dst, le] += 1
    for dst in range(npes):
        slot_cnt.on(dst)[:, pe] = fill[dst]                  # counts travel with the data
        signal(slot_sig, pe, dst)
    for src in range(npes):
        wait_until(slot_sig, src)
    c, buf = slot_cnt.local(), slots.local()
    got_slots = _sorted(np.concatenate([np.concatenate([np.full((c[le, s], 1), le, np.float32),
                                                        buf[le, s, :c[le, s]]], axis=1)
                                        for le in range(epp) for s in range(npes)]))

    out_q.put(dict(pe=pe, counts=got_counts, slots=got_slots, received=total, copies=len(got_slots),
                   offsets=[o.offset for o in (counts, cnt_sig, recv_c, dat_sig, slots, slot_cnt, slot_sig)],
                   bytes_exact=total * d * 4, bytes_slots=buf.nbytes))
    heap.close()


def run_dispatch(npes=4, n_tokens=32, n_experts=16, topk=4, d=8, seed=0, timeout=60):
    """Start npes processes sharing symmetric heaps; return each PE's result dict (sorted by pe)."""
    tag = "t18_" + uuid.uuid4().hex[:10]
    shms = [shared_memory.SharedMemory(name=f"{tag}_{p}", create=True, size=HEAP_BYTES) for p in range(npes)]
    ctx = mp.get_context("spawn")
    q, barrier = ctx.Queue(), ctx.Barrier(npes)
    procs = [ctx.Process(target=_pe_main, args=(tag, p, npes, n_tokens, n_experts, topk, d, seed, q, barrier))
             for p in range(npes)]
    try:
        for p in procs:
            p.start()
        res = sorted((q.get(timeout=timeout) for _ in procs), key=lambda r: r["pe"])
        for p in procs:
            p.join(timeout)
        return res
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for s in shms:
            s.close()
            s.unlink()


def main():
    npes, n_tokens, n_experts, topk, d = 4, 32, 16, 4, 8
    res = run_dispatch(npes, n_tokens, n_experts, topk, d)
    want_pe, want_exp = expected(npes, n_tokens, n_experts, topk, d)
    print(f"{npes} PEs x {n_tokens} tokens, top-{topk} of {n_experts} experts ({n_experts // npes} per PE)")
    print("symmetric offsets identical on every PE:", all(r["offsets"] == res[0]["offsets"] for r in res))
    for r in res:
        ok1 = np.array_equal(r["counts"], want_pe[r["pe"]])
        ok2 = np.array_equal(r["slots"], want_exp[r["pe"]])
        print(f"  PE{r['pe']}: counts layout {r['received']:3d} rows (dedup per PE) ok={ok1} | "
              f"slots layout {r['copies']:3d} copies (per expert) ok={ok2}")
    r = res[0]
    print(f"receive memory on PE0: exact {r['bytes_exact']} B (counts layout) vs "
          f"{r['bytes_slots']} B reserved (slots: {n_experts // npes} experts x {npes} senders x {n_tokens} slots)")
    print("sync rounds before data can land: counts layout 2 (counts, then data); slots layout 1")


if __name__ == "__main__":
    main()
