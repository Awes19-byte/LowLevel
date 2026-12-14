import torch
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop
from torch.utils.flop_counter import FlopCounterMode

# ---------------------------------------------------------------------------------------------------------------------
# Predict one Kolibri-1 pre-training step on one B200, then compare with the measurement.
PEAK, HBM, NIC, NVL = 2.25e15, 8e12, 50e9, 900e9   # dense BF16 FLOP/s; bytes/s per direction

work = {                                  # per GPU per step, 98,304 tokens (derived estimates)
    "flops": {"dense": 1.343e15,          # QKV/O, shared expert, router, LM head
              "experts": 9.28e14,         # routed experts, forward recomputed in backward
              "attention": 8.63e14},      # FlashAttention core, backward = 2.5x forward
    "hbm_bytes": 4e12,                    # norms, SwiGLU, routing, permutes, loss (assumed)
    "link_bytes": {"IB": 132.2e9,         # FSDP all-gathers + fp32 reduce-scatters + DP6
                   "NVLink": 488e9},      # EP8 all-to-all
}
x = {"dense": 0.60, "experts": 0.45, "attention": 0.49}   # fraction of peak per class
y, z, hidden = 0.70, 0.90, 0.80           # HBM fraction, link fraction, share of comm hidden
bw = {"IB": NIC, "NVLink": NVL}

t_gemm = {k: f / (x[k] * PEAK) for k, f in work["flops"].items()}
t_comp = sum(t_gemm.values()) + work["hbm_bytes"] / (y * HBM)
t_link = {k: b / (z * bw[k]) for k, b in work["link_bytes"].items()}
exposed = sum(t - min(hidden * t, t_comp) for t in t_link.values())
t_pred, t_meas = t_comp + exposed, 5.94   # measured: running median (official)

model_flops = 2.779e15                    # causal-aware model FLOPs per GPU per step
print({k: round(v, 2) for k, v in t_gemm.items()}, f"compute {t_comp:.2f} s")
print({k: round(v, 2) for k, v in t_link.items()}, f"exposed {exposed:.2f} s")
print(f"predicted {t_pred:.2f} s | measured {t_meas} s | residual {t_meas - t_pred:+.2f} s")
print(f"MFU predicted {model_flops / (t_pred * PEAK):.1%} | measured {model_flops / (t_meas * PEAK):.1%}")

# ---------------------------------------------------------------------------------------------------------------------
class Block(torch.nn.Module):                      # x + down(gelu(up(x)))
    def __init__(self, d=1024, f=4096):
        super().__init__()
        self.up = torch.nn.Linear(d, f, bias=False)
        self.down = torch.nn.Linear(f, d, bias=False)
    def forward(self, x):
        return x + self.down(torch.nn.functional.gelu(self.up(x)))
from torch.autograd.graph import saved_tensors_hooks

def saved_bytes_per_sbh(block, x):
    """Bytes autograd keeps for backward, in units of s*b*h (x: [b, s, h], bf16)."""
    params = {p.untyped_storage().data_ptr() for p in block.parameters()}
    saved = {}                              # storage pointer -> bytes (views once)
    def pack(t):
        st = t.untyped_storage()
        if st.data_ptr() not in params:     # weights are saved too; skip them
            saved[st.data_ptr()] = st.nbytes()
        return t
    with saved_tensors_hooks(pack, lambda t: t):
        block(x)
    return sum(saved.values()) / x.numel()
blocks = torch.nn.ModuleList(Block() for _ in range(8))
N, T = sum(p.numel() for p in blocks.parameters()), 1024
x = torch.randn(T, 1024, requires_grad=True)
for recompute, early_stop in [(False, True), (True, True), (True, False)]:
    with set_checkpoint_early_stop(early_stop), FlopCounterMode(display=False) as fc:
        h = x
        for b in blocks:
            h = checkpoint(b, h, use_reentrant=False) if recompute else b(h)
            print(saved_bytes_per_sbh(b, h))
        h.pow(2).mean().backward()
    print(recompute, early_stop, fc.get_total_flops() / (N * T))
# False True 6.0    no recompute: executed = model FLOPs
# True True 7.0     default early stop: each block's last matmul is not re-run
# True False 8.0    textbook full recompute: HFU / MFU = 8 / 6
