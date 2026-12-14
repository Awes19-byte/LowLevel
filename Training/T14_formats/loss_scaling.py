"""Why FP16 needs loss scaling (and BF16 does not), and a dynamic loss scaler with torch.amp.GradScaler's rule.

Run:  python loss_scaling.py
"""
import torch

GRADS = [1e-3, 1e-5, 1e-7, 3e-8, 1e-9]


def roundtrip(values, dtype, scale=1.0):
    """Store scale*g in `dtype`, then unscale in fp64: what survives of each gradient."""
    g = torch.tensor(values, dtype=torch.float64)
    return ((g * scale).to(dtype).double() / scale).tolist()


class DynamicLossScaler:
    """torch.amp.GradScaler's update rule: on inf/NaN, skip the step and multiply the scale by backoff_factor;
    after growth_interval consecutive clean steps, multiply it by growth_factor."""

    def __init__(self, init_scale=2.0 ** 16, growth_factor=2.0, backoff_factor=0.5, growth_interval=2000):
        self.scale, self.growth, self.backoff = init_scale, growth_factor, backoff_factor
        self.interval, self.good = growth_interval, 0

    def update(self, found_inf):
        """Call once per step. Returns True if the optimizer step should run."""
        if found_inf:
            self.scale *= self.backoff
            self.good = 0
            return False
        self.good += 1
        if self.good == self.interval:
            self.scale *= self.growth
            self.good = 0
        return True


def gradscaler_trajectory(inf_steps, n_steps, init_scale=8.0, growth_interval=3):
    """Drive the real torch.amp.GradScaler on CPU; inject inf gradients at the given steps; return the scales."""
    p = torch.nn.Parameter(torch.ones(4))
    opt = torch.optim.SGD([p], lr=0.0)
    scaler = torch.amp.GradScaler('cpu', init_scale=init_scale, growth_interval=growth_interval)
    scales = []
    for t in range(n_steps):
        x = torch.full((4,), float('inf') if t in inf_steps else 1.0)
        loss = (p * x).sum()
        scaler.scale(loss).backward()
        scaler.step(opt)          # unscales, checks for inf/NaN, skips opt.step() if any
        scaler.update()           # backoff or growth
        opt.zero_grad(set_to_none=True)
        scales.append(scaler.get_scale())
    return scales


if __name__ == '__main__':
    print('gradient values      ', GRADS)
    print('fp16, no scaling     ', [f'{v:.4g}' for v in roundtrip(GRADS, torch.float16)])
    print('fp16, scale 2^16     ', [f'{v:.4g}' for v in roundtrip(GRADS, torch.float16, 2.0 ** 16)])
    print('bf16, no scaling     ', [f'{v:.4g}' for v in roundtrip(GRADS, torch.bfloat16)])
    print('fp16 overflow: 70000 ->', roundtrip([7e4], torch.float16)[0], '| bf16:', roundtrip([7e4], torch.bfloat16)[0])
    print('GradScaler on CPU, inf at steps 2 and 3:', gradscaler_trajectory({2, 3}, 10))
