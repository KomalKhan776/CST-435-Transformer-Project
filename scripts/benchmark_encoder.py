"""Benchmark: our hand-written TransformerEncoderBlock vs torch.nn.TransformerEncoderLayer.

Matched initialization: both models are built from the same seed, then our block's weights are
copied into PyTorch's layer (src.transformer.copy_block_to_torch), so step 0 is the same function.
Both are trained on the same synthetic task, with the same batches in the same order and the same
optimizer settings. The only thing that differs is the code inside the encoder block.

Synthetic task ("reverse"): input is 16 random tokens from a vocabulary of 20; the target at
position i is the token at position 15 - i. One encoder block with positional encoding can learn
this, because each position has to attend to its mirror position.

Outputs (committed so the README can show them):
  docs/benchmark/loss_curves.png   training loss of both models, step by step
  docs/benchmark/results.json      final losses, accuracy and single-step timings

Runs on a laptop CPU in well under a minute:
  python -m scripts.benchmark_encoder            (Windows: .venv\\Scripts\\python -m scripts.benchmark_encoder)
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.transformer import ToyEncoder, TransformerEncoderBlock, copy_block_to_torch  # noqa: E402

VOCAB, SEQ, D_MODEL, HEADS, D_FF = 20, 16, 64, 4, 128
OUT_DIR = ROOT / "docs" / "benchmark"


def make_models(seed: int) -> tuple[ToyEncoder, ToyEncoder]:
    """Two ToyEncoders that are identical except for the block implementation."""
    torch.manual_seed(seed)
    ours = ToyEncoder(VOCAB, D_MODEL, HEADS, block=TransformerEncoderBlock(D_MODEL, HEADS, D_FF))
    ref_layer = nn.TransformerEncoderLayer(D_MODEL, HEADS, dim_feedforward=D_FF, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
    ref = ToyEncoder(VOCAB, D_MODEL, HEADS, block=ref_layer)
    # matched initialization: everything outside the block, then the block itself
    ref.load_state_dict({k: v for k, v in ours.state_dict().items() if not k.startswith("block.")}, strict=False)
    copy_block_to_torch(ours.block, ref.block)
    return ours, ref


def batches(n_steps: int, batch_size: int, seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The same fixed list of (input, target) batches is fed to both models."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n_steps):
        x = torch.randint(0, VOCAB, (batch_size, SEQ), generator=g)
        out.append((x, x.flip(1)))
    return out


def train(model: ToyEncoder, data: list[tuple[torch.Tensor, torch.Tensor]], lr: float) -> list[float]:
    """Train with Adam and return the loss at every step."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    losses = []
    model.train()
    for x, y in data:
        opt.zero_grad()
        loss = loss_fn(model(x).reshape(-1, VOCAB), y.reshape(-1))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def accuracy(model: ToyEncoder, seed: int) -> float:
    """Token accuracy on 1,000 fresh sequences."""
    model.eval()
    x = torch.randint(0, VOCAB, (1000, SEQ), generator=torch.Generator().manual_seed(seed))
    return (model(x).argmax(-1) == x.flip(1)).float().mean().item()


def time_step(model: ToyEncoder, batch_size: int, repeats: int, forward_only: bool) -> dict[str, float]:
    """Median wall-clock time of one training step (forward + backward + Adam) or one forward pass."""
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randint(0, VOCAB, (batch_size, SEQ))
    y = x.flip(1)
    times = []
    for i in range(repeats + 5):  # first 5 are warm-up
        t0 = time.perf_counter()
        if forward_only:
            model.eval()
            with torch.no_grad():
                model(x)
        else:
            model.train()
            opt.zero_grad()
            nn.functional.cross_entropy(model(x).reshape(-1, VOCAB), y.reshape(-1)).backward()
            opt.step()
        if i >= 5:
            times.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": statistics.median(times), "p10_ms": sorted(times)[len(times) // 10],
            "p90_ms": sorted(times)[(len(times) * 9) // 10]}


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark our encoder block against PyTorch's.")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--threads", type=int, default=1, help="CPU threads (1 makes timings comparable)")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    ours, ref = make_models(args.seed)
    x0 = torch.randint(0, VOCAB, (4, SEQ))
    with torch.no_grad():
        ours.eval(), ref.eval()
        init_gap = (ours(x0) - ref(x0)).abs().max().item()

    data = batches(args.steps, args.batch_size, args.seed + 1)
    loss_ours = train(ours, data, args.lr)
    loss_ref = train(ref, data, args.lr)

    timing_models = make_models(args.seed)
    timing = {
        name: {"train_step": time_step(m, args.batch_size, args.repeats, False),
               "forward_only": time_step(m, args.batch_size, args.repeats, True)}
        for name, m in zip(["handwritten", "torch.nn.TransformerEncoderLayer"], timing_models)
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "task": f"reverse a sequence of {SEQ} tokens (vocab {VOCAB})",
        "config": {"d_model": D_MODEL, "heads": HEADS, "d_ff": D_FF, "steps": args.steps,
                   "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed, "threads": args.threads},
        "max_output_difference_at_init": init_gap,
        "final_loss": {"handwritten": loss_ours[-1], "torch.nn.TransformerEncoderLayer": loss_ref[-1]},
        "max_loss_difference_over_training": max(abs(a - b) for a, b in zip(loss_ours, loss_ref)),
        "test_accuracy": {"handwritten": accuracy(ours, 123), "torch.nn.TransformerEncoderLayer": accuracy(ref, 123)},
        "single_step_timing_ms": timing,
        "machine": {"python": platform.python_version(), "torch": torch.__version__,
                    "processor": platform.processor() or platform.machine(), "system": platform.system()},
        "losses": {"handwritten": loss_ours, "torch.nn.TransformerEncoderLayer": loss_ref},
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(loss_ours, label="hand-written block", lw=2)
    a1.plot(loss_ref, label="torch.nn.TransformerEncoderLayer", lw=1.2, ls="--")
    a1.set(title="Training loss, matched initialization", xlabel="step", ylabel="cross-entropy")
    a1.legend()
    names = list(timing)
    a2.bar([n.replace("torch.nn.", "torch.nn.\n") for n in names],
           [timing[n]["train_step"]["median_ms"] for n in names], color=["#4C72B0", "#DD8452"])
    a2.set(title=f"Median time of one training step (batch {args.batch_size}, {args.threads} thread)", ylabel="ms")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "loss_curves.png", dpi=120)

    print(f"max output difference at step 0: {init_gap:.2e} (0 means the initializations match)")
    for n in names:
        print(f"{n:34s} final loss {results['final_loss'][n]:.4f}  accuracy {results['test_accuracy'][n]:.3f}  "
              f"train step {timing[n]['train_step']['median_ms']:.2f} ms  forward {timing[n]['forward_only']['median_ms']:.2f} ms")
    print(f"wrote {OUT_DIR / 'loss_curves.png'} and {OUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
