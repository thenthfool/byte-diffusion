"""Train on any byte file, then generate or infill with the saved model."""

import argparse
import hashlib
import math
from dataclasses import asdict
from pathlib import Path

import torch

from byte_diffusion import ByteDiffusion, Config, MASK, corrupt, diffusion_loss, sample

DEMO_DATA = Path(__file__).parent / "data" / "workshop.txt"


def get_device(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def batch_loss(model, stream, batch_size, rng, device):
    length = model.config.context
    starts = torch.randint(len(stream) - length + 1, (batch_size, 1), generator=rng)
    clean = stream[starts + torch.arange(length)].long()
    noisy = corrupt(clean, generator=rng)
    return diffusion_loss(model, clean.to(device), noisy.to(device))


@torch.no_grad()
def validation_loss(model, stream, batch_size, seed, device):
    # Reuse the same held-out windows and noise at every checkpoint.
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    losses = [batch_loss(model, stream, batch_size, rng, device).item() for _ in range(8)]
    model.train()
    return sum(losses) / len(losses)


def train(args, device):
    config = Config(context=args.context, patch_size=args.patch_size,
                    byte_dim=args.byte_dim, width=args.width,
                    layers=args.layers, heads=args.heads, mixer=args.mixer,
                    aggregation=args.aggregation)
    raw = args.data.read_bytes()
    split = int(0.9 * len(raw))
    if min(split, len(raw) - split) < config.context:
        raise ValueError("Both the training and validation splits need a full context.")
    stream = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    train_bytes, val_bytes = stream[:split], stream[split:]

    model = ByteDiffusion(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = torch.Generator().manual_seed(args.seed + 1)
    params = sum(p.numel() for p in model.parameters())
    print(f"{params:,} parameters | {device} | {len(train_bytes):,} train bytes | "
          f"{len(val_bytes):,} validation bytes", flush=True)

    val = validation_loss(model, val_bytes, args.batch_size, args.seed + 2, device)
    print(f"step 0 | val {val / math.log(2):.3f} bits/byte", flush=True)
    running_loss = 0.0
    since_report = 0
    for step in range(1, args.steps + 1):
        loss = batch_loss(model, train_bytes, args.batch_size, rng, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss += loss.item()
        since_report += 1

        if step % args.eval_every == 0 or step == args.steps:
            val = validation_loss(model, val_bytes, args.batch_size, args.seed + 2, device)
            print(f"step {step} | train {running_loss / since_report / math.log(2):.3f} "
                  f"| val {val / math.log(2):.3f} bits/byte", flush=True)
            running_loss = 0.0
            since_report = 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(config), "weights": model.state_dict(),
                "step": args.steps, "seed": args.seed, "lr": args.lr,
                "batch_size": args.batch_size, "data_sha256": hashlib.sha256(raw).hexdigest()},
               args.out)
    print(f"Saved {args.out}")


def generate(args, device):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    # Earlier checkpoints used direct flat packing.
    config = {"aggregation": "flat", **checkpoint["config"]}
    model = ByteDiffusion(Config(**config))
    model.load_state_dict(checkpoint["weights"])
    model.to(device).eval()

    prefix, suffix = args.prefix.encode("utf-8"), args.suffix.encode("utf-8")
    gap = args.new_bytes
    if gap is None:
        gap = model.config.context - len(prefix) - len(suffix)
    if gap < 1 or len(prefix) + gap + len(suffix) > model.config.context:
        raise ValueError("Prefix, gap and suffix must fit the context in bytes; gap must be positive.")
    initial = torch.tensor([list(prefix) + [MASK] * gap + list(suffix)], device=device)
    result = sample(model, initial, args.steps, args.temperature)
    raw = bytes(result[0].tolist())
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_bytes(raw)
    print(raw.decode("utf-8", errors="backslashreplace"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    training = sub.add_parser("train")
    training.add_argument("--data", type=Path, default=DEMO_DATA)
    training.add_argument("--out", type=Path, default=Path("runs/model.pt"))
    training.add_argument("--context", type=int, default=128)
    training.add_argument("--patch-size", type=int, default=4)
    training.add_argument("--byte-dim", type=int, default=32)
    training.add_argument("--width", type=int, default=128)
    training.add_argument("--layers", type=int, default=3)
    training.add_argument("--heads", type=int, default=4)
    training.add_argument("--mixer", choices=["attention", "recurrent"], default="attention")
    training.add_argument("--aggregation", choices=["dyadic", "flat"], default="dyadic")
    training.add_argument("--steps", type=int, default=500)
    training.add_argument("--batch-size", type=int, default=16)
    training.add_argument("--lr", type=float, default=3e-4)
    training.add_argument("--eval-every", type=int, default=100)

    generation = sub.add_parser("sample")
    generation.add_argument("checkpoint", type=Path)
    generation.add_argument("--prefix", default="")
    generation.add_argument("--suffix", default="")
    generation.add_argument("--new-bytes", type=int)
    generation.add_argument("--steps", type=int,
                            help="Parallel reveal rounds (default: one byte at a time)")
    generation.add_argument("--temperature", type=float, default=1.0)
    generation.add_argument("--out", type=Path)
    for command in (training, generation):
        command.add_argument("--device", default="auto")
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--threads", type=int, default=4)

    args = parser.parse_args()
    if (args.steps is not None and args.steps < 1) or args.threads < 1:
        parser.error("steps and threads must be positive")
    if args.command == "train" and min(args.lr, args.batch_size, args.eval_every) <= 0:
        parser.error("lr, batch-size and eval-every must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = get_device(args.device)
    if args.command == "train":
        train(args, device)
    else:
        generate(args, device)


if __name__ == "__main__":
    main()
