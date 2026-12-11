"""Train the VQ-VAE force encoder."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from .data import LABELS, classification_metrics, read_split
from .models.vqvae import VQVAEClassifier, masked_reconstruction_loss

MODULE = Path(__file__).resolve().parent


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def seed_all(torch, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def evaluate(torch, model, arrays, records, device):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for array in arrays:
            x = torch.from_numpy(array).unsqueeze(0).to(device)
            lengths = torch.tensor([len(array)])
            logits, _, _ = model(x, lengths, reconstruct=False)
            predictions.append(int(logits.argmax(dim=-1).item()))
    return classification_metrics([record["label"] for record in records], predictions)


def train_run(torch, args, train_arrays, train_records, eval_arrays,
              eval_records, device, out_dir):
    metrics_path = out_dir / "metrics.json"
    if args.resume and metrics_path.exists():
        print(f"Training already complete in {out_dir}")
        return
    seed_all(torch, args.seed)
    model = VQVAEClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)

    def collate(batch):
        sequences, labels = zip(*batch)
        # Keep the original lengths for the packed GRU and the reconstruction mask.
        lengths = torch.tensor([len(x) for x in sequences])
        padded = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
        return padded, torch.tensor(labels, dtype=torch.long), lengths

    samples = [(torch.from_numpy(a), row["label"]) for a, row in zip(train_arrays, train_records)]
    loader = torch.utils.data.DataLoader(samples, batch_size=args.batch_size, shuffle=True,
                                         generator=generator, collate_fn=collate, num_workers=0)
    start_epoch, history = 0, []
    checkpoint_path = out_dir / "last_checkpoint.pth"
    if args.resume and checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        start_epoch, history = saved["epoch"], saved["history"]
        # Resume the data shuffle and training from the saved random states.
        generator.set_state(saved["loader_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train()
        sums = {"loss": 0.0, "ce": 0.0, "reconstruction": 0.0, "vq": 0.0}
        correct, n = 0, 0
        for x, labels, lengths in loader:
            x, labels = x.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, reconstructed, vq_loss = model(x, lengths)
            ce = torch.nn.functional.cross_entropy(logits, labels)
            rec = masked_reconstruction_loss(reconstructed, x, lengths)
            # Train the classifier, sequence decoder and codebook together.
            loss = ce + args.reconstruction_weight * rec + vq_loss
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            batch_n = len(labels)
            for key, value in [("loss", loss), ("ce", ce), ("reconstruction", rec), ("vq", vq_loss)]:
                sums[key] += float(value.detach()) * batch_n
            correct += int((logits.argmax(-1) == labels).sum())
            n += batch_n
        row = {"epoch": epoch, **{k: v / n for k, v in sums.items()}, "train_accuracy": correct / n}
        history.append(row)
        if epoch == 1 or epoch % args.log_every == 0 or epoch == args.epochs:
            print(f"epoch={epoch}/{args.epochs} "
                  f"loss={row['loss']:.5f} train_acc={row['train_accuracy']:.3f}", flush=True)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            saved = {"seed": args.seed,
                     "epoch": epoch, "model_state_dict": model.state_dict(),
                     "optimizer_state_dict": optimizer.state_dict(), "history": history,
                     "loader_rng": generator.get_state(), "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                     "labels": LABELS}
            temporary = checkpoint_path.with_suffix(".tmp")
            torch.save(saved, temporary)
            temporary.replace(checkpoint_path)
            write_json(out_dir / "history.json", history)
    metrics = evaluate(torch, model, eval_arrays, eval_records, device)
    write_json(metrics_path, metrics)
    print(f"Validation accuracy={metrics['accuracy']:.4f}, macro F1={metrics['macro_f1']:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=MODULE / "dataset/processed")
    parser.add_argument("--output-dir", type=Path, default=MODULE / "checkpoints/trained")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--reconstruction-weight", type=float, default=1.0)
    parser.add_argument("--force-divisor", type=float, default=100.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true", help="Resume saved epochs using the same training options")
    args = parser.parse_args()
    for name in ["epochs", "batch_size", "threads", "log_every", "save_every", "force_divisor", "lr"]:
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.reconstruction_weight < 0 or args.seed < 0:
        parser.error("Loss weight and seed must be nonnegative")
    return args


def main():
    args = parse_args()
    import torch

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    settings = {key: str(value.resolve()) if isinstance(value, Path) else value
                for key, value in vars(args).items() if key not in ("output_dir", "resume")}
    root = args.output_dir.resolve()
    settings_path = root / "settings.json"
    if root.exists():
        if not args.resume:
            raise FileExistsError("Output directory exists. Choose a new --output-dir or use --resume.")
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Use the original training options to resume this run.")
    root.mkdir(parents=True, exist_ok=True)
    write_json(settings_path, settings)
    eval_records, eval_arrays = read_split(args.dataset_root / "validation.jsonl", args.force_divisor)
    print(f"Device: {device}; output: {root}", flush=True)
    train_records, train_arrays = read_split(args.dataset_root / "train.jsonl", args.force_divisor)
    train_run(torch, args, train_arrays, train_records, eval_arrays, eval_records, device, root)


if __name__ == "__main__":
    main()
