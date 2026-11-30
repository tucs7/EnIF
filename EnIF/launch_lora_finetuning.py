import argparse
import os
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subsets_root", type=str, required=True,
                        help="Root directory containing train12/, train24/, train48/")
    parser.add_argument("--output_root", type=str, required=True,
                        help="Directory where LoRA fine-tuning outputs will be written")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Base ProteinMPNN checkpoint, e.g. vanilla_model_weights/v_48_020.pt")
    parser.add_argument("--finetune_script", type=str, default="finetune_proteinmpnn_lora.py",
                        help="Path to the LoRA fine-tuning script")

    parser.add_argument("--subset_names", type=str, nargs="+",
                        default=["train12", "train24", "train48"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_length", type=int, default=1000)
    parser.add_argument("--backbone_noise", type=float, default=0.0)

    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    parser.add_argument("--target_keywords", type=str, nargs="+",
                        default=["W1", "W2", "W3", "W11", "W12", "W13"])

    parser.add_argument("--python_exec", type=str, default="python",
                        help="Python executable to use")
    parser.add_argument("--dry_run", action="store_true", default=False)

    args = parser.parse_args()

    os.makedirs(args.output_root, exist_ok=True)

    for subset_name in args.subset_names:
        subset_dir = Path(args.subsets_root) / subset_name
        if not subset_dir.exists():
            raise FileNotFoundError(f"Missing subset directory: {subset_dir}")

        train_jsonl = subset_dir / "train.jsonl"
        val_jsonl = subset_dir / "val.jsonl"
        train_chain = subset_dir / "train_chain_id.jsonl"
        val_chain = subset_dir / "val_chain_id.jsonl"

        for path in [train_jsonl, val_jsonl, train_chain, val_chain]:
            if not path.exists():
                raise FileNotFoundError(f"Missing required file: {path}")

        out_dir = Path(args.output_root) / f"{subset_name}_lora_r{args.lora_r}"

        cmd = [
            args.python_exec,
            args.finetune_script,
            "--train_jsonl", str(train_jsonl),
            "--val_jsonl", str(val_jsonl),
            "--train_chain_id_jsonl", str(train_chain),
            "--val_chain_id_jsonl", str(val_chain),
            "--checkpoint", args.checkpoint,
            "--output_dir", str(out_dir),
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--lr", str(args.lr),
            "--max_length", str(args.max_length),
            "--backbone_noise", str(args.backbone_noise),
            "--lora_r", str(args.lora_r),
            "--lora_alpha", str(args.lora_alpha),
            "--lora_dropout", str(args.lora_dropout),
            "--target_keywords",
        ] + args.target_keywords

        print("\nRunning:")
        print(" ".join(cmd))

        if not args.dry_run:
            subprocess.run(cmd, check=True)

    print("\nAll jobs finished.")


if __name__ == "__main__":
    main()
