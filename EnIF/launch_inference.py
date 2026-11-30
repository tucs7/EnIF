import argparse
import os
import subprocess
from pathlib import Path


def count_jsonl_entries(path):
    n = 0
    with open(path, "r") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def run_command(cmd, dry_run=False):
    print("\nRunning:")
    print(" ".join(cmd))
    if not dry_run:
        subprocess.run(cmd, check=True)


def infer_label_from_ckpt(path):
    # e.g. tests4/outputs/lora_runs/train6_lora_r8/best_checkpoint.pt -> train6
    parent = Path(path).parent.name
    if "_lora" in parent:
        return parent.split("_lora")[0]
    return parent


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--protein_mpnn_run", type=str, default="protein_mpnn_run.py")
    parser.add_argument("--python_exec", type=str, default="python")

    parser.add_argument("--base_checkpoint", type=str, required=True)

    parser.add_argument("--test_jsonl", type=str, required=True)
    parser.add_argument("--test_chain_id_jsonl", type=str, required=True)

    parser.add_argument("--crystal_pdb", type=str, default=None)  # Legacy option; unused
    parser.add_argument("--crystal_design_chains", type=str, default="A")

    parser.add_argument("--output_root", type=str, required=True)

    parser.add_argument("--sampling_temp", type=str, default="0.1")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num_seq_per_target", type=int, default=None)

    parser.add_argument("--vanilla_weights_dir", type=str, default="vanilla_model_weights")
    parser.add_argument("--vanilla_model_name", type=str, default="v_48_020")

    parser.add_argument(
        "--finetuned_checkpoints",
        type=str,
        nargs="+",
        required=True,
        help="Fine-tuned checkpoint paths, e.g. train6_lora_r8/best_checkpoint.pt ..."
    )
    parser.add_argument(
        "--finetuned_labels",
        type=str,
        nargs="+",
        default=None,
        help="Optional labels matching checkpoints, e.g. train6 train12 train24 train48 train70"
    )

    parser.add_argument("--dry_run", action="store_true", default=False)

    args = parser.parse_args()
    os.makedirs(args.output_root, exist_ok=True)

    n_test = count_jsonl_entries(args.test_jsonl)
    print(f"Detected {n_test} conformers in test set")

    if args.num_seq_per_target is None:
        num_seq_per_target = n_test
        print(f"Using default num_seq_per_target = {num_seq_per_target} (matches test set size)")
    else:
        num_seq_per_target = args.num_seq_per_target
        print(f"Using user-defined num_seq_per_target = {num_seq_per_target}")

    num_seq_per_target = str(num_seq_per_target)

    if args.finetuned_labels is not None:
        if len(args.finetuned_labels) != len(args.finetuned_checkpoints):
            raise ValueError("--finetuned_labels must have same length as --finetuned_checkpoints")
        labels = args.finetuned_labels
    else:
        labels = [infer_label_from_ckpt(p) for p in args.finetuned_checkpoints]

    # Only the five fine-tuned test-set jobs are permitted.
    allowed_labels = {"train6", "train12", "train24", "train48", "train70"}
    model_specs = []
    seen_labels = set()
    for label, ckpt in zip(labels, args.finetuned_checkpoints):
        if label == "trainu48":
            label = "train48"
        if label not in allowed_labels:
            raise ValueError(f"Unsupported fine-tuned label: {label}")
        if label in seen_labels:
            raise ValueError(f"Duplicate fine-tuned label: {label}")
        seen_labels.add(label)
        model_specs.append(
            {
                "label": label,
                "weights_dir": str(Path(ckpt).parent),
                "model_name": Path(ckpt).stem,
                "base_checkpoint_path": args.base_checkpoint,
            }
        )

    for spec in model_specs:
        label = spec["label"]

        out_test = os.path.join(args.output_root, f"{label}_test")

        cmd_test = [
            args.python_exec,
            args.protein_mpnn_run,
            "--jsonl_path", args.test_jsonl,
            "--chain_id_jsonl", args.test_chain_id_jsonl,
            "--out_folder", out_test,
            "--num_seq_per_target", num_seq_per_target,
            "--sampling_temp", args.sampling_temp,
            "--batch_size", str(args.batch_size),
            "--path_to_model_weights", spec["weights_dir"],
            "--model_name", spec["model_name"],
            "--seed", str(args.seed),
        ]

        if spec["base_checkpoint_path"] is not None:
            cmd_test += ["--base_checkpoint_path", spec["base_checkpoint_path"]]

        run_command(cmd_test, dry_run=args.dry_run)

    print("\nAll generation jobs finished.")


if __name__ == "__main__":
    main()
