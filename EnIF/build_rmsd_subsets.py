import argparse
import json
import os
import random
from pathlib import Path

from protein_mpnn_utils import parse_PDB


def save_jsonl(entries, path):
    with open(path, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_name_list(path):
    names = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            names.append(Path(line).stem)
    return names


def parse_single_pdb(pdb_path, ca_only=False):
    parsed = parse_PDB(pdb_path, ca_only=ca_only)
    if not parsed:
        raise ValueError(f"parse_PDB returned no entries for {pdb_path}")
    if len(parsed) != 1:
        raise ValueError(f"Expected one parsed entry for {pdb_path}, got {len(parsed)}")
    return parsed[0]


def build_entries_from_names(names, pdb_dir, ca_only=False):
    entries = []
    missing = []

    for name in names:
        pdb_path = os.path.join(pdb_dir, f"{name}.pdb")
        if not os.path.isfile(pdb_path):
            missing.append(name)
            continue
        entry = parse_single_pdb(pdb_path, ca_only=ca_only)
        entries.append(entry)

    return entries, missing


def build_chain_id_dict(entries, designed_chains, fixed_chains):
    chain_dict = {}
    for entry in entries:
        chain_dict[entry["name"]] = [designed_chains, fixed_chains]
    return chain_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdb_dir", type=str, required=True,
                        help="Directory with all conformer PDB files")
    parser.add_argument("--split_dir", type=str, required=True,
                        help="Directory containing train_pdbs.txt, val_pdbs.txt, test_pdbs.txt")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory to create train12/, train24/, train48/ folders")
    parser.add_argument("--subset_sizes", type=int, nargs="+", default=[12, 24, 48],
                        help="Training subset sizes to generate")
    parser.add_argument("--designed_chains", type=str, nargs="+", default=["A"],
                        help="Chains to design, e.g. A")
    parser.add_argument("--fixed_chains", type=str, nargs="+", default=["B"],
                        help="Chains to keep fixed/context, e.g. B")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--nested", action="store_true", default=True,
                        help="Make nested subsets, e.g. train12 ⊂ train24 ⊂ train48")
    parser.add_argument("--ca_only", action="store_true", default=False,
                        help="Use CA-only parsing")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    train_pdbs_path = os.path.join(args.split_dir, "train_pdbs.txt")
    val_pdbs_path = os.path.join(args.split_dir, "val_pdbs.txt")
    test_pdbs_path = os.path.join(args.split_dir, "test_pdbs.txt")
    split_meta_path = os.path.join(args.split_dir, "split_meta.json")

    for path in [train_pdbs_path, val_pdbs_path, test_pdbs_path]:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing required split file: {path}")

    train_names = load_name_list(train_pdbs_path)
    val_names = load_name_list(val_pdbs_path)
    test_names = load_name_list(test_pdbs_path)

    print("Parsing training pool PDBs...")
    train_pool_entries, missing_train = build_entries_from_names(
        train_names, args.pdb_dir, ca_only=args.ca_only
    )
    print(f"Parsed {len(train_pool_entries)} training-pool conformers")

    print("Parsing validation PDBs...")
    val_entries, missing_val = build_entries_from_names(
        val_names, args.pdb_dir, ca_only=args.ca_only
    )
    print(f"Parsed {len(val_entries)} validation conformers")

    print("Parsing test PDBs...")
    test_entries, missing_test = build_entries_from_names(
        test_names, args.pdb_dir, ca_only=args.ca_only
    )
    print(f"Parsed {len(test_entries)} test conformers")

    if missing_train:
        raise ValueError(f"Missing training PDBs, e.g. {missing_train[:5]}")
    if missing_val:
        raise ValueError(f"Missing validation PDBs, e.g. {missing_val[:5]}")
    if missing_test:
        raise ValueError(f"Missing test PDBs, e.g. {missing_test[:5]}")

    subset_sizes = sorted(set(args.subset_sizes))
    n_train_pool = len(train_pool_entries)

    for s in subset_sizes:
        if s > n_train_pool:
            raise ValueError(
                f"Requested subset size {s}, but train pool has only {n_train_pool} conformers"
            )

    # Force crystal/non-snapshot PDB into every training subset.
    crystal_indices = [
        i for i, entry in enumerate(train_pool_entries)
        if "_snapshot_" not in entry["name"]
    ]

    if len(crystal_indices) != 1:
        raise ValueError(
            f"Expected exactly one crystal/non-snapshot entry in training pool, found {len(crystal_indices)}"
        )

    crystal_idx = crystal_indices[0]
    other_indices = [i for i in range(n_train_pool) if i != crystal_idx]

    rng = random.Random(args.seed)
    rng.shuffle(other_indices)

    subset_index_map = {}
    if args.nested:
        for s in subset_sizes:
            if s < 1:
                raise ValueError("Subset size must be at least 1 because crystal is always included.")
            subset_index_map[s] = [crystal_idx] + other_indices[:s - 1]
    else:
        for i, s in enumerate(subset_sizes):
            if s < 1:
                raise ValueError("Subset size must be at least 1 because crystal is always included.")
            local_rng = random.Random(args.seed + i)
            idx = list(other_indices)
            local_rng.shuffle(idx)
            subset_index_map[s] = [crystal_idx] + idx[:s - 1]

    val_chain_dict = build_chain_id_dict(
        val_entries,
        designed_chains=args.designed_chains,
        fixed_chains=args.fixed_chains,
    )
    test_chain_dict = build_chain_id_dict(
        test_entries,
        designed_chains=args.designed_chains,
        fixed_chains=args.fixed_chains,
    )

    summary = {
        "pdb_dir": args.pdb_dir,
        "split_dir": args.split_dir,
        "designed_chains": args.designed_chains,
        "fixed_chains": args.fixed_chains,
        "seed": args.seed,
        "nested": args.nested,
        "ca_only": args.ca_only,
        "n_train_pool": n_train_pool,
        "n_val": len(val_entries),
        "n_test": len(test_entries),
        "subset_sizes": subset_sizes,
        "subsets": {}
    }

    if os.path.isfile(split_meta_path):
        with open(split_meta_path, "r") as f:
            try:
                summary["original_split_meta"] = json.load(f)
            except Exception:
                pass

    for s in subset_sizes:
        subset_dir = os.path.join(args.output_dir, f"train{s}")
        os.makedirs(subset_dir, exist_ok=True)

        chosen_idx = subset_index_map[s]
        train_entries = [train_pool_entries[i] for i in chosen_idx]

        train_chain_dict = build_chain_id_dict(
            train_entries,
            designed_chains=args.designed_chains,
            fixed_chains=args.fixed_chains,
        )

        save_jsonl(train_entries, os.path.join(subset_dir, "train.jsonl"))
        save_json(train_chain_dict, os.path.join(subset_dir, "train_chain_id.jsonl"))

        save_jsonl(val_entries, os.path.join(subset_dir, "val.jsonl"))
        save_json(val_chain_dict, os.path.join(subset_dir, "val_chain_id.jsonl"))

        save_jsonl(test_entries, os.path.join(subset_dir, "test.jsonl"))
        save_json(test_chain_dict, os.path.join(subset_dir, "test_chain_id.jsonl"))

        summary["subsets"][f"train{s}"] = {
            "size": s,
            "train_names": [entry["name"] for entry in train_entries],
        }

        print(f"Wrote train{s} -> {subset_dir}")

    save_json(summary, os.path.join(args.output_dir, "subset_summary.json"))
    print(f"\nDone. Summary written to {os.path.join(args.output_dir, 'subset_summary.json')}")


if __name__ == "__main__":
    main()
