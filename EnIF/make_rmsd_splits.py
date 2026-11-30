
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
from Bio.PDB import PDBParser, Superimposer


BACKBONE_ATOMS = ("N", "CA", "C", "O")


def load_structure(parser, pdb_path):
    return parser.get_structure(Path(pdb_path).stem, pdb_path)


def get_chain_atoms(structure, chain_id, atom_mode="ca"):
    model = structure[0]
    if chain_id not in model:
        raise KeyError(f"Chain {chain_id} not found in structure {structure.id}")

    atoms = []
    for residue in model[chain_id]:
        if residue.id[0] != " ":
            continue

        if atom_mode == "ca":
            if "CA" in residue:
                atoms.append(residue["CA"])
        elif atom_mode == "backbone":
            if all(a in residue for a in BACKBONE_ATOMS):
                atoms.extend([residue[a] for a in BACKBONE_ATOMS])
        else:
            raise ValueError("atom_mode must be 'ca' or 'backbone'")

    return atoms


def get_chain_coords(structure, chain_id, atom_mode="ca"):
    atoms = get_chain_atoms(structure, chain_id, atom_mode=atom_mode)
    return np.array([atom.get_coord() for atom in atoms], dtype=float)


def superpose_on_chain(ref_structure, mob_structure, align_chain, use_ca_only=True):
    atom_mode = "ca" if use_ca_only else "backbone"

    ref_atoms = get_chain_atoms(ref_structure, align_chain, atom_mode=atom_mode)
    mob_atoms = get_chain_atoms(mob_structure, align_chain, atom_mode=atom_mode)

    if len(ref_atoms) == 0 or len(mob_atoms) == 0:
        raise ValueError(f"No usable atoms found for alignment on chain {align_chain}")

    if len(ref_atoms) != len(mob_atoms):
        raise ValueError(
            f"Alignment chain {align_chain} length mismatch: "
            f"ref={len(ref_atoms)} mobile={len(mob_atoms)}"
        )

    sup = Superimposer()
    sup.set_atoms(ref_atoms, mob_atoms)
    sup.apply(mob_structure.get_atoms())
    return sup.rms


def compute_designed_chain_rmsd(ref_structure, mob_structure, designed_chain, rmsd_atoms="backbone"):
    ref_coords = get_chain_coords(ref_structure, designed_chain, atom_mode=rmsd_atoms)
    mob_coords = get_chain_coords(mob_structure, designed_chain, atom_mode=rmsd_atoms)

    if len(ref_coords) == 0 or len(mob_coords) == 0:
        raise ValueError(f"No usable atoms found for RMSD on chain {designed_chain}")

    if len(ref_coords) != len(mob_coords):
        raise ValueError(
            f"Designed chain {designed_chain} length mismatch: "
            f"ref={len(ref_coords)} mobile={len(mob_coords)}"
        )

    diff = ref_coords - mob_coords
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def pairwise_rmsd(parser, ref_pdb, mob_pdb, align_chain, designed_chain,
                  align_atoms="ca", rmsd_atoms="backbone"):
    ref_structure = load_structure(parser, ref_pdb)
    mob_structure = load_structure(parser, mob_pdb)

    superpose_on_chain(
        ref_structure,
        mob_structure,
        align_chain=align_chain,
        use_ca_only=(align_atoms == "ca"),
    )

    return compute_designed_chain_rmsd(
        ref_structure,
        mob_structure,
        designed_chain=designed_chain,
        rmsd_atoms=rmsd_atoms,
    )


def is_far_enough(parser, candidate_pdb, selected_pdbs, align_chain, designed_chain,
                  min_rmsd, align_atoms="ca", rmsd_atoms="backbone"):
    """
    Early-stop RMSD check.
    Candidate is rejected immediately once any RMSD < threshold is found.
    """
    for selected_pdb in selected_pdbs:
        rmsd = pairwise_rmsd(
            parser,
            selected_pdb,
            candidate_pdb,
            align_chain=align_chain,
            designed_chain=designed_chain,
            align_atoms=align_atoms,
            rmsd_atoms=rmsd_atoms,
        )
        if rmsd < min_rmsd:
            return False
    return True


def save_list(paths, out_path):
    with open(out_path, "w") as f:
        for p in paths:
            f.write(f"{Path(p).name}\n")


def find_crystal_pdb(pdb_paths, crystal_name=None):
    if crystal_name is not None:
        matches = [p for p in pdb_paths if Path(p).name == crystal_name or Path(p).stem == Path(crystal_name).stem]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one crystal match for {crystal_name}, found {len(matches)}")
        return matches[0]

    candidates = [p for p in pdb_paths if "_snapshot_" not in Path(p).stem]
    if len(candidates) != 1:
        raise ValueError(
            "Could not automatically identify crystal PDB. "
            "Expected exactly one .pdb without '_snapshot_' in the name. "
            "Please provide --crystal_name."
        )
    return candidates[0]


def build_diverse_pool(parser, pdb_paths, crystal_pdb, pool_size, min_rmsd, seed,
                       align_chain, designed_chain, align_atoms, rmsd_atoms):
    """
    Build master pool:
      crystal + randomly ordered conformers accepted if far from all pool members.
    """
    snapshots = [p for p in pdb_paths if p != crystal_pdb and "_snapshot_" in Path(p).stem]

    rng = random.Random(seed)
    rng.shuffle(snapshots)

    pool = [crystal_pdb]
    rejected = []

    for candidate in snapshots:
        ok = is_far_enough(
            parser,
            candidate,
            pool,
            align_chain=align_chain,
            designed_chain=designed_chain,
            min_rmsd=min_rmsd,
            align_atoms=align_atoms,
            rmsd_atoms=rmsd_atoms,
        )

        if ok:
            pool.append(candidate)
            if len(pool) >= pool_size:
                break
        else:
            rejected.append(candidate)

    if len(pool) < pool_size:
        raise RuntimeError(
            f"Could only build pool of {len(pool)} structures, requested {pool_size}. "
            f"Try lowering --min_rmsd or increasing number of input conformers."
        )

    return pool, rejected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdb_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--pool_size", type=int, default=100,
                        help="Total selected pool size including crystal, e.g. 100 = crystal + 99 conformers")
    parser.add_argument("--n_test", type=int, default=20)
    parser.add_argument("--n_val", type=int, default=10)
    parser.add_argument("--n_train", type=int, default=70,
                        help="Training pool size including crystal")

    parser.add_argument("--crystal_name", type=str, default=None,
                        help="Crystal PDB filename or stem. If omitted, auto-detects one non-snapshot PDB.")

    parser.add_argument("--designed_chain", type=str, default="A")
    parser.add_argument("--align_chain", type=str, default="B")

    parser.add_argument("--min_rmsd", type=float, default=1.0)
    parser.add_argument("--align_atoms", type=str, default="ca", choices=["ca", "backbone"])
    parser.add_argument("--rmsd_atoms", type=str, default="backbone", choices=["ca", "backbone"])

    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    pdb_paths = sorted(
        str(Path(args.pdb_dir) / fn)
        for fn in os.listdir(args.pdb_dir)
        if fn.lower().endswith(".pdb")
    )

    if not pdb_paths:
        raise ValueError(f"No PDB files found in {args.pdb_dir}")

    if args.n_train + args.n_val + args.n_test != args.pool_size:
        raise ValueError(
            "Require n_train + n_val + n_test == pool_size. "
            f"Got {args.n_train}+{args.n_val}+{args.n_test} != {args.pool_size}"
        )

    crystal_pdb = find_crystal_pdb(pdb_paths, crystal_name=args.crystal_name)

    bio_parser = PDBParser(QUIET=True)

    selected_pool, rejected = build_diverse_pool(
        bio_parser,
        pdb_paths=pdb_paths,
        crystal_pdb=crystal_pdb,
        pool_size=args.pool_size,
        min_rmsd=args.min_rmsd,
        seed=args.seed,
        align_chain=args.align_chain,
        designed_chain=args.designed_chain,
        align_atoms=args.align_atoms,
        rmsd_atoms=args.rmsd_atoms,
    )

    crystal = selected_pool[0]
    conformers = selected_pool[1:]

    rng = random.Random(args.seed + 1000)
    rng.shuffle(conformers)

    test_selected = conformers[:args.n_test]
    val_selected = conformers[args.n_test:args.n_test + args.n_val]

    # Crystal is always in training.
    train_conformers_needed = args.n_train - 1
    train_selected = [crystal] + conformers[args.n_test + args.n_val:
                                          args.n_test + args.n_val + train_conformers_needed]

    if len(train_selected) != args.n_train:
        raise RuntimeError(
            f"Could not create training set of {args.n_train}; got {len(train_selected)}"
        )

    save_list(test_selected, os.path.join(args.output_dir, "test_pdbs.txt"))
    save_list(val_selected, os.path.join(args.output_dir, "val_pdbs.txt"))
    save_list(train_selected, os.path.join(args.output_dir, "train_pdbs.txt"))

    meta = {
        "pdb_dir": args.pdb_dir,
        "crystal_pdb": Path(crystal_pdb).name,
        "pool_size": args.pool_size,
        "designed_chain": args.designed_chain,
        "align_chain": args.align_chain,
        "min_rmsd": args.min_rmsd,
        "align_atoms": args.align_atoms,
        "rmsd_atoms": args.rmsd_atoms,
        "seed": args.seed,
        "n_total_available": len(pdb_paths),
        "n_selected_pool": len(selected_pool),
        "n_rejected_during_pool_building": len(rejected),
        "n_test": len(test_selected),
        "n_val": len(val_selected),
        "n_train": len(train_selected),
        "test_pdbs": [Path(p).name for p in test_selected],
        "val_pdbs": [Path(p).name for p in val_selected],
        "train_pdbs": [Path(p).name for p in train_selected],
        "selected_pool_pdbs": [Path(p).name for p in selected_pool],
    }

    with open(os.path.join(args.output_dir, "split_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("Done.")
    print(json.dumps({
        "crystal": Path(crystal_pdb).name,
        "n_total_available": len(pdb_paths),
        "pool_size": len(selected_pool),
        "n_test": len(test_selected),
        "n_val": len(val_selected),
        "n_train": len(train_selected),
        "min_rmsd": args.min_rmsd,
    }, indent=2))


if __name__ == "__main__":
    main()
