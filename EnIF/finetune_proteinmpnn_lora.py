import argparse
import json
import math
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from protein_mpnn_utils import (
    StructureDataset,
    ProteinMPNN,
    tied_featurize,
    loss_nll,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# -----------------------------
# Utilities
# -----------------------------
def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def collate_fn(batch):
    return batch


# -----------------------------
# LoRA module
# -----------------------------
class LoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear with a trainable low-rank update:
        y = Wx + b + scale * B(A(x))
    """
    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()

        if not isinstance(base_linear, nn.Linear):
            raise TypeError("LoRALinear expects an nn.Linear module")

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.alpha = alpha
        self.scale = alpha / r if r > 0 else 1.0

        # frozen base weights
        self.weight = base_linear.weight
        self.bias = base_linear.bias
        self.weight.requires_grad = False
        if self.bias is not None:
            self.bias.requires_grad = False

        self.dropout = nn.Dropout(dropout)

        if r > 0:
            self.lora_A = nn.Linear(self.in_features, r, bias=False)
            self.lora_B = nn.Linear(r, self.out_features, bias=False)

            # standard LoRA init
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)
        else:
            self.lora_A = None
            self.lora_B = None

    def forward(self, x):
        out = torch.nn.functional.linear(x, self.weight, self.bias)
        if self.r > 0:
            out = out + self.scale * self.lora_B(self.lora_A(self.dropout(x)))
        return out


def replace_module_by_name(root_module, module_name, new_module):
    """
    Replace a submodule by dotted path.
    """
    parts = module_name.split(".")
    parent = root_module
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def apply_lora_by_name_patterns(model, target_keywords, r=8, alpha=16, dropout=0.0, verbose=True):
    """
    Apply LoRA to all nn.Linear modules whose full name contains one of target_keywords.
    Returns list of replaced module names.
    """
    replaced = []

    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and any(k in name for k in target_keywords):
            lora_module = LoRALinear(module, r=r, alpha=alpha, dropout=dropout)
            replace_module_by_name(model, name, lora_module)
            replaced.append(name)

    if verbose:
        print(f"Applied LoRA to {len(replaced)} linear layers")
        for n in replaced:
            print(f"  - {n}")

    return replaced


def freeze_non_lora_params(model):
    for name, param in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


# -----------------------------
# ProteinMPNN forward/loss helper
# -----------------------------
def compute_batch_loss(model, batch, chain_id_dict, ca_only=False):
    X, S, mask, lengths, chain_M, chain_encoding_all, chain_list_list, \
    visible_list_list, masked_list_list, masked_chain_length_list_list, \
    chain_M_pos, omit_AA_mask, residue_idx, dihedral_mask, \
    tied_pos_list_of_lists_list, pssm_coef, pssm_bias, pssm_log_odds_all, \
    bias_by_res_all, tied_beta = tied_featurize(
        [batch],
        device,
        chain_id_dict,
        fixed_position_dict=None,
        omit_AA_dict=None,
        tied_positions_dict=None,
        pssm_dict=None,
        bias_by_res_dict=None,
        ca_only=ca_only,
    )

    randn = torch.randn(chain_M.shape, device=X.device)

    log_probs = model(
        X,
        S,
        mask,
        chain_M * chain_M_pos,
        residue_idx,
        chain_encoding_all,
        randn
    )

    loss_per_residue, loss_av = loss_nll(
        S,
        log_probs,
        mask * chain_M * chain_M_pos
    )

    return loss_av


# -----------------------------
# Main
# -----------------------------
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--val_jsonl", type=str, required=True)
    parser.add_argument("--train_chain_id_jsonl", type=str, required=True)
    parser.add_argument("--val_chain_id_jsonl", type=str, required=True)

    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_length", type=int, default=1000)
    parser.add_argument("--backbone_noise", type=float, default=0.0)
    parser.add_argument("--ca_only", action="store_true", default=False)

    # LoRA settings
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)

    # module targeting
    parser.add_argument(
        "--target_keywords",
        type=str,
        nargs="+",
        default=["W1", "W2", "W3", "W11", "W12", "W13"],
        help="Apply LoRA to linear layers whose full module name contains any of these substrings"
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Loading datasets...")
    train_dataset = StructureDataset(args.train_jsonl, truncate=None, max_length=args.max_length)
    val_dataset = StructureDataset(args.val_jsonl, truncate=None, max_length=args.max_length)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_fn
    )

    train_chain_id = load_json(args.train_chain_id_jsonl)
    val_chain_id = load_json(args.val_chain_id_jsonl)

    print("Loading base checkpoint...")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    model = ProteinMPNN(
        ca_only=args.ca_only,
        num_letters=21,
        node_features=128,
        edge_features=128,
        hidden_dim=128,
        num_encoder_layers=3,
        num_decoder_layers=3,
        augment_eps=args.backbone_noise,
        k_neighbors=checkpoint["num_edges"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])

    print("Applying LoRA...")
    replaced_modules = apply_lora_by_name_patterns(
        model,
        target_keywords=args.target_keywords,
        r=args.lora_r,
        alpha=args.lora_alpha,
        dropout=args.lora_dropout,
        verbose=True,
    )

    if len(replaced_modules) == 0:
         raise RuntimeError(
             "No modules were matched for LoRA. "
             "Try printing model.named_modules() and adjusting --target_keywords."
         )

    # important: newly inserted LoRA modules are created on CPU by default
    model = model.to(device)

    freeze_non_lora_params(model)

    total_params, trainable_params = count_parameters(model)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")
    print(f"Trainable fraction: {100.0 * trainable_params / total_params:.4f}%")

    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr
    )

    best_val = float("inf")
    best_epoch = -1
    history = {
        "train_loss": [],
        "val_loss": [],
        "best_val": None,
        "best_epoch": None,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "target_keywords": args.target_keywords,
        "replaced_modules": replaced_modules,
    }

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch}")

        # ---------------- train ----------------
        model.train()
        total_train_loss = 0.0

        for batch_list in train_loader:
            for batch in batch_list:
                optimizer.zero_grad()
                loss = compute_batch_loss(
                    model,
                    batch,
                    train_chain_id,
                    ca_only=args.ca_only
                )
                loss.backward()
                optimizer.step()
                total_train_loss += float(loss.item())

        train_loss = total_train_loss / len(train_dataset)
        print(f"Train loss: {train_loss:.6f}")

        # ---------------- validation ----------------
        model.eval()
        total_val_loss = 0.0

        with torch.no_grad():
            for batch_list in val_loader:
                batch = batch_list[0]
                loss = compute_batch_loss(
                    model,
                    batch,
                    val_chain_id,
                    ca_only=args.ca_only
                )
                total_val_loss += float(loss.item())

        val_loss = total_val_loss / len(val_dataset)
        print(f"Val loss: {val_loss:.6f}")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            history["best_val"] = best_val
            history["best_epoch"] = best_epoch

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "num_edges": checkpoint["num_edges"],
                    "noise_level": checkpoint.get("noise_level", None),
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "lora_dropout": args.lora_dropout,
                    "target_keywords": args.target_keywords,
                    "replaced_modules": replaced_modules,
                },
                os.path.join(args.output_dir, "best_checkpoint.pt"),
            )

        with open(os.path.join(args.output_dir, "history.json"), "w") as f:
            json.dump(history, f, indent=2)

    print("\nDone.")
    print(f"Best val: {best_val:.6f} at epoch {best_epoch}")


if __name__ == "__main__":
    main()
