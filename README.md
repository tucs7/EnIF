# EnIF: Ensemble-informed Inverse Folding

EnIF is a computational framework for system-specific adaptation of pre-trained inverse folding models using conformational ensembles. The current implementation combines ProteinMPNN with Low-Rank Adaptation (LoRA) to enable a controllable balance between native sequence recovery and sequence diversity.

The workflow consists of four main steps:

1. RMSD-based conformer selection and dataset splitting.
2. Construction of nested training subsets.
3. LoRA-based fine-tuning of ProteinMPNN.
4. Sequence generation using the adapted models.

## Usage

### Input preparation

Place the reference binder–protein target complex (`crystal.pdb`) and the corresponding conformational ensemble in the `conformers_all` directory. The FRODAN-generated conformational ensembles used in the study can be downloaded from Zenodo.

In the following example, chain A corresponds to the binder to be redesigned, while chain B corresponds to the protein target retained as structural context. Adjust the chain identifiers according to your system.

### 1. RMSD-based dataset splitting

Construct a structurally diverse pool of 100 conformations and partition it into training, validation, and held-out test sets containing 70, 10, and 20 structures, respectively.

```bash
python make_rmsd_splits.py \
    --pdb_dir conformers_all \
    --output_dir outputs/splits_rmsd \
    --pool_size 100 \
    --n_train 70 \
    --n_test 20 \
    --n_val 10 \
    --crystal_name crystal.pdb \
    --designed_chain A \
    --align_chain B \
    --min_rmsd 1.0 \
    --align_atoms ca \
    --rmsd_atoms backbone \
    --seed 7
```

Conformer selection is based on the backbone RMSD of the designed chain following structural alignment on the protein target chain.

### 2. Construction of nested training subsets

Generate nested training subsets containing 6, 12, 24, 48, and 70 structures, while retaining the same validation and test sets across all subsets.

```bash
python build_rmsd_subsets.py \
    --pdb_dir conformers_all \
    --split_dir outputs/splits_rmsd \
    --output_dir outputs/data_rmsd_subsets \
    --subset_sizes 6 12 24 48 70 \
    --designed_chains A \
    --fixed_chains B \
    --seed 7 \
    --nested
```

The resulting datasets are saved in `outputs/data_rmsd_subsets`.

### 3. LoRA-based fine-tuning

Adapt the pre-trained ProteinMPNN model independently using each training subset. The original model weights remain frozen during fine-tuning.

```bash
python launch_lora_finetuning.py \
    --subsets_root outputs/data_rmsd_subsets \
    --output_root outputs/lora_runs \
    --checkpoint vanilla_model_weights/v_48_020.pt \
    --finetune_script finetune_proteinmpnn_lora.py \
    --subset_names train6 train12 train24 train48 train70 \
    --epochs 3 \
    --batch_size 1 \
    --lr 1e-3 \
    --max_length 1000 \
    --backbone_noise 0.0 \
    --lora_r 8 \
    --lora_alpha 16 \
    --lora_dropout 0.05
```

The extent of system-specific adaptation can be controlled through the training subset size and the maximum number of fine-tuning epochs.

The resulting model checkpoints are saved in `outputs/lora_runs`.

### 4. Inference and sequence generation

Perform sequence generation using the adapted models on held-out conformations that were not used for model adaptation or checkpoint selection.

```bash
python launch_inference.py \
    --base_checkpoint vanilla_model_weights/v_48_020.pt \
    --test_jsonl outputs/data_rmsd_subsets/train70/test.jsonl \
    --test_chain_id_jsonl outputs/data_rmsd_subsets/train70/test_chain_id.jsonl \
    --finetuned_checkpoints \
        outputs/lora_runs/train6_lora_r8/best_checkpoint.pt \
        outputs/lora_runs/train12_lora_r8/best_checkpoint.pt \
        outputs/lora_runs/train24_lora_r8/best_checkpoint.pt \
        outputs/lora_runs/train48_lora_r8/best_checkpoint.pt \
        outputs/lora_runs/train70_lora_r8/best_checkpoint.pt \
    --finetuned_labels train6 train12 train24 train48 train70 \
    --output_root outputs/generation_runs \
    --num_seq_per_target 1 \
    --sampling_temp 0.1 \
    --batch_size 1 \
    --seed 7
```

By default in this example, one sequence is generated per held-out conformer for each adapted model.

The generated sequences are saved in the following directories:

```text
outputs/generation_runs/
├── train6_test/
├── train12_test/
├── train24_test/
├── train48_test/
└── train70_test/
```

## Data availability

The FRODAN-generated conformational ensembles used in the EnIF
study are publicly available through [Zenodo](https://doi.org/10.5281/zenodo.24801182).

These ensembles can be used as input to the workflow described below.

## Acknowledgments

EnIF builds upon the original [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) implementation.

# License

This package is distributed under the MIT License.
