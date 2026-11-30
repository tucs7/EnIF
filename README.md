# EnIF

# Usage

To perform data split based on the RMSD run

```
  python make_rmsd_splits.py --pdb_dir conformers_all --output_dir outputs/splits_rmsd --pool_size 100 --n_train 70  --n_test 20 --n_val 10 --crystal_name crystal.pdb --designed_chain A --align_chain B --min_rmsd 1.0 --align_atoms ca --rmsd_atoms backbone --seed 7
```

To build RMSD based data subset run

```
  python build_rmsd_subsets.py --pdb_dir conformers_all --split_dir outputs/splits_rmsd --output_dir outputs/data_rmsd_subsets --subset_sizes 6 12 24 48 70 --designed_chains A --fixed_chains B --seed 7 --nested
```

LoRA-based fine-tuning

```
  python launch_lora_finetuning.py --subsets_root outputs/data_rmsd_subsets --output_root outputs/lora_runs --checkpoint vanilla_model_weights/v_48_020.pt --finetune_script finetune_proteinmpnn_lora.py --subset_names train6 train12 train24 train48 train70 --epochs 3 --batch_size 1 --lr 1e-3 --max_length 1000 --backbone_noise 0.0 --lora_r 8 --lora_alpha 16 --lora_dropout 0.05
```

Inference of fine-tuned model

```
  python launch_inference.py --base_checkpoint vanilla_model_weights/v_48_020.pt --test_jsonl outputs/data_rmsd_subsets/train70/test.jsonl --test_chain_id_jsonl outputs/data_rmsd_subsets/train70/test_chain_id.jsonl --finetuned_checkpoints outputs/lora_runs/train6_lora_r8/best_checkpoint.pt outputs/lora_runs/train12_lora_r8/best_checkpoint.pt outputs/lora_runs/train24_lora_r8/best_checkpoint.pt outputs/lora_runs/train48_lora_r8/best_checkpoint.pt outputs/lora_runs/train70_lora_r8/best_checkpoint.pt --finetuned_labels train6 train12 train24 train48 train70 --output_root outputs/generation_runs --num_seq_per_target 1 --sampling_temp 0.1 --batch_size 1 --seed 7
```
