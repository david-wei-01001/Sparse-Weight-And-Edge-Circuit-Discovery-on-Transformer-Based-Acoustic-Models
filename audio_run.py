"""
run.py — minimal, commented quickstart for DiscoGP
---
This tiny script shows the **whole workflow** without any CLI plumbing:
1) set pruning hyperparameters,
2) pick a task (PARArel / IOI / BLiMP),
3) choose a base model,
4) load everything,
5) evaluate → prune → evaluate.

Tips
---
- **Swap models:** change `model_cfg = Config.from_tl(...)` below.
  Works with (examples):
    - "gpt2"  --- classic small baseline
    - "Qwen/Qwen3-0.6B"
    - "Qwen/Qwen3-1.7B"
    - "meta-llama/Llama-3.2-1B-Instruct"
- **Change the task:** uncomment the task block you want (PARArel / IOI / BLiMP)
  and fill the few obvious knobs (e.g., PARArel JSON path, IOI size, BLiMP paradigm).
- **Dtype:** bfloat16 is a good default on recent GPUs; change if needed.
- **Data splits:** we split into train / (dev+test) and then into dev / test.

That's it — keep it simple and tinker via comments.
"""

from pprint import pprint
import gc

import torch
from disco_gp import DiscoGPAudioEncoder, Config, set_seed
import huggingface_hub, datasets
import argparse



if __name__ == "__main__":
    # import time
    # from datetime import datetime

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task",
        type=str,
        default="my job",
        help="process job",
    )
    parser.add_argument(
        "--in_dim",
        type=int,
        default=768,
        help="In dimension of trainable head, also the dimension of the foundation model. Default to 768",
    )
    parser.add_argument(
        "--out_dim",
        type=int,
        default=1,
        help="Out dimension of trainable head, default to 1: binary tasks",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch Size used",
    )
    parser.add_argument(
        "--num_data",
        type=int,
        default=None,
        help="Number of data points used",
    )
    parser.add_argument(
        "--epoch",
        type=int,
        default=None,
        help="Number of data points used",
    )
    args = parser.parse_args()
    from setproctitle import setproctitle
    learning_rate = 0.08
    # lambda_s_init = 100.0
    lambda_s_init = 100.0
    e_lr = 0.01
    e_lambda_init = 0.01
    # head_type = "nullspace"
    # name_string = f"discoGP_trained_{head_type}_{args.task}"
    # name_string = f"discoGP_{head_type}_{args.task}"
    # name_string = f"w2v2_RandomHead_init_{lambda_s_init}_{args.task}"
    # name_string = f"discoGP_RandomHead_init_{lambda_s_init}_{args.task}"
    # name_string = f"discoGP_init_{lambda_s_init}_{args.task}"
    name_string = f"hubert_init_{lambda_s_init}_{args.task}"
    # name_string = f"hubert_RandomHead_init_{lambda_s_init}_{args.task}"
    
    
    # name_string = f"w2v2_init_{lambda_s_init}_{args.task}"
    # name_string = f"finetune_disco_{lambda_s_init}_{args.task}"
    # name_string = f"hubert_lr_{learning_rate}_init_{lambda_s_init}_{args.task}"


    # name_string = f"random_hubert_{args.task}"
    # name_string = f"random_w2v2_{args.task}"
    # name_string = f"new_hubert_init_{lambda_s_init}_{args.task}"
    setproctitle(name_string)
    # setproctitle(f"discoGP_w2v2_{args.task}")

    # -------------------------
    # Start timing
    # -------------------------
    # _start_perf = time.perf_counter()           # high-resolution timer for elapsed time
    # _start_dt = datetime.now()                  # wall-clock start time
    # print(f"[Timing] Start time: {_start_dt.isoformat(sep=' ', timespec='seconds')}")


    # Reproducibility
    set_seed(42)


    # ---------------------------------------------------------------
    # 0) Weight and Bias initialization (optional)
    # ---------------------------------------------------------------
    wandb_cfg = Config(
        use_wandb=False,
        wandb_project_name="DiscoGP", # Set to your project name if using W&B
        wandb_entity='WANDB_ENTITY',  # set to your username or team name if using W&B
    )

    # ---------------------------------------------------------------
    # 1) Pruning hyperparameters
    # ---------------------------------------------------------------
    weight_hparams = Config(
        use_weight_masks=True,
        gs_temp_weight=0.01,
        logits_w_init=1.0,
        lr=learning_rate,
        lambda_sparse_init=lambda_s_init,
        lambda_complete_init=1.0,
        min_times_lambda_sparse=1,
        max_times_lambda_sparse=1000.0,
        train_epochs=200,
        n_epoch_warmup_lambda_sparse=500,
        n_epoch_cooldown_lambda_sparse=1,
    )

    edge_hparams = Config(
        use_edge_masks=True,
        gs_temp_edge=1.0,
        logits_e_init=1.0,
        lr=e_lr,
        lambda_sparse_init=0.5,
        # lambda_sparse_init=100.0,
        lambda_complete_init=0.0,
        min_times_lambda_sparse=e_lambda_init,
        max_times_lambda_sparse=100.0,
        train_epochs=20,
        n_epoch_warmup_lambda_sparse=50,
        n_epoch_cooldown_lambda_sparse=20,
    )

    # ---------------------------------------------------------------
    # 2) Pick a task (choose ONE block)
    #    PARArel (relational probing), IOI, or BLiMP minimal pairs.
    # ---------------------------------------------------------------
    # --- PARArel (default) ---
    # task_cfg = Config(
    #     task_type="pararel",
    #     pararel_rel_ids="P36",                    # space-separated (e.g., "P36 P1376")
    #     pararel_data_path="./data/pararel_data_all.json",
    #     batch_size=64,
    #     ds_split_ratios=(0.8, 0.1, 0.1),
    # )

    # --- IOI (Indirect Object Identification) ---
    # task_cfg = Config(
    #     task_type="ioi",
    #     n_ioi_data=1000,
    #     batch_size=64,
    #     ds_split_ratios=(0.8, 0.1, 0.1),
    # )

    # --- BLiMP (choose a paradigm) ---
    # task_cfg = Config(
    #     task_type="blimp",
    #     paradigm="anaphor_number_agreement",     # e.g., "anaphor_gender_agreement", etc.
    #     batch_size=64,
    #     ds_split_ratios=(0.8, 0.1, 0.1),
    # )

    task_cfg = Config(
        task_type=args.task,
        target_sr=16000,
        num_workers=2,
        num_data=args.num_data,
        batch_size=args.batch_size,
        in_dim=args.in_dim,
        out_dim =args.out_dim,
        ds_split_ratios=(0.8, 0.1, 0.1),
    )

    # ---------------------------------------------------------------
    # 3) Experiment meta (how often to print/eval/save)
    # ---------------------------------------------------------------
    exp_cfg = Config(
        evaluate_every=1,            # evaluate & print every N epochs
        save_every=10,                # if specified, save masks every N epochs
        k=2,
        # output_dir_path=f"./serial_hubert_outputs",
        # output_dir_path=f"./w2v2_outputs",
        # output_dir_path=f"./hubert_random",
        # output_dir_path=f"./w2v2_random",
        # output_dir_path=f"./hubert_outputs",
        # output_dir_path=f"./sblimp_w2v2_outputs",
        # output_dir_path=f"./quick_start",
        # output_dir_path=f"./hubert_results",
        # output_dir_path=f"./QK_edge_hubert_outputs",
        # output_dir_path=f"./QKV_full_hubert_outputs",
        # output_dir_path=f"./QKV+MLP_full_hubert_outputs",
        output_dir_path=f"./AAAA",
        exp_name=name_string,
    )

    # ---------------------------------------------------------------
    # 4) Choose a base model (swap this line to try others)
    #    Works with: "gpt2", "Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B",
    #    "meta-llama/Llama-3.2-1B", "meta-llama/Llama-3.2-1B-Instruct"
    # ---------------------------------------------------------------
    model_cfg = Config.from_tl("facebook/hubert-base-ls960", dtype=torch.bfloat16)
    # model_cfg = Config.from_tl("facebook/wav2vec2-base", dtype=torch.bfloat16)

    # model_cfg = Config.from_tl("Qwen/Qwen3-0.6B", dtype=torch.bfloat16)
    # model_cfg = Config.from_tl("Qwen/Qwen3-1.7B", dtype=torch.bfloat16)
    # model_cfg = Config.from_tl("meta-llama/Llama-3.2-1B", dtype=torch.bfloat16)
    # model_cfg = Config.from_tl("meta-llama/Llama-3.2-1B-Instruct", dtype=torch.bfloat16)

    # Merge everything into a single config the model understands.
    cfg = Config.from_configs(
        wandb=wandb_cfg,
        weight=weight_hparams,
        edge=edge_hparams,
        task=task_cfg,
        model=model_cfg,
        exp=exp_cfg,
        # attention_dir="causal"
    )
    # ---------------------------------------------------------------
    # 5) Load the model/tokenizer and task dataloaders
    # ---------------------------------------------------------------
    print("[Step] Loading model + data…")
    # head_folder = f"HuBERT_results/{head_type}_{args.task}_folder"
    # head_folder = f"./HuBERT_results/trained_nullspace_speaker_folder"
    # head_folder = f"w2v2_results/fulltrained_{args.task}_folder"

    # head_folder = f"hubert_results/finetuned_{args.task}_folder"
    # model = DiscoGPAudioEncoder.from_pretrained(cfg, head_path=f"{head_folder}/acc_head.pt", use_random=True, random_state_path=f"{head_folder}/acc_head.pt")
    

    head_folder = f"slt/hubert_results/fulltrained_{args.task}_folder"
    # head_folder = f"results/fulltrained_{args.task}_folder"
    model = DiscoGPAudioEncoder.from_pretrained(cfg, head_path=f"{head_folder}/acc_head.pt")
    # model = DiscoGPAudioEncoder.from_pretrained(cfg)

    # head_folder = f"discoGP_HuBERT_outputs/hubert_RandomHead_init_{lambda_s_init}_{args.task}"

    # head_folder = f"new_hubert_outputs/hubert_RandomHead_init_{lambda_s_init}_{args.task}"

    # model = DiscoGPAudioEncoder.from_pretrained(cfg, head_path=f"{head_folder}/rand_head.pt", use_random=True, random_state_path="./hubert_rand_state.pt")
    # model = DiscoGPAudioEncoder.from_pretrained(cfg, use_random=True, random_state_path="./hubert_rand_state.pt")

    # model = DiscoGPAudioEncoder.from_pretrained(cfg)
    # model = DiscoGPAudioEncoder.from_pretrained(cfg, use_random=True)


    # head_folder = f"sblimp_results/fulltrained_{args.task}_folder"
    # model = DiscoGPAudioEncoder.from_pretrained(cfg, head_path=f"{head_folder}/acc_head.pt")

    # head_folder = f"sblimp_w2v2_results/fulltrained_{args.task}_folder"
    # model = DiscoGPAudioEncoder.from_pretrained(cfg, f"{head_folder}/acc_head.pt")

    # mask_logits = torch.load(
    #     # f"hubert_outputs/hubert_init_{lambda_s_init}_{args.task}/weight_mask_w_epoch{args.epoch}.pt",
    #     f"QK_full_hubert_outputs/hubert_init_50.0_{args.task}/weight_mask_w_epoch189.pt",
        
    #     # f"discoGP_HuBERT_outputs/hubert_init_{lambda_s_init}_{args.task}/weight_mask_w_epoch499.pt",
    #     # "discoGP_HuBERT_outputs/discoGP_init_150.0_voicing/weight_mask_w_epoch499.pt",
    #     # "discoGP_HuBERT_outputs/discoGP_init_150.0_gender/weight_mask_w_epoch499.pt",
    #     # f"sblimp_hubert_outputs/hubert_init_{lambda_s_init}_{args.task}/weight_mask_w_epoch49.pt",
    #     # f"sblimp_hubert_outputs/hubert_RandomHead_init_{lambda_s_init}_{args.task}/weight_mask_w_epoch199.pt",
    #     # f"hubert_random/random_hubert_{args.task}/weight_mask_w_epoch199.pt",
    #     map_location="cpu"
    # )

    # model.load_pretrained_weight_mask(mask_logits)



    # ---------------------------------------------------------------
    # 6) Run experiment setup (cache original model outputs, wandb, etc.)
    # ---------------------------------------------------------------
    print("[Step] Setup the experiment…")
    model.setup_experiment()

    # ---------------------------------------------------------------
    # 7) Baseline evaluation (before any pruning)
    # ---------------------------------------------------------------
    print("[Step] Baseline evaluation:")
    # model.evaluate_and_report(epoch=0, mode="baseline")

    # ---------------------------------------------------------------
    # 8) Discover sheaves: prune weights and/or edges
    #    Internally, this optimizes mask logits for faithfulness/completeness
    #    with sparsity regularization.
    # ---------------------------------------------------------------
    # print("[Step] Pruning (weights + edges)…")
    model.search(modes='e')   # modes='we' by default; use 'w' or 'e' to restrict

    # ---------------------------------------------------------------
    # 9) Final evaluation (after pruning)
    # ---------------------------------------------------------------
    # print("[Step] Final evaluation:")
    model.evaluate_and_report(epoch="final", mode="pruned")

    # ---------------------------------------------------------------
    # 10) Teardown experiment (close wandb run, save final masks, etc
    # ---------------------------------------------------------------
    model.teardown_experiment()
    # print("\nDone. Swap models/tasks above to explore further!")
    print(f"\nDone. {name_string}")

    # _end_perf = time.perf_counter()
    # _end_dt = datetime.now()
    # _elapsed = _end_perf - _start_perf

    # def _format_seconds(seconds: float) -> str:
    #     seconds = int(seconds)
    #     hrs, rem = divmod(seconds, 3600)
    #     mins, secs = divmod(rem, 60)
    #     if hrs:
    #         return f"{hrs}h {mins}m {secs}s"
    #     if mins:
    #         return f"{mins}m {secs}s"
    #     return f"{secs}s"

    # print(f"\nDone. {name_string}")
    # print(f"[Timing] End time:   {_end_dt.isoformat(sep=' ', timespec='seconds')}")
    # print(f"[Timing] Elapsed:    {_elapsed:.2f} seconds ({_format_seconds(_elapsed)})")
