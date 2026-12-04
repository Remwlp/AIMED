# AIMED

Core implementation of **Who Is Being Mocked? Specificity-Anchored On-Policy Distillation for Multimodal Sarcasm Target Recovery**. Given an image and caption, the student generates four fields in one greedy pass: `TARGET`, `AUDIENCE_READING`, `BITE`, and `CLUES`.

| Paper component | Implementation |
| --- | --- |
| Two-view reward (Eqs. 3–4) | `aimed/core.py` scores the explicit target and the explanation after removing the target field and masking candidate aliases. |
| Signed GRPO and advantage-weighted distillation (Eqs. 5–10) | `aimed/objectives.py` and `aimed/train_aimed.py` use the same group advantages for both losses. The teacher sees the gold target and the student's sampled token IDs. |
| Target trust region (Eqs. 11–18) | `aimed/train_aimed.py` caches the frozen reference distribution and applies the margin-dependent constraint to base-correct examples. |
| Role initialization and coverage | `aimed/train_sft.py` fits LoRA adapters before and after joint training. |

## Run the 4B recipe

Use Python 3.10+, a CUDA GPU, and a student and teacher with shared token IDs. The training script defaults to Qwen3-VL-4B-Instruct, Qwen3-VL-8B-Instruct, and the BGE base English scorer. Install dependencies and run the CPU checks from the repository root:

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Training requires external M2SaG images, split TSVs, and the role annotations and projections supplied with the paper supplement. Point the variables at the extracted directories:

```sh
export M2SAG_ROOT=/path/to/M2SaG
export AIMED_DATA=/path/to/supplement/data
bash scripts/train_aimed_4b.sh
```

The training split uses columns `pid`, `text`, and `target_of_sarcasm`. Images are named `<pid>.jpg` under `image/` or `images/`. Under `AIMED_DATA`, the recipe reads `annotations/m2sag_train_role_candidates.jsonl` and `projections/{role_initialization,stability,role_coverage}.jsonl`. The shell script contains the stage-specific hyperparameters.

## Inference

Given a trained adapter and `$M2SAG_ROOT/test.tsv` with `pid` and `text`:

```sh
export AIMED_ADAPTER=/path/to/stage3_role_coverage
bash scripts/infer_test.sh
```

Predictions are written to `outputs/test_predictions.jsonl`. This code-only release includes a generation-cache update and replays the original sampled token IDs for distillation. Forced-target scores average only the candidate tokens following the target-field prefix. The default recipe samples from the unmodified student distribution used in Eq. 6. Setting a different rollout temperature or top-p changes the behavior policy. Published scores refer to the paper's experiments.
