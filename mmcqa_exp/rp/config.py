"""Hyperparameters of the RunPod fine-tune. Standard library only (the scorer venv imports it too).

Why these values (evidence in research/05_finetuning_recipe_and_scale.md and research/10_experiments_log.md):
- Prompt ``p_new``, 448x448 pixel cap, 96 new tokens, greedy: identical to S2, so the only changes against
  S2 are the ones listed here and the comparison stays clean.
- One full epoch (S2 saw 0.35 and its eval loss was still falling): the main expected gain.
- LoRA on every linear layer of the language model (vision tower frozen, as S2 and the ImageEval teams did).
  "LoRA Without Regret": with all-layer LoRA, LoRA matches full fine-tuning on a dataset this size
  (40k examples, about 1M answer tokens), and the open knobs are rank and learning rate.
- Rank 64 (Beyond MCQ, the organisers' group, used r64): more capacity than S2's r16 at almost no cost.
  alpha stays 32 and lr 2e-4, the measured S2 optimum (2e-4 beat 1e-4). With alpha fixed the LoRA update
  scale is alpha/r, which keeps the best learning rate roughly independent of rank ("LoRA Without Regret"),
  so S2's learning rate carries over.
- Effective batch 16 as in S2 (LoRA tolerates large batches worse than full fine-tuning).
- bf16 base model instead of NF4: faster on A100/H100 and no quantisation error. Inference must also use
  the bf16 (or fp16) base, never NF4, with these adapters.
- Checkpoints are selected by official F1 on a dev-mini slice (dev rows 500-599), not by eval loss, and the
  final number is reported on dev500 (rows 0-499, the set every earlier system was scored on).
"""

import hashlib
import json
from dataclasses import asdict, dataclass, fields, replace

TRAIN_KEYS = ("four_bit", "lora_r", "lora_alpha", "lora_dropout", "lr", "warmup_ratio", "weight_decay",
              "max_grad_norm", "epochs", "effective_batch", "seed", "train_rows_per_track", "max_steps", "tracks",
              "init_adapter", "extra_train")


@dataclass(frozen=True)
class RunConfig:
    name: str = "E4_r64_1ep"
    tracks: tuple = ("en", "msa", "arz", "ajp")
    # model
    four_bit: bool = False
    # LoRA on all linear layers of the language model (>= 64 wide; vision, embeddings, lm_head excluded)
    lora_r: int = 64
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    # optimisation (AdamW, cosine schedule with linear warmup, decays to 0 at the end of the run)
    lr: float = 2e-4
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    epochs: float = 1.0
    effective_batch: int = 16
    micro_batch: int = 0              # 0 = probe the largest micro-batch that fits
    seed: int = 2027
    # data
    train_rows_per_track: int = 0     # 0 = all 10,000 per track
    max_steps: int = 0                # 0 = set by epochs (smoke runs set it)
    init_adapter: str = ""            # continue from this LoRA adapter folder (e.g. E4's checkpoints/step_02500); "" = fresh
    extra_train: str = ""             # JSONL of extra rows {id,track,image(relative to --media),question,answer}, appended after the
                                      # first train_rows_per_track rows of each track
    # evaluation during training
    eval_loss_every: int = 250        # eval loss on dev rows 900-949, per track
    eval_loss_rows: tuple = (900, 950)
    devmini_every: int = 500          # adapter checkpoint + greedy answers on dev rows 500-599, scored on CPU
    devmini_rows: tuple = (500, 600)
    gen_batch: int = 32
    max_new_tokens: int = 96
    # safety and cost
    save_state_every: int = 250       # resume point (adapter + optimizer + scheduler + RNG)
    max_train_hours: float = 6.0      # refuse to start if the measured speed projects a longer run
    num_workers: int = 8

    def train_hash(self) -> str:
        """Hash of every value that changes the trained weights; a resume with a different hash is refused."""
        blob = json.dumps({k: getattr(self, k) for k in TRAIN_KEYS}, sort_keys=True, default=list)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    def as_dict(self) -> dict:
        return asdict(self)


SMOKE = RunConfig(name="SMOKE", train_rows_per_track=48, max_steps=12, effective_batch=4, eval_loss_every=6,
                  eval_loss_rows=(900, 904), devmini_every=6, devmini_rows=(500, 504), save_state_every=6,
                  gen_batch=8, max_train_hours=1.0)


def _parse(value: str, like):
    if isinstance(like, bool):
        if value.lower() in ("1", "true", "yes"):
            return True
        if value.lower() in ("0", "false", "no"):
            return False
        raise ValueError(f"not a boolean: {value}")
    if isinstance(like, tuple):
        parts = [p for p in value.replace(",", " ").split() if p]
        return tuple(type(like[0])(p) if like else p for p in parts)
    return type(like)(value)


def with_overrides(cfg: RunConfig, pairs) -> RunConfig:
    """Apply ``key=value`` strings (from ``--set``)."""
    names = {f.name for f in fields(cfg)}
    changes = {}
    for pair in pairs or ():
        key, _, value = pair.partition("=")
        key = key.strip()
        if key not in names:
            raise SystemExit(f"Unknown config key {key!r}. Known: {sorted(names)}")
        changes[key] = _parse(value.strip(), getattr(cfg, key))
    return replace(cfg, **changes)
