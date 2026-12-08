"""Rented-GPU (RunPod) fine-tune: bf16 LoRA, exact resume, in-training dev-mini F1, dev500 report.

Modules: ``config`` (hyperparameters), ``prepare`` (rows, images, model files), ``train``, ``generate``
(batched greedy answers), ``score`` (official scorer, run in the scorer venv), ``upload`` (HF Hub).
Operating manual: ``runpod/README.md``.
"""
