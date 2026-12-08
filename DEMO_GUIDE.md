# Coding demo and file guide

## Opening walkthrough · about two minutes

Open this folder in your editor first. Keep the terminal at the repository root and preload the four tabs below.

1. **Dataset and prompt · 25 seconds.** Open [data.py](mmcqa_exp/data.py) at `load_rows`, then [prompts.py](mmcqa_exp/prompts.py) at `p_new`. Show that a record has an ID, image, and question. The prompt names the required language variety. Gold answers are training or evaluation targets.
2. **Training · 40 seconds.** Open [collate.py](mmcqa_exp/sft/collate.py) at `SFTCollator` and [config.py](mmcqa_exp/rp/config.py) at `RunConfig`. Point to the answer-only labels, rank 64 and batch 16. The same label logic is shared with S2 and Fanar. E4 updates the language-model adapters and freezes the vision tower.
3. **Inference and reuse · 25 seconds.** Open [generate.py](mmcqa_exp/rp/generate.py) at `generate_answers`. Show where it loads the image and prompt, attaches the adapter, decodes a short answer, and writes IDs and answers. Show the experiment folders in the sidebar. Translation and decoding reuse the same Qwen backend and prompt.
4. **Run the laptop demo · 30 seconds.** Open [demo.py](demo.py) and run `python3 demo.py`. It reads one stored GPU result, selects an answer live using the stored candidate-to-candidate similarities, and prints a submission-shaped record. A single record demonstrates the schema. A real submission needs the complete split.

Suggested transition for the talk. “That is the code path from the photo and question to an answer. The presentation explains why we kept the E4 backbone and changed decoding by language.”

## Five-minute implementation demo later in the talk

1. Read the lantern question and show the saved output identified by its stable ID.
2. Score the bf16 E4 answer against the dev reference with the official scorer. A prewarmed checkpoint and the project Mac’s environment make this quick.
3. Open [mbr.py](experiments/decoding/mbr.py). The loop averages each candidate’s similarity to the other candidates. The gold answer has no role in this selection. The saved first item selects greedy on a tie with beam. MBR’s gain was measured over 500 items.
4. Write the selected answer with `--output outputs/demo_prediction.jsonl` and inspect the row. Generation was done earlier. Scoring and selection are the live parts.

On the project Mac, with the existing scorer environment and model cache:

    MMCQA_DEMO_MODEL=$("$HOME/mmcqa-local-score/venv/bin/python" -c 'import json; from pathlib import Path; print(json.loads((Path.home() / "mmcqa-local-score/data/paths.json").read_text())["mmbert"])')
    "$HOME/mmcqa-local-score/venv/bin/python" demo.py \
      --official "$HOME/mmcqa-local-score/mmcultureqa" \
      --model-dir "$MMCQA_DEMO_MODEL" \
      --output outputs/demo_prediction.jsonl

Expected one-item BERTScore F1 is **0.9131**. The scoring input is the saved bf16 answer. Candidate selection uses a separate fp16 candidate pool. On another machine, create a Python 3.11 venv, install [requirements/scorer.txt](requirements/scorer.txt), clone the organizers’ kit at the commit in [settings.py](mmcqa_exp/settings.py), and point `--official` to the checkout. The scorer loads mmBERT when no `--model-dir` is supplied. Rehearse before presenting so the checkpoint is cached. The ordinary replay command works offline.

## Shared implementation

### Data, prompts, and inference

| File | Responsibility |
| --- | --- |
| [settings.py](mmcqa_exp/settings.py) | Dataset and model revisions, track names, pixel limits, and decoding defaults. |
| [data.py](mmcqa_exp/data.py) | Fetches pinned rows and media, checks shared IDs, and obtains the organizer kit. |
| [prompts.py](mmcqa_exp/prompts.py) | Reference-style prompt used by the tuned Qwen runs and related experiments. |
| [postprocess.py](mmcqa_exp/postprocess.py) | Cleans model output and handles empty answers. |
| [util.py](mmcqa_exp/util.py) | JSONL I/O, metadata, timing, and disk-space helpers. |
| [jobs.py](mmcqa_exp/jobs.py) | Structures generation jobs and their paths. |
| [launcher.py](mmcqa_exp/launcher.py) | Starts per-GPU workers and monitors progress. |
| [worker.py](mmcqa_exp/worker.py) | Loads a backend and executes a generation shard. |
| [merge.py](mmcqa_exp/merge.py) | Collects worker results and emits per-system outputs. |
| [backends/\_\_init\_\_.py](mmcqa_exp/backends/__init__.py) | Resolves a backend name to its loader. |
| [backends/qwen.py](mmcqa_exp/backends/qwen.py) | Qwen processor, model, adapter loading, and generation. |
| [backends/pangea.py](mmcqa_exp/backends/pangea.py) | Pangea’s LLaVA-NeXT image and chat pipeline. |
| [backends/fake.py](mmcqa_exp/backends/fake.py) | CPU stand-in for exercising job plumbing. |
| [experiments/common.py](experiments/common.py) | Shared experiment arguments, data setup, adapter staging, and result writing. Optional artifact inputs go under `inputs/` or in an attached Kaggle dataset. |

### Training and scoring

| File | Responsibility |
| --- | --- |
| [rp/config.py](mmcqa_exp/rp/config.py) | E4 hyperparameters, split boundaries, and config hash for resuming. |
| [rp/prepare.py](mmcqa_exp/rp/prepare.py) | Stages rows, images and model caches. |
| [rp/train.py](mmcqa_exp/rp/train.py) | E4 adapter training, masked loss, checkpoints, and resume logic. Later arms call this same trainer. |
| [rp/generate.py](mmcqa_exp/rp/generate.py) | Reloads the adapter, generates answers, and writes or format-checks prediction files. |
| [rp/score.py](mmcqa_exp/rp/score.py) | Calls the official scorer, selects checkpoints, and computes paired comparisons. |
| [sft/collate.py](mmcqa_exp/sft/collate.py) | Packs image and text inputs and masks everything before the answer in the labels. |
| [sft/configs.py](mmcqa_exp/sft/configs.py) | S1, S2, 9B, and smoke-run settings. |
| [sft/dataset.py](mmcqa_exp/sft/dataset.py) | Builds training examples from rows and resolves image paths. |
| [sft/train.py](mmcqa_exp/sft/train.py) | Early QLoRA training loop and utilities used by the pivot pilot. |
| [continue_on_kaggle.py](experiments/continue_on_kaggle.py) | Shared two-GPU launcher that resumes and generates from continuation arms. |
| Package `\_\_init\_\_.py` files | Mark the shared Python packages. |

## Experiment walkthrough

### Baseline and model screen

- [official.py](experiments/baseline/official.py) runs the organizers’ Qwen2.5-Omni-3B baseline on dev100 in a dedicated Kaggle GPU environment, using the organizer prompt and 64-token cap.
- [sweep.py](experiments/baseline/sweep.py) runs the initial model comparison. [config.py](experiments/baseline/config.py) selects the checkpoint and limits. [models.py](experiments/baseline/models.py) owns the model registry and compatibility adapters for that first comparison.
- [evaluate.py](experiments/baseline/evaluate.py) summarizes the initial pipeline’s local QA and visual-description runs. Its early metric configuration differs from the official mmBERT scorer in `mmcqa_exp/rp/score.py`.
- CulturalPangea led the original official zero-shot screen at 0.730 dev100 macro. Qwen 4B was the smaller adaptation candidate. The organizer baseline was 0.690 on that slice.

### Supervised fine-tuning

- [qlora.py](experiments/finetuning/qlora.py) runs S1 and S2 and launches generation for the resulting adapters. [README.md](experiments/finetuning/README.md) links the shared E4 trainer and gives an E4 smoke command. The short 9B comparison uses the same SFT trainer with the 9B settings.
- S2 reached 0.7901 macro. E4 reached 0.7986 after changing adapter rank, precision, and training duration together. The run measures the bundle of changes.
- Prepare rows and media with `python -m mmcqa_exp.rp.prepare`. On the scoring machine, use `mmcqa_exp.rp.score watch --once` to score dev-mini checkpoints, then `select` to choose one. Run `mmcqa_exp.rp.generate` with that adapter, then `mmcqa_exp.rp.score final` to score dev500. These commands expose paths and options in their `--help` output.

### Prompt variants and retrieved train examples

- [prompt_style.py](experiments/prompt_retrieval/prompt_style.py) compares word-count, persona, and variety instructions.
- [base_retrieval.py](experiments/prompt_retrieval/base_retrieval.py) uses random and nearest train questions/images as examples. [tuned_retrieval.py](experiments/prompt_retrieval/tuned_retrieval.py) repeats the comparison with the S2 adapter.
- [index.py](experiments/prompt_retrieval/index.py) builds multilingual text and image embeddings plus similarity ranking. [templates.py](experiments/prompt_retrieval/templates.py) formats experiment prompts.
- Retrieved examples gained 0.027 on the base model and lost 0.011 on S2. The training demos and retrieval drivers share the same loader and job runner.

### Cultural knowledge hints

- [oracle_hint.py](experiments/knowledge_hints/oracle_hint.py) pairs each English item with no hint, a correct entity, and a wrong entity. This needs a local or Kaggle input called `r0_hints_en150.jsonl` with `id, entity` fields and the E4 adapter.
- [build_cards.py](experiments/knowledge_hints/build_cards.py) queries Wikidata and English Wikipedia to build the offline cards. [eval_coverage.py](experiments/knowledge_hints/eval_coverage.py) measures card-title coverage and SigLIP retrieval using dev images. Pass `--media` and `--hints` to that command.
- Correct hints gained 0.012 and incorrect hints lost 0.007. Card-title coverage was 14% on English dev500. The tested retriever was too unreliable for inference.

### Translation

- [pivot.py](experiments/translation/pivot.py) compares the direct answer with translation to English, image-conditioned answering, and translation back. `--exp 1` is the MENA comparison and accepts either NLLB size through `--mt-model`. It needs an E4 adapter mounted as Kaggle input. `--exp 2` is the exploratory Hindi/Urdu branch and needs the corresponding teacher data.
- [mt.py](experiments/translation/mt.py) loads and trains NLLB, translates in both directions, and measures chrF. The fine-tuned 1.3B pivot gained 0.014 on 100 MSA items. The change was smaller and uncertain on the two dialects.

### Cultural backbones

- [pangea.py](experiments/cultural_models/pangea.py) trains CulturalPangea on English and MSA. It needs the LLaVA-NeXT package and the separate Pangea dependencies.
- [fanar.py](experiments/cultural_models/fanar.py) uses the common collator for Fanar. Generation defaults to batch size 1 because larger batches corrupted its answers in our setup.
- Both tuned backbones trailed E4 on their matched dev500 tracks. The comparison used each backbone’s own vision stack and track coverage.

### Decoding

- [generate_pool.py](experiments/decoding/generate_pool.py) generates E4 greedy, beam-4 and sampled answers through the shared runner. The flags choose tracks, pool types and split. Attach the E4 adapter before generating.
- [mbr.py](experiments/decoding/mbr.py) is the mean-agreement selector used by the classroom demo. Its rule matches the original selection script. The notebook-scale pairwise encoding runs separately.
- Beam-4 improved all three Arabic varieties on matched fp16 dev500 runs. On English, MBR with 18 E4 candidates scored 0.8641 versus 0.8575 greedy. The overnight experiment with 26 E4 candidates plus four continuation-arm candidates gained 0.0094 over greedy on dev500. A separate 22-candidate devtest file was prepared, with no recorded leaderboard score.

### Continued training

- [build_raft.py](experiments/continued_training/build_raft.py) uses English train candidates from the decoding driver. It keeps sampled answers that outperform greedy against gold by a margin. Supply the prediction directory with `--pool` and a model snapshot with `--mmbert`.
- [train_arms.py](experiments/continued_training/train_arms.py) defines the gold-only and self-distilled arms. It calls the same launcher as the synthetic-data experiment.
- Neither cleared the adoption gate. The gold-only run gained 0.0015 and the self-distilled run 0.0002, with paired intervals spanning zero.

### Synthetic data

- [source_commons.py](experiments/synthetic_data/source_commons.py) uses country and topic searches for Commons photos and filters near duplicates.
- [generate_qa.py](experiments/synthetic_data/generate_qa.py) applies an OASIS-inspired prompt through an open-weight teacher. It expects a Kaggle input with Commons images and metadata and the `OPENROUTER_API_KEY` environment variable. This is a paid offline data-generation step.
- [filter_qa.py](experiments/synthetic_data/filter_qa.py) parses teacher output and filters photos and QA by suitability, length, hedging, and question duplicates.
- [train_arms.py](experiments/synthetic_data/train_arms.py) defines the two synthetic continuations. It expects staged `s_mix.jsonl`, `s_big.jsonl`, source images, a code bundle, and the starting E4 adapter on Kaggle.
- [score_arms.py](experiments/synthetic_data/score_arms.py) compares paired English dev outputs using saved predictions, treating the original E4 greedy run as the control.
- The pipeline retained 17,012 QA pairs on 10,042 photos. On December 8, S_mix scored 0.8593 and S_big scored 0.8597 versus 0.8575 greedy E4. Both confidence intervals included zero. Neither replaced E4.

## Remaining files

| File | Responsibility |
| --- | --- |
| [README.md](README.md) | Project entry point, main score table, and links to experiments. |
| [DEMO_GUIDE.md](DEMO_GUIDE.md) | Walkthrough, commands, and file reference. |
| [demo.py](demo.py) | Laptop entry point for the prompt, saved answer, optional official score, live selection, and JSONL row. |
| [demo_data/lantern.json](demo_data/lantern.json) | One attributed English dev example, real E4 answers, and cached BERTScore similarities. |
| [requirements/qwen.txt](requirements/qwen.txt) | Main CUDA Qwen training environment dependencies. |
| [requirements/pangea.txt](requirements/pangea.txt) | Separate Pangea dependency pins. |
| [requirements/scorer.txt](requirements/scorer.txt) | Official scorer environment dependencies. |
| [.gitignore](.gitignore) | Keeps local environments and large artifacts outside Git. |
