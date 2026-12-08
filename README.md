# MMCultureQA · NLP course project

We worked on [SemEval 2027 Task 6, Task 2](https://mmcultureqa-semeval27.github.io/tasks/). Given a photo and a written question, the model produces a short answer in the question’s language. Our main experiments cover English, Modern Standard Arabic, Egyptian Arabic, and Levantine Arabic.

This course demo repository contains selected experiment drivers and the shared code they use. The [coding demo and file guide](DEMO_GUIDE.md) gives the opening walkthrough and explains each file.

## Run the classroom demo

From this directory with Python 3.10 or later:

    python3 demo.py --output outputs/demo_prediction.jsonl

This prints the actual E4 prompt and one saved answer, runs candidate selection on saved pairwise similarities, and writes an `id, answer` JSONL row. No packages, GPU, or network are needed for the replay. The fixture includes one English development item from [QCRI/MMCQA-SemEval27](https://huggingface.co/datasets/QCRI/MMCQA-SemEval27) and our outputs for that item. Use the dataset under its stated terms. See the guide for live official scoring.

## Main result

| System | Four-track dev500 macro BERTScore F1 |
| --- | ---: |
| Organizers’ Qwen2.5-Omni-3B baseline | 0.6868 |
| Qwen3.5-4B zero-shot | 0.7290 |
| S2 · QLoRA | 0.7901 |
| E4 · bf16 LoRA | 0.7986 |

Dev500 is the first 500 development rows per track. E4 was selected on a separate dev slice and gained 0.0085 over S2 (paired 95% CI 0.0063–0.0108). On matched fp16 runs, beam-4 improved the Arabic tracks and 18-candidate minimum Bayes risk (MBR) selection improved English by 0.0066. These decoding deltas are local dev500 results.

## Experiment folders

| Folder | Purpose |
| --- | --- |
| [baseline](experiments/baseline/) | Official reproduction and zero-shot model screen |
| [finetuning](experiments/finetuning/) | S1/S2 QLoRA launcher and E4 workflow |
| [prompt_retrieval](experiments/prompt_retrieval/) | Prompt variants and train-neighbour examples |
| [knowledge_hints](experiments/knowledge_hints/) | Oracle entity hints, Wikipedia cards, and coverage |
| [translation](experiments/translation/) | Direct answering versus an independent-track English pivot |
| [cultural_models](experiments/cultural_models/) | Adapted CulturalPangea and Fanar comparisons |
| [decoding](experiments/decoding/) | Greedy, beam, sampling, and MBR |
| [continued_training](experiments/continued_training/) | Gold-only and self-distilled controls |
| [synthetic_data](experiments/synthetic_data/) | Commons sourcing, QA generation, filtering, and training |

The experiment scripts capture the research workflows. Full reruns need the appropriate GPU environment, published model weights, dataset media, and in some cases the separately saved E4 adapter or experiment inputs. Check each workflow’s prerequisites in the guide. Model weights, bulk datasets, caches, and credentials are kept separately.

## Sources

This project uses the organizers’ [starter kit and evaluation code](https://github.com/mmcultureqa-semeval27/mmcultureqa) and the [OASIS benchmark paper](https://arxiv.org/abs/2510.06371).
