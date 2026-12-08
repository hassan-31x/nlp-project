"""Run the official MMCultureQA Qwen2.5-Omni-3B baseline (unchanged prompt/settings)
on the first 100 dev rows of each Task 2 track, recording per-item latency.
Only change to the official code: add the module-level `import torch` the script is missing."""
import json, os, subprocess, sys, time, zipfile
from pathlib import Path

def sh(cmd):
    print("+", cmd, flush=True); subprocess.run(cmd, shell=True, check=True)

sh("pip install -q 'transformers>=4.52.0,<5' accelerate bitsandbytes qwen-omni-utils soundfile librosa")
sh("git clone -q https://github.com/mmcultureqa-semeval27/mmcultureqa.git /kaggle/working/mmcultureqa")
sh("cd /kaggle/working/mmcultureqa && git log -1 --format=%H > /kaggle/working/official_commit.txt")
sh("git -C /kaggle/working/mmcultureqa checkout -q 7ec66a47acb82195a288525560c4acb26cb8b7ba")
src = Path("/kaggle/working/mmcultureqa/baselines/baseline_qwen_omni.py")
src.write_text(src.read_text().replace("from pathlib import Path\n", "from pathlib import Path\n\nimport torch\n", 1))
sys.path.insert(0, str(src.parent))
import baseline_qwen_omni as B
from huggingface_hub import hf_hub_download

ROOT = Path("/kaggle/working/mmcqa"); ROOT.mkdir(exist_ok=True)
with zipfile.ZipFile(hf_hub_download(B.REPO, "archives/images_mena_dev.zip", repo_type="dataset")) as zf:
    zf.extractall(ROOT)
OUT = Path("/kaggle/working/baseline"); OUT.mkdir(exist_ok=True)
import torch, transformers
model, processor = B.build_model("Qwen/Qwen2.5-Omni-3B", True, 512 * 28 * 28)
meta = {"model": "Qwen/Qwen2.5-Omni-3B", "quantize": True, "max_new_tokens": 64, "max_pixels": 512 * 28 * 28,
        "limit": 100, "split": "dev", "torch": torch.__version__, "transformers": transformers.__version__,
        "gpu": torch.cuda.get_device_name(0), "system": B.SYSTEM, "instruction": B.INSTRUCTION}
(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
for track in ["en", "msa", "arz", "ajp"]:
    rows = B.load_rows("qa", track, "dev", 100)
    path = OUT / f"prediction_qa_{track}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for i, row in enumerate(rows, 1):
            t0 = time.time()
            try:
                ans = B.answer(model, processor, ROOT / row["image"], None, row["question"], track, 64)
            except Exception as exc:
                print("fail", row["id"][:12], type(exc).__name__, str(exc)[:200], flush=True); ans = ""
            fh.write(json.dumps({"id": row["id"], "answer": ans, "lang": track,
                                 "latency_seconds": round(time.time() - t0, 3)}, ensure_ascii=False) + "\n")
            fh.flush()
            if i % 20 == 0:
                print(track, i, flush=True)
print("done")
