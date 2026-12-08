"""Step-2 arms on the two Kaggle T4s in parallel (English only; plan 15/17). One arm per GPU, fp16 + loss scaling, from the E4 adapter.
  ARMS = list of {name, rows (gold rows kept, 0=all 10k), extra (jsonl in the arms dataset or ''), steps, lr}
Fallbacks / continuation (nothing is wasted):
  * trainer saves a resume point every 100 steps and on SIGTERM; this script sends SIGTERM to the trainers after WALL_H hours;
  * a continuation kernel lists THIS kernel under kernel_sources: state (runs/<arm>/state) found under /kaggle/input is copied back and training resumes;
  * finished arms (train_done.json) are skipped, dev500 generation is idempotent;
  * if one GPU process crashes, the other continues; the crash is logged and the arm resumes in the next version.
Outputs: /kaggle/working/runs/<arm>/{state,logs,metrics,predictions,submission,adapter_final}. checkpoints/ is deleted at the end."""
import glob, json, os, shutil, signal, subprocess, sys, time


def run(arms, *, commons_images=False, smoke=False):
    T0 = time.time()
    WALL_H = 0.2 if smoke else 10.2
    STEP_CAP = 6 if smoke else 0
    CODE = "/kaggle/working/code"
    hits = glob.glob("/kaggle/input/**/mmcqa_exp/__init__.py", recursive=True); assert hits, "code dataset missing"
    shutil.copytree(os.path.dirname(os.path.dirname(hits[0])), CODE, dirs_exist_ok=True)
    E4 = os.path.dirname(glob.glob("/kaggle/input/**/adapter_model.safetensors", recursive=True)[0])
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    subprocess.run(pip + ["transformers==5.16.1", "peft>=0.17,<1", "accelerate>=1.2", "torchvision", "datasets>=3.0", "flash-linear-attention==0.6.0", "fla-core==0.6.0"], check=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"])
    env = dict(os.environ, PYTHONPATH=CODE, PYTHONUNBUFFERED="1", MMCQA_ALLOW_FP16="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               TOKENIZERS_PARALLELISM="false")
    D = "/kaggle/temp/data"; M = f"{D}/media"
    subprocess.run([sys.executable, "-m", "mmcqa_exp.rp.prepare", "--data-dir", D, "--media", M, "--skip-models"], cwd=CODE, env=env, check=True)
    print(f"prepared {(time.time()-T0)/60:.1f} min", flush=True)
    RUNS = "/kaggle/working/runs"; os.makedirs(RUNS, exist_ok=True)
    for a in arms:                                    # continuation: bring back resume state / finished markers from the previous kernel
        for prev in glob.glob(f"/kaggle/input/**/runs/{a['name']}", recursive=True):
            if not os.path.exists(f"{RUNS}/{a['name']}"):
                shutil.copytree(prev, f"{RUNS}/{a['name']}"); print("restored", prev, flush=True)
                for junk in ("train_failed.json", "train_aborted.json"):
                    if os.path.exists(f"{RUNS}/{a['name']}/{junk}"):
                        os.remove(f"{RUNS}/{a['name']}/{junk}")
    EXTRA_DIR = "/kaggle/working/extra"
    os.makedirs(EXTRA_DIR, exist_ok=True)
    image_paths = {
        os.path.basename(p)[:-4]: p
        for p in glob.glob("/kaggle/input/**/synth_src/images/*.jpg", recursive=True)
    } if commons_images else {}
    for arm in arms:
        name = arm["extra"]
        if not name:
            continue
        inputs = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
        if not inputs:
            raise FileNotFoundError(f"Attach {name} as Kaggle input.")
        target = os.path.join(EXTRA_DIR, name)
        if not commons_images:
            shutil.copyfile(inputs[0], target)
            continue
        with open(inputs[0]) as source, open(target, "w") as destination:
            for line in source:
                row = json.loads(line)
                row["image"] = image_paths[row["image"]]
                destination.write(json.dumps(row, ensure_ascii=False) + "\n")


    def arm_cmd(a):
        run = f"{RUNS}/{a['name']}"
        sets = ["--set", "tracks=en", "--set", f"init_adapter={E4}", "--set", f"train_rows_per_track={a['rows']}",
                "--set", f"max_steps={STEP_CAP or a['steps']}", "--set", f"lr={a['lr']}", "--set", "devmini_every=100000",
                "--set", "eval_loss_every=200", "--set", "save_state_every=100", "--set", "max_train_hours=1000"]
        if a["extra"]:
            sets += ["--set", f"extra_train={EXTRA_DIR}/{a['extra']}"]
        train = [sys.executable, "-m", "mmcqa_exp.rp.train", "--run-dir", run, "--data-dir", D, "--media", M, "--time-limit-hours", "1000"] + sets
        steps = STEP_CAP or a["steps"]
        gen = [sys.executable, "-m", "mmcqa_exp.rp.generate", "--run-dir", run, "--adapter", f"{run}/checkpoints/step_{steps:05d}",
               "--system", f"arm_{a['name']}", "--split", "dev", "--rows", "8" if smoke else "500", "--data-dir", D, "--media", M, "--tracks", "en", "--batch", "16"]
        return run, train, gen


    procs = {}
    for a in arms:
        run, train, gen = arm_cmd(a)
        os.makedirs(f"{run}/logs", exist_ok=True)
        if os.path.exists(f"{run}/train_done.json"):
            script = " ".join(gen)                     # already trained in an earlier version: only (re)generate if needed
        else:
            script = " ".join(train) + f" >> {run}/logs/train.log 2>&1; if [ -f {run}/train_done.json ]; then " + " ".join(gen) + f" >> {run}/logs/generate.log 2>&1; fi"
        procs[a["name"]] = subprocess.Popen(["bash", "-c", script], cwd=CODE, env={**env, "CUDA_VISIBLE_DEVICES": str(a["gpu"])}, preexec_fn=os.setsid)
        print("started", a["name"], "gpu", a["gpu"], flush=True)

    last = 0
    while any(p.poll() is None for p in procs.values()):
        time.sleep(30)
        if time.time() - last > (60 if smoke else 600):
            last = time.time()
            for a in arms:
                lg = f"{RUNS}/{a['name']}/logs/train.log"
                lines = open(lg).read().splitlines() if os.path.exists(lg) else []
                print(f"[{(time.time()-T0)/3600:.2f} h] {a['name']}: {(lines[-1] if lines else '(no log yet)')[-160:]}", flush=True)
        if time.time() - T0 > WALL_H * 3600:
            print("wall limit: SIGTERM to trainers (they save a resume point)", flush=True)
            for a in arms:                              # signal ONLY the trainer python (not its dataloader workers) so it saves a resume point
                subprocess.run(["pkill", "-TERM", "-f", f"mmcqa_exp.rp.train --run-dir {RUNS}/{a['name']}"])
            for p in procs.values():
                try:
                    p.wait(timeout=900)
                except subprocess.TimeoutExpired:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
            break
    for a in arms:
        run = f"{RUNS}/{a['name']}"
        done = os.path.exists(f"{run}/train_done.json")
        steps = STEP_CAP or a["steps"]
        if done:
            shutil.rmtree(f"{run}/adapter_final", ignore_errors=True)
            if os.path.exists(f"{run}/checkpoints/step_{steps:05d}"):
                shutil.copytree(f"{run}/checkpoints/step_{steps:05d}", f"{run}/adapter_final")
            shutil.rmtree(f"{run}/state", ignore_errors=True)       # no longer needed once finished
        shutil.rmtree(f"{run}/checkpoints", ignore_errors=True)
        print(a["name"], "FINISHED" if done else "NOT finished (continue with a new kernel version listing this kernel as source)", flush=True)
    print("DONE", round((time.time() - T0) / 3600, 2), "h", flush=True)
