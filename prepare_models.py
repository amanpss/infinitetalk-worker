"""Download InfiniteTalk weights to a network volume (run once, on a Pod).

    python prepare_models.py --dir /workspace/models [--fp8] [--lora fusionx lightx2v] [--upload user/repo]

The Wan 14B DiT ships as fp32 shards (~65 GB). The pipeline casts it to bf16
anyway, so we merge the shards and the InfiniteTalk weights into one bf16 file
(~33 GB): half the disk, half the RAM and roughly half the cold-start load time.
Each step is skipped if its output already exists, so re-running is safe.
"""

import argparse
import gc
import os
import shutil
from pathlib import Path

import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors.torch import load_file, save_file

WAN = "Wan-AI/Wan2.1-I2V-14B-480P"
WAV2VEC = "TencentGameMate/chinese-wav2vec2-base"
INFINITETALK = "MeiGen-AI/InfiniteTalk"
MERGED = "infinitetalk_single_bf16.safetensors"
LORAS = {
    "fusionx": ("vrgamedevgirl84/Wan14BT2VFusioniX", "FusionX_LoRa/Wan2.1_I2V_14B_FusionX_LoRA.safetensors"),
    "lightx2v": ("Kijai/WanVideo_comfy", "Wan21_T2V_14B_lightx2v_cfg_step_distill_lora_rank32.safetensors"),
}


def fetch(repo, filename, dest_dir, **kw):
    path = hf_hub_download(repo, filename, local_dir=dest_dir, **kw)
    print(f"  {filename} ({os.path.getsize(path) / 1e9:.2f} GB)", flush=True)
    return path


def merge_dit(out_dir):
    out = out_dir / MERGED
    if out.exists():
        print(f"[skip] {out}")
        return
    tmp = out_dir / "_download"
    merged = {}
    files = [(WAN, f"diffusion_pytorch_model-0000{i}-of-00007.safetensors") for i in range(1, 8)]
    files.append((INFINITETALK, "single/infinitetalk.safetensors"))  # same order as the pipeline
    print("Merging DiT shards + InfiniteTalk into bf16...")
    for repo, name in files:
        path = fetch(repo, name, tmp)
        for k, v in load_file(path).items():
            merged[k] = v.to(torch.bfloat16) if v.dtype == torch.float32 else v
        os.remove(path)  # keep disk usage to one shard at a time
        gc.collect()
    save_file(merged, str(out) + ".part")
    os.replace(str(out) + ".part", out)
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Saved {out} ({out.stat().st_size / 1e9:.1f} GB, {len(merged)} tensors)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=os.environ.get("MODEL_DIR", "/workspace/models"))
    p.add_argument("--fp8", action="store_true", help="also fetch the fp8 InfiniteTalk model (19.5 GB)")
    p.add_argument("--lora", nargs="*", default=[], choices=sorted(LORAS))
    p.add_argument("--upload", metavar="REPO",
                   help="upload the prepared folder to this private Hugging Face repo (needs HF_TOKEN), "
                        "for use as a RunPod cached model")
    args = p.parse_args()
    out_dir = Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Wan2.1 T5 / CLIP / VAE / tokenizers...")
    snapshot_download(WAN, local_dir=out_dir / "Wan2.1-I2V-14B-480P",
                      ignore_patterns=["diffusion_pytorch_model*", "assets/*", "examples/*", "*.md"])

    print("wav2vec2...")
    w2v = out_dir / "chinese-wav2vec2-base"
    snapshot_download(WAV2VEC, local_dir=w2v, allow_patterns=["*.json"])
    if not (w2v / "model.safetensors").exists():
        fetch(WAV2VEC, "model.safetensors", w2v, revision="refs/pr/1")

    merge_dit(out_dir)

    if args.fp8:
        print("fp8 model...")
        for name in ("quant_models/infinitetalk_single_fp8.safetensors", "quant_models/infinitetalk_single_fp8.json"):
            if not (out_dir / name).exists():
                fetch(INFINITETALK, name, out_dir)

    for lora in args.lora:
        repo, name = LORAS[lora]
        dest = out_dir / "loras" / f"{lora}.safetensors"
        if not dest.exists():
            print(f"LoRA {lora}...")
            dest.parent.mkdir(exist_ok=True)
            shutil.move(fetch(repo, name, out_dir / "_download"), dest)
    shutil.rmtree(out_dir / "_download", ignore_errors=True)

    total = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
    print(f"Models ready in {out_dir} ({total / 1e9:.1f} GB)")

    if args.upload:
        # RunPod downloads the whole repo, so leave out the optional fp8 model.
        api = HfApi()
        api.create_repo(args.upload, private=True, exist_ok=True)
        print(f"Uploading to https://huggingface.co/{args.upload} ...", flush=True)
        api.upload_large_folder(repo_id=args.upload, repo_type="model", folder_path=str(out_dir),
                                ignore_patterns=[".cache/**", "**/.cache/**", "_download/**", "quant_models/**"])
        print("Upload complete", flush=True)


if __name__ == "__main__":
    main()
