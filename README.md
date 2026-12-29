# InfiniteTalk RunPod worker

Serverless worker for [InfiniteTalk](https://github.com/MeiGen-AI/InfiniteTalk) built on the official code
(pinned commit, no ComfyUI): portrait image + speech audio -> lip-synced MP4.

Image: `ghcr.io/amanpss/infinitetalk-worker:<tag>` (built by GitHub Actions on every push).

## 1. Network volume + models (once)
1. Create a network volume (150 GB) in a datacenter with the GPU you want.
2. Deploy a **GPU Pod** with this image and the volume (mounted at `/workspace`), expose HTTP port `8000`.
   Optional env: `PREPARE_ARGS="--lora fusionx"` or `"--fp8"`, `SELFTEST_SIZES=480p,720p`.
3. On boot it downloads/merges the weights into `/workspace/models` (~55 GB), runs a 10 s self-test and serves
   `/workspace/selftest` (logs, `status.txt`, `selftest.json`, test MP4) at `https://<pod-id>-8000.proxy.runpod.net/`.
4. Stop/terminate the Pod. The models stay on the volume.

## 2. Serverless endpoint
Same image, same volume (mounted at `/runpod-volume`), GPU with 48-80 GB VRAM, execution timeout ~2 h.
Env vars (see `handler.py` docstring): `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_ACCESS_KEY_ID`,
`S3_SECRET_ACCESS_KEY` and optionally `LORA`, `QUANT`, `T5_CPU`, `MAX_AUDIO_SECONDS`.

## Job input / output
```json
{"input": {"image": "<url|base64>", "audio": "<url|base64>", "prompt": "...", "size": "480p"}}
```
Returns `{"video_url": "...", "duration": 13.5, "generation_seconds": 120.3, "seed": 1234, "size": "480p"}`.
