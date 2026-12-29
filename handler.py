"""RunPod serverless handler for InfiniteTalk (official MeiGen-AI code).

The model is loaded once when the worker starts and reused for every job.

Job input:
    image       URL, data URI / base64, or a path on the worker
    audio       same; any format ffmpeg can read (wav, mp3, m4a, a video file...)
    prompt      optional text prompt
    size        "480p" (default) or "720p"
    audio_start / audio_duration   optional: only use this slice of the audio (seconds)
    seed, sample_steps, text_guide_scale, audio_guide_scale, shift,
    color_correction_strength, use_teacache, teacache_thresh, use_apg   optional tuning

Job output:
    video_url (if an S3 bucket is configured) or video_base64, plus duration,
    generation_seconds, seed, size.

Worker environment variables:
    MODEL_DIR        default /runpod-volume/models (serverless) or /workspace/models (pod)
    QUANT            "fp8" to use the fp8 model (needs prepare_models.py --fp8)
    LORA             LoRA file in MODEL_DIR/loras (e.g. fusionx.safetensors); LORA_SCALE (1.0),
                     LORA_STEPS (8) set the defaults used with it
    T5_CPU=1         keep the T5 text encoder on the CPU (saves ~11 GB VRAM)
    MODEL_REPO       Hugging Face repo used as the endpoint's cached model (instead of a volume)
    OFFLOAD_MODEL    move the DiT to the CPU between clips; "auto" (default) = on below 70 GB VRAM
    PERSISTENT_PARAMS  num_persistent_param_in_dit (e.g. 0 for very low VRAM)
    MAX_AUDIO_SECONDS  reject longer audio (default 120); split long audio client-side
    S3_ENDPOINT_URL, S3_BUCKET, S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY, S3_REGION,
    S3_PREFIX, S3_URL_EXPIRY (seconds, default 7 days)
"""

import base64
import binascii
import io
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

CODE_DIR = os.environ.get("INFINITETALK_CODE", "/app/InfiniteTalk")
sys.path.insert(0, CODE_DIR)

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import pyloudnorm as pyln  # noqa: E402
import runpod  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from einops import rearrange  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import Wav2Vec2FeatureExtractor  # noqa: E402

import wan  # noqa: E402
import wan.multitalk  # noqa: E402
from src.audio_analysis.wav2vec2 import Wav2Vec2Model  # noqa: E402
from wan.configs import WAN_CONFIGS  # noqa: E402
from wan.utils.multitalk_utils import save_video_ffmpeg  # noqa: E402

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)], force=True)
log = logging.getLogger("worker")

FPS = 25
SIZES = {"480p": "infinitetalk-480", "720p": "infinitetalk-720"}
UA = {"User-Agent": "Mozilla/5.0 (infinitetalk-worker)"}


def env_flag(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def model_dir():
    if os.environ.get("MODEL_DIR"):
        return Path(os.environ["MODEL_DIR"])
    repo = os.environ.get("MODEL_REPO")
    if repo:
        # RunPod cached model (endpoint "Model" field): a Hugging Face cache layout.
        root = Path("/runpod-volume/huggingface-cache/hub") / f"models--{repo.replace('/', '--')}"
        ref = root / "refs" / "main"
        snapshots = sorted((root / "snapshots").glob("*")) if (root / "snapshots").is_dir() else []
        snap = root / "snapshots" / ref.read_text().strip() if ref.exists() else (snapshots or [None])[0]
        if snap and Path(snap).is_dir():
            return Path(snap)
        sys.exit(f"Cached model {repo} not found under {root}; set it in the endpoint's Model field")
    for p in ("/runpod-volume/models", "/workspace/models"):
        if Path(p).is_dir():
            return Path(p)
    sys.exit("Model directory not found: attach the network volume or set MODEL_DIR")


MODEL_DIR = model_dir()
QUANT = os.environ.get("QUANT") or None
LORA = os.environ.get("LORA") or None
LORA_SCALE = float(os.environ.get("LORA_SCALE", "1.0"))
LORA_STEPS = int(os.environ.get("LORA_STEPS", "8"))
# Keeping the bf16 DiT (~38 GB) on the GPU leaves no room for VAE decoding on 48 GB cards,
# so by default offload it between clips (the official single-GPU default) below 70 GB.
_offload = os.environ.get("OFFLOAD_MODEL", "auto").strip().lower()
OFFLOAD = (torch.cuda.get_device_properties(0).total_memory < 70e9 if _offload == "auto"
           else _offload in ("1", "true", "yes"))
PERSISTENT = os.environ.get("PERSISTENT_PARAMS")
MAX_AUDIO_SECONDS = float(os.environ.get("MAX_AUDIO_SECONDS", "120"))


# ---------------------------------------------------------------- model loading

def load_pipeline():
    ckpt_dir = MODEL_DIR / "Wan2.1-I2V-14B-480P"
    merged = MODEL_DIR / "infinitetalk_single_bf16.safetensors"
    quant_dir = MODEL_DIR / "quant_models" / "infinitetalk_single_fp8.safetensors"

    # prepare_models.py merged the fp32 shards and InfiniteTalk weights into one bf16 file,
    # passed as infinitetalk_dir; the pipeline's hard-coded shard list loads as empty.
    real_load_file = wan.multitalk.load_file

    def load_file(path, *a, **kw):
        if os.path.basename(str(path)).startswith("diffusion_pytorch_model-"):
            return {}
        return real_load_file(path, *a, **kw)

    wan.multitalk.load_file = load_file

    lora_dir = None
    if LORA:
        lora_path = Path(LORA) if os.path.isabs(LORA) else MODEL_DIR / "loras" / LORA
        if QUANT:
            log.warning("LORA is ignored with QUANT (the official code doesn't support both)")
        else:
            lora_dir = [str(lora_path)]

    log.info(f"Loading InfiniteTalk from {MODEL_DIR} (quant={QUANT}, lora={LORA}, offload={OFFLOAD})")
    t0 = time.time()
    pipe = wan.InfiniteTalkPipeline(
        config=WAN_CONFIGS["infinitetalk-14B"],
        checkpoint_dir=str(ckpt_dir),
        quant_dir=str(quant_dir) if QUANT else None,
        device_id=0,
        rank=0,
        t5_cpu=env_flag("T5_CPU"),
        lora_dir=lora_dir,
        lora_scales=[LORA_SCALE],
        quant=QUANT,
        infinitetalk_dir=str(merged),
    )
    if PERSISTENT is not None:
        pipe.vram_management = True
        pipe.enable_vram_management(num_persistent_param_in_dit=int(PERSISTENT))
    elif not OFFLOAD:
        pipe.model.to(pipe.device)  # fail fast on OOM, and skip the move on the first job

    w2v = MODEL_DIR / "chinese-wav2vec2-base"
    audio_encoder = Wav2Vec2Model.from_pretrained(str(w2v), local_files_only=True).to("cpu")
    audio_encoder.feature_extractor._freeze_parameters()
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(str(w2v), local_files_only=True)
    global LOAD_SECONDS
    LOAD_SECONDS = round(time.time() - t0)
    log.info(f"Models loaded in {LOAD_SECONDS}s; GPU memory "
             f"{torch.cuda.memory_allocated() / 1e9:.1f} GB / {torch.cuda.get_device_properties(0).total_memory / 1e9:.0f} GB "
             f"({torch.cuda.get_device_name(0)})")
    return pipe, feature_extractor, audio_encoder


LOAD_SECONDS = None
PIPE, FEATURE_EXTRACTOR, AUDIO_ENCODER = load_pipeline()


# ---------------------------------------------------------------- audio (as in generate_infinitetalk.py)

def loudness_norm(audio, sr=16000, lufs=-23):
    meter = pyln.Meter(sr)
    loudness = meter.integrated_loudness(audio)
    if abs(loudness) > 100:
        return audio
    return pyln.normalize.loudness(audio, loudness, lufs)


def audio_embedding(speech, sr=16000):
    video_length = len(speech) / sr * FPS
    feature = np.squeeze(FEATURE_EXTRACTOR(speech, sampling_rate=sr).input_values)
    feature = torch.from_numpy(feature).float().unsqueeze(0)
    with torch.no_grad():
        emb = AUDIO_ENCODER(feature, seq_len=int(video_length), output_hidden_states=True)
    if emb.hidden_states is None:
        raise RuntimeError("wav2vec2 returned no hidden states")
    emb = torch.stack(emb.hidden_states[1:], dim=1).squeeze(0)
    return rearrange(emb, "b s d -> s b d").cpu().detach()


# ---------------------------------------------------------------- inputs / outputs

def read_input(value, label):
    """Return the bytes of a URL, data URI / base64 string, or local path."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"'{label}' is required")
    if value.startswith(("http://", "https://")):
        with urllib.request.urlopen(urllib.request.Request(value, headers=UA), timeout=300) as r:
            return r.read()
    if os.path.isfile(value):
        return Path(value).read_bytes()
    if value.startswith("data:"):
        value = value.split(",", 1)[1]
    try:
        return base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError(f"'{label}' is not a URL, an existing path or valid base64")


def prepare_image(value, work):
    path = work / "image.png"
    Image.open(io.BytesIO(read_input(value, "image"))).convert("RGB").save(path)
    return path


def prepare_audio(value, work, start=None, duration=None):
    src = work / "audio_src"
    src.write_bytes(read_input(value, "audio"))
    wav = work / "audio.wav"
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(src)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-vn", "-ac", "1", "-ar", "16000", str(wav)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError(f"Couldn't read the audio: {r.stderr.strip()[-500:]}")
    speech, _ = librosa.load(str(wav), sr=16000)
    if len(speech) < 16000 * 0.5:
        raise ValueError("Audio is shorter than 0.5 s")
    return loudness_norm(speech)


def upload(path):
    """Upload to S3-compatible storage and return a presigned URL, or None if not configured."""
    bucket = os.environ.get("S3_BUCKET")
    if not bucket:
        return None
    import boto3
    from botocore.config import Config

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT_URL") or None,
        aws_access_key_id=os.environ.get("S3_ACCESS_KEY_ID"),
        aws_secret_access_key=os.environ.get("S3_SECRET_ACCESS_KEY"),
        region_name=os.environ.get("S3_REGION", "auto"),
        config=Config(signature_version="s3v4"),
    )
    key = f"{os.environ.get('S3_PREFIX', 'infinitetalk/')}{datetime.utcnow():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}.mp4"
    s3.upload_file(str(path), bucket, key, ExtraArgs={"ContentType": "video/mp4"})
    return s3.generate_presigned_url("get_object", Params={"Bucket": bucket, "Key": key},
                                     ExpiresIn=int(os.environ.get("S3_URL_EXPIRY", 7 * 24 * 3600)))


# ---------------------------------------------------------------- generation

def generate(inp, work):
    size = inp.get("size", "480p")
    if size not in SIZES:
        raise ValueError(f"size must be one of {list(SIZES)}")
    image = prepare_image(inp.get("image"), work)
    speech = prepare_audio(inp.get("audio"), work, inp.get("audio_start"), inp.get("audio_duration"))
    seconds = len(speech) / 16000
    if seconds > MAX_AUDIO_SECONDS:
        raise ValueError(f"Audio is {seconds:.0f}s; this worker accepts up to {MAX_AUDIO_SECONDS:.0f}s per job. "
                         "Split it into parts (generate.py --chunk does this).")

    emb_path, wav_path = work / "1.pt", work / "sum.wav"
    torch.save(audio_embedding(speech), emb_path)
    sf.write(wav_path, speech, 16000)

    lora = bool(LORA) and not QUANT
    steps = int(inp.get("sample_steps") or (LORA_STEPS if lora else 40))
    shift = float(inp.get("shift") or (2 if lora else (7 if size == "480p" else 11)))
    text_scale = float(inp.get("text_guide_scale") or (1.0 if lora else 5.0))
    audio_scale = float(inp.get("audio_guide_scale") or (2.0 if lora else 4.0))
    seed = int(inp["seed"]) if inp.get("seed") is not None else random.randint(0, 99_999_999)
    extra = SimpleNamespace(
        size=SIZES[size],
        use_teacache=bool(inp.get("use_teacache", False)),
        teacache_thresh=float(inp.get("teacache_thresh", 0.2)),
        use_apg=bool(inp.get("use_apg", False)),
        apg_momentum=-0.75,
        apg_norm_threshold=55,
    )
    clip = {
        "prompt": inp.get("prompt") or "A person is talking naturally to the camera.",
        "cond_video": str(image),
        "cond_audio": {"person1": str(emb_path)},
        "video_audio": str(wav_path),
    }
    log.info(f"Generating {seconds:.1f}s at {size}: steps={steps} shift={shift} "
             f"text={text_scale} audio={audio_scale} seed={seed}")
    t0 = time.time()
    with torch.no_grad():
        video = PIPE.generate_infinitetalk(
            clip,
            size_buckget=SIZES[size],
            motion_frame=9,
            frame_num=81,
            shift=shift,
            sampling_steps=steps,
            text_guide_scale=text_scale,
            audio_guide_scale=audio_scale,
            seed=seed,
            offload_model=OFFLOAD,
            # Streaming mode: stops at the end of the audio.
            max_frames_num=int(seconds * FPS) + 81,
            color_correction_strength=float(inp.get("color_correction_strength", 1.0)),
            extra_args=extra,
        )
    out_base = str(work / "out")
    save_video_ffmpeg(video, out_base, [str(wav_path)], high_quality_save=False)
    elapsed = time.time() - t0
    log.info(f"Generated {video.shape[1] / FPS:.1f}s of video in {elapsed:.0f}s")
    return Path(out_base + ".mp4"), {
        "duration": round(video.shape[1] / FPS, 2),
        "generation_seconds": round(elapsed, 1),
        "seed": seed,
        "size": size,
    }


def handler(job):
    work = Path(tempfile.mkdtemp(prefix="job_"))
    try:
        mp4, meta = generate(job["input"], work)
        url = upload(mp4)
        if url:
            return {"video_url": url, **meta}
        if mp4.stat().st_size > 15e6:
            return {"error": "Video is too large to return inline; configure S3_* to upload it."}
        return {"video_base64": base64.b64encode(mp4.read_bytes()).decode(), **meta}
    except ValueError as e:
        return {"error": str(e)}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"error": "CUDA out of memory; use 480p, shorter audio, or a larger GPU / T5_CPU=1."}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def selftest():
    """Run the official example on a Pod and save the result in /workspace/selftest."""
    out_dir = Path(os.environ.get("SELFTEST_DIR", "/workspace/selftest"))
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for size in os.environ.get("SELFTEST_SIZES", "480p").split(","):
        work = Path(tempfile.mkdtemp(prefix="selftest_"))
        try:
            inp = {
                "image": f"{CODE_DIR}/examples/single/ref_image.png",
                "audio": f"{CODE_DIR}/examples/single/1.wav",
                "audio_duration": float(os.environ.get("SELFTEST_SECONDS", "10")),
                "size": size.strip(),
                "seed": 42,
            }
            torch.cuda.reset_peak_memory_stats()
            mp4, meta = generate(inp, work)
            shutil.copy(mp4, out_dir / f"selftest_{size.strip()}.mp4")
            meta["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            results.append(meta)
            log.info(f"SELFTEST OK {meta}")
        except Exception as e:  # keep going so every size gets tested
            log.exception(f"SELFTEST {size} failed")
            results.append({"size": size.strip(), "error": f"{type(e).__name__}: {e}"[:500]})
            torch.cuda.empty_cache()
        finally:
            shutil.rmtree(work, ignore_errors=True)
    (out_dir / "selftest.json").write_text(json.dumps({
        "gpu": torch.cuda.get_device_name(0), "quant": QUANT, "lora": LORA, "offload": OFFLOAD,
        "load_seconds": LOAD_SECONDS, "results": results}, indent=2))
    if any("error" in r for r in results):
        sys.exit(1)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        runpod.serverless.start({"handler": handler})
