# RunPod worker for InfiniteTalk, built on the official MeiGen-AI code (no ComfyUI).
# Every version is pinned; see requirements.txt / constraints.txt.
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-dev python3-pip git ffmpeg libgl1 libglib2.0-0 libsndfile1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/local/bin/python \
    && python -m pip install pip==24.3.1 setuptools==75.6.0 wheel==0.45.1

# Same torch / xformers / flash-attn versions as the official README.
RUN pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 xformers==0.0.28 \
        --index-url https://download.pytorch.org/whl/cu121 \
    && pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl

COPY requirements.txt constraints.txt /app/
RUN pip install -r /app/requirements.txt -c /app/constraints.txt

# Official code at a fixed commit (code last changed Aug 2025), plus one fix: with t5_cpu the
# text context stays wrapped in a list and crashes the DiT, so unwrap it.
ARG INFINITETALK_COMMIT=50aa0a94184315407a991ae804d9b58d6d311ba8
RUN git clone https://github.com/MeiGen-AI/InfiniteTalk.git /app/InfiniteTalk \
    && cd /app/InfiniteTalk && git checkout ${INFINITETALK_COMMIT} \
    && rm -rf .git assets \
    && sed -i 's/context = \[t.to(self.device) for t in context\]/context = context[0].to(self.device)/; s/context_null = \[t.to(self.device) for t in context_null\]/context_null = context_null[0].to(self.device)/' wan/multitalk.py \
    && grep -q "context = context\[0\].to(self.device)" wan/multitalk.py \
    && grep -q "context_null = context_null\[0\].to(self.device)" wan/multitalk.py

COPY handler.py prepare_models.py start.sh /app/
RUN chmod +x /app/start.sh

WORKDIR /app
# Fail the build (not the worker) if any import is broken. xfuser queries the GPU name and
# wan/modules/t5.py the current device at import time; the build machine has no GPU,
# so fake both for this check only.
RUN python -c "import sys; sys.path.insert(0, '/app/InfiniteTalk'); \
import torch; torch.cuda.get_device_name = lambda *a, **k: 'NVIDIA H100 80GB HBM3'; \
torch.cuda.current_device = lambda: 0; \
import xformers, flash_attn, wan, runpod, boto3; \
from src.audio_analysis.wav2vec2 import Wav2Vec2Model; \
print('imports ok, torch', torch.__version__)"

CMD ["/app/start.sh"]
