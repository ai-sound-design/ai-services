#
# PyTorch base image for ARM64 machines with an NVIDIA GPU (Windows on ARM with an
# RTX Spark N1X, DGX Spark, Grace): the stand-in for pytorch/pytorch, which exists
# for amd64 only. Docker Desktop on Windows on ARM runs linux/arm64 containers and
# passes the GPU through like on x64.
#
#   docker build -t ai-sound-design/torch-base:arm64 -f arm64/torch-base.Dockerfile .
#
# docker-compose.arm64.yml builds the GPU services on top of it. The CUDA runtime
# and cuDNN come with the PyTorch wheels (as pip packages), so a slim Debian image
# is enough; the driver is mounted in by the NVIDIA container runtime.
#
# Versions: torchaudio is the package that ends first for aarch64 with CUDA 13
# (2.11), and torch, torchvision and torchcodec follow its release. CUDA 13 is
# what the Blackwell GPU of these machines needs (compute capability 12.1).

FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu130
ARG TORCH=2.11.0
ARG TORCHVISION=0.26.0
ARG TORCHAUDIO=2.11.0

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# The wheels are several GB; retries keep a dropped connection from failing the build.
RUN pip install --retries 10 --timeout 120 \
        "torch==${TORCH}" "torchvision==${TORCHVISION}" "torchaudio==${TORCHAUDIO}" \
        --index-url "${TORCH_INDEX}" \
    && python -c "import torch, torchvision, torchaudio; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
