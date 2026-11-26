#!/bin/bash
# one-time setup on a fresh Deep Learning AMI box
mkdir -p ~/ud && cd ~/ud
source /opt/pytorch/bin/activate
pip install -q "transformers==4.57.1" accelerate soundfile librosa huggingface_hub hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
hf download Qwen/Qwen2.5-Omni-7B >/dev/null && hf download openai/whisper-small >/dev/null && echo SETUP_DONE
