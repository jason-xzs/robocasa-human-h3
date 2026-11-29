# Task-local import surface; original preserved as __init__.upstream.py.
from transformers import Qwen2TokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from .minimax_h3_transformer3d import MiniMaxH3Transformer3DModel
from .minimax_h3_vae import AutoencoderKLMiniMaxH3
from .minimax_h3_vae_audio import AutoencoderKLMiniMaxH3Audio
