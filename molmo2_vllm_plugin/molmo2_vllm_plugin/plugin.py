# molmo2_vllm_pluging/plugin.py

def register():
    from vllm import ModelRegistry
    from vllm.model_executor.models.registry import _MULTIMODAL_MODELS

    from .molmo2 import Molmo2ForConditionalGeneration

    from . import video_backend

    arch = "Molmo2ForConditionalGeneration"

    ModelRegistry.register_model(arch, Molmo2ForConditionalGeneration)
    _MULTIMODAL_MODELS[arch] = ("molmo2", arch)