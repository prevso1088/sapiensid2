import torch

from .sapiens_id import SapiensModel
from .sapiens_id_video import SapiensVideoModel


def build_model(model_config):
    """Build SapiensID 2.0 from a model config (configs/model/*.yaml). Returns the model in eval mode."""
    if model_config.name == 'mrm':
        model = SapiensModel.from_config(model_config)
    elif model_config.name == 'mrm_video':
        model = SapiensVideoModel.from_config(model_config)
    else:
        raise NotImplementedError(f"Unknown model name {model_config.name}")
    return model


def load_state_dict_file(path):
    if str(path).endswith('.safetensors'):
        from safetensors.torch import load_file
        return load_file(str(path), device='cpu')
    state_dict = torch.load(path, map_location='cpu', weights_only=True)
    return {k: v for k, v in state_dict.items() if isinstance(v, torch.Tensor)}


def load_weights(model, path, strict=True):
    """Load released weights (.safetensors, or the original model.pt) into `model`."""
    state_dict = load_state_dict_file(path)
    result = model.load_state_dict(state_dict, strict=strict)
    return result
