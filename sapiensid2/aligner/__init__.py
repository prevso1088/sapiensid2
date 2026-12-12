from .keypoint_predictor import KeypointPredictor


def build_aligner(aligner_config, model_config):
    """Build the frozen keypoint aligner. It un-normalizes inputs with the model's RGB mean/std."""
    aligner_config = aligner_config.copy()
    aligner_config.rgb_mean = list(model_config.rgb_mean)
    aligner_config.rgb_std = list(model_config.rgb_std)
    if aligner_config.name != 'keypoint_predictor':
        raise NotImplementedError(f"Unknown aligner {aligner_config.name}")
    aligner = KeypointPredictor.from_config(aligner_config)
    for param in aligner.parameters():
        param.requires_grad = False
    return aligner
