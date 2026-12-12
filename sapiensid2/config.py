import os

from omegaconf import OmegaConf


def load_config(path, **variables):
    """Load a yaml config. `${name}` placeholders are filled from `variables` (e.g. weights_dir, data_root)."""
    config = OmegaConf.load(path)
    if variables:
        config = OmegaConf.merge(OmegaConf.create({k: str(v) for k, v in variables.items()}), config)
        OmegaConf.resolve(config)
        for k in variables:
            if k in config:
                config.pop(k)
    return config


def repo_path(*parts):
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), *parts)
