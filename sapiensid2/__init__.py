"""SapiensID 2.0: whole-body person recognition."""
from .config import load_config
from .models import build_model, load_weights
from .aligner import build_aligner
from .pipeline import ImagePipeline, VideoPipeline, build_pipeline

__version__ = '1.0.0'
