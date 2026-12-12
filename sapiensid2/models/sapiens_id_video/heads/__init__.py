from .temporal_point_transformer_with_learned_mask import (
    TemporalPointTransformerHeadWithLearnedMask,
)


def make_head(head_config):
    if head_config.type == "temporal_point_transformer_with_learned_mask":
        return TemporalPointTransformerHeadWithLearnedMask(head_config)
    raise ValueError(f"Unknown head type: {head_config.type}")

