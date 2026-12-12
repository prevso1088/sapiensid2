from .point_transformer_with_learned_mask_v2 import PointTransformerHeadWithLearnedMaskV2


def make_head(head_config):
    if head_config.type == 'point_transformer_with_learned_mask_v2':
        return PointTransformerHeadWithLearnedMaskV2(head_config)
    raise ValueError(f'Unknown head type: {head_config.type}')
