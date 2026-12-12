from .dynamic_patcher import DynamicPather


def make_patch_embed(patch_embed_config):
    if patch_embed_config.name != 'dynamic':
        raise NotImplementedError(f'Patch embedding {patch_embed_config.name} is not implemented')
    level_emb = getattr(patch_embed_config, 'level_emb', False)
    return DynamicPather(use_fg_mask=patch_embed_config.use_fg_mask,
                         use_mask_token=patch_embed_config.use_mask_token,
                         dynamic_patch_base_size=patch_embed_config.dynamic_patch_base_size,
                         emb_dim=patch_embed_config.emb_dim,
                         level_emb=level_emb)
