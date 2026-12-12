from ..sapiens_id.mrm import MaskedRecognitionModel


class TemporalMaskedRecognitionModel(MaskedRecognitionModel):
    """
    Reuse existing SapiensID per-frame stack and aggregate temporally only in the new head.
    """

    def __init__(self, backbone, kp_prprocessor, patch_embed, temporal_head, rpe_module, config):
        super().__init__(
            backbone=backbone,
            kp_prprocessor=kp_prprocessor,
            patch_embed=patch_embed,
            head=temporal_head,
            rpe_module=rpe_module,
            config=config,
        )

    def _flatten_video_inputs(self, x, foreground_masks=None, ldmks=None):
        # x: (B,T,C,H,W) or (B,C,H,W) fallback
        if x.ndim == 4:
            x = x.unsqueeze(1)
        if x.ndim != 5:
            raise ValueError(f"Expected x with shape (B,T,C,H,W), got {tuple(x.shape)}")

        bsz, t_size, c, h, w = x.shape
        x_bt = x.reshape(bsz * t_size, c, h, w)

        if ldmks is None:
            raise ValueError("Per-frame keypoints are required: expected ldmks with shape (B,T,K,2)")
        if ldmks.ndim == 3:
            ldmks = ldmks.unsqueeze(1)
        if ldmks.ndim != 4:
            raise ValueError(f"Expected ldmks with shape (B,T,K,2), got {tuple(ldmks.shape)}")
        ldmks_bt = ldmks.reshape(bsz * t_size, ldmks.shape[2], ldmks.shape[3])

        fg_bt = None
        if foreground_masks is not None:
            if foreground_masks.ndim == 3:
                foreground_masks = foreground_masks.unsqueeze(1)
            if foreground_masks.ndim != 4:
                raise ValueError(
                    f"Expected foreground_masks with shape (B,T,H,W), got {tuple(foreground_masks.shape)}"
                )
            fg_bt = foreground_masks.reshape(
                bsz * t_size, foreground_masks.shape[2], foreground_masks.shape[3]
            )
        return x_bt, fg_bt, ldmks_bt, bsz, t_size

    def forward(self, x, foreground_masks=None, ldmks=None, return_intermediate=False, **kwargs):
        x_bt, fg_bt, ldmks_bt, bsz, t_size = self._flatten_video_inputs(x, foreground_masks, ldmks)

        out_backbone = self.mrm_forward(
            x_bt,
            foreground_masks=fg_bt,
            ldmks=ldmks_bt,
            subset_method=self.config.patch_embed_config.subset_method,
        )
        feat_bt, _, _, ids_keep_bt, ldmk_embs_bt, pos_embed_masked_bt, used_ldmks_bt = out_backbone

        # `feat_bt` is backbone output and includes the CLS token as the first sequence position.
        # `pos_embed_masked_bt` is patch-token-only (same as in `MaskedRecognitionModel.forward`).
        # The learned head strips CLS when `x` has one more token than `pos_embs`; keep that contract
        # here instead of forcing equal sequence lengths (which breaks `view(B,T,*,D)`).
        _, seq_len, emb_dim = feat_bt.shape
        _, pos_seq_len, pos_emb_dim = pos_embed_masked_bt.shape
        if pos_emb_dim != emb_dim:
            raise RuntimeError(
                "Embedding dim mismatch between feat and pos_embed_masked: "
                f"feat_bt={tuple(feat_bt.shape)} pos_embed_masked_bt={tuple(pos_embed_masked_bt.shape)}"
            )
        if pos_seq_len not in (seq_len, seq_len - 1):
            raise RuntimeError(
                "Unexpected token count vs masked position embeddings: "
                f"feat_bt={tuple(feat_bt.shape)} pos_embed_masked_bt={tuple(pos_embed_masked_bt.shape)}"
            )

        feat = feat_bt.view(bsz, t_size, seq_len, emb_dim)
        pos_embs = pos_embed_masked_bt.view(bsz, t_size, pos_seq_len, emb_dim)
        ids_keep = ids_keep_bt.view(bsz, t_size, -1)
        keypoint_embs = ldmk_embs_bt.view(
            bsz, t_size, ldmk_embs_bt.shape[1], ldmk_embs_bt.shape[2]
        )  # (B,T,C,K)
        used_ldmks = used_ldmks_bt.view(bsz, t_size, used_ldmks_bt.shape[1], used_ldmks_bt.shape[2])

        record_reader_indices = kwargs.get("record_reader_indices", None)
        out_head = self.head(
            feat,
            x_mask_ids_keep=ids_keep,
            pos_embs=pos_embs,
            keypoint_embs=keypoint_embs,
            return_intermediate=True,
            ldmks=used_ldmks,
            record_reader_indices=record_reader_indices,
        )
        if isinstance(out_head, tuple):
            final_feat, out_head_intermediate = out_head
        else:
            final_feat = out_head
            out_head_intermediate = None

        if return_intermediate:
            return final_feat, out_backbone, out_head_intermediate
        return final_feat
