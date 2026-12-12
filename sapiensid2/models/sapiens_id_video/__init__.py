from ..base import BaseModel
from torchvision import transforms
import torchvision.transforms.functional as F

from .heads import make_head
from .video_recognition import TemporalMaskedRecognitionModel

from ..sapiens_id.backbones.vit_face import make_backbone as make_backbone_face_vit
from ..sapiens_id.rpe import make_rpe
from ..sapiens_id.preproc_backbone import preproc_patch_emb, preproc_cls_token, preproc_pos_emb
from ..sapiens_id.patching import make_patch_embed
from ..sapiens_id.kp_preproc import make_kp_preprocessor


class SapiensVideoModel(BaseModel):
    def __init__(self, config):
        super().__init__(config)
        assert config.input_size[0] == config.input_size[1], "Only square input size is supported"

        if config.backbone.name == "face_vit_base":
            backbone = make_backbone_face_vit(config)
            depth = 24
            num_heads = 16
        else:
            raise NotImplementedError

        backbone = preproc_patch_emb(
            backbone,
            config.backbone.emb_dim,
            config.backbone.dynamic_patch_base_size,
        )
        backbone = preproc_cls_token(backbone, config.backbone.emb_dim)
        backbone = preproc_pos_emb(
            backbone,
            config.backbone.pos_embed_type,
            config.backbone.dynamic_patch_base_size,
            config.input_size,
        )

        patch_embed = make_patch_embed(config.patch_embed_config)
        kp_prprocessor = make_kp_preprocessor(config)
        temporal_head = make_head(config.head)
        rpe_module = make_rpe(config.rpe_config, depth, num_heads, config.backbone.emb_dim)

        self.net = TemporalMaskedRecognitionModel(
            backbone=backbone,
            kp_prprocessor=kp_prprocessor,
            patch_embed=patch_embed,
            temporal_head=temporal_head,
            rpe_module=rpe_module,
            config=config,
        )

        self.config = config
        self.input_size = config.input_size
        self.rgb_mean = config.rgb_mean
        self.rgb_std = config.rgb_std
        self.square_pad = config.square_pad
        self.num_frames = int(getattr(config, "num_frames", 1))

    @classmethod
    def from_config(cls, config):
        model = cls(config)
        model.eval()
        return model

    def forward(self, x, foreground_masks=None, ldmks=None, return_intermediate=False, **kwargs):
        if self.input_color_flip:
            if x.ndim == 5:
                x = x.flip(2)  # (B,T,C,H,W)
            elif x.ndim == 4:
                x = x.flip(1)  # (B,C,H,W)
        return self.net(
            x,
            foreground_masks=foreground_masks,
            ldmks=ldmks,
            return_intermediate=return_intermediate,
            **kwargs,
        )

    def make_train_transform(self):
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize(self.input_size, antialias=None),
                transforms.Normalize(mean=self.rgb_mean, std=self.rgb_std),
            ]
        )

    def make_test_transform(self):
        if self.square_pad:
            return transforms.Compose(
                [
                    transforms.ToTensor(),
                    SquarePad(fill=1),
                    transforms.Resize(self.input_size, antialias=None),
                    transforms.Normalize(mean=self.rgb_mean, std=self.rgb_std),
                ]
            )
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Resize(self.input_size, antialias=None),
                transforms.Normalize(mean=self.rgb_mean, std=self.rgb_std),
            ]
        )


class SquarePad:
    def __init__(self, fill=0, padding_mode="constant"):
        self.fill = fill
        self.padding_mode = padding_mode

    def __call__(self, img):
        c, h, w = img.shape
        max_wh = max(w, h)
        hp = max_wh - h
        wp = max_wh - w
        padding = (wp // 2, hp // 2, wp - (wp // 2), hp - (hp // 2))
        return F.pad(img, padding, self.fill, self.padding_mode)


def load_model(model_config):
    model = SapiensVideoModel.from_config(model_config)
    return model
