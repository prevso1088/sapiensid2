import torch
from torch import nn
from functools import partial
from einops import rearrange
from einops.layers.torch import Rearrange
from .multihead_diffattn import MultiheadDiffAttn
import pandas as pd
import os



class PointTransformerHeadWithLearnedMaskV2(nn.Module):
    def __init__(self, head_config):
        super().__init__()
        self.head_config = head_config
        print('Making PointTransformerHeadWithLearnedMaskV2')

        self.n_multiply_per_query = self.head_config.n_multiply_per_query
        self.n_query = self.head_config.num_keypoints*self.head_config.n_multiply_per_query
        self.query_pos_emb = nn.Parameter(torch.randn(1, self.n_query, self.head_config.emb_dim))
        nn.init.normal_(self.query_pos_emb, std=0.02)

        self.attn = MultiheadDiffAttn(
            embed_dim=self.head_config.emb_dim,
            depth=self.head_config.depth,
            num_heads=self.head_config.num_heads,
            model_parallel_size=self.head_config.model_parallel_size,
            decoder_kv_attention_heads=self.head_config.decoder_kv_attention_heads
        )

        self.nparts = self.head_config.num_keypoints * 2 * self.head_config.n_multiply_per_query 
        self.flatten_feature = nn.Sequential(
            nn.Linear(in_features=self.head_config.emb_dim * self.nparts, 
                      out_features=self.head_config.output_dim, bias=False),
            nn.BatchNorm1d(num_features=self.head_config.output_dim, eps=2e-5),
            nn.Linear(in_features=self.head_config.output_dim, out_features=self.head_config.output_dim, bias=False),
            nn.BatchNorm1d(num_features=self.head_config.output_dim, eps=2e-5)
        )


        self.dataset_root_dirs = self.head_config.dataset_root_dirs
        self.n_dataset = len(self.dataset_root_dirs)
        self.learned_mask = nn.Parameter(torch.randn(self.n_dataset, self.nparts))
        self.learned_mask.data.fill_(0)
        data_indices = {
            'webbody': [idx for idx, root_dir in enumerate(self.dataset_root_dirs) if 'raw_img_parquets' in root_dir],
            'luperson': [idx for idx, root_dir in enumerate(self.dataset_root_dirs) if 'luperson' in root_dir],
            'ltcc': [idx for idx, root_dir in enumerate(self.dataset_root_dirs) if 'ltcc' in root_dir],
            'prcc': [idx for idx, root_dir in enumerate(self.dataset_root_dirs) if 'prcc' in root_dir],
            'market': [idx for idx, root_dir in enumerate(self.dataset_root_dirs) if 'market' in root_dir],
            'celeb_reid': [idx for idx, root_dir in enumerate(self.dataset_root_dirs) if 'celeb_reid' in root_dir],
            'ccvid': [idx for idx, root_dir in enumerate(self.dataset_root_dirs) if 'ccvid' in root_dir],
            'deep_change': [idx for idx, root_dir in enumerate(self.dataset_root_dirs) if 'deep_change' in root_dir],
        }
        if data_indices['webbody']:
            assert data_indices['webbody'] == [0]
        self.data_indices = {}
        for key, idx_list in data_indices.items():
            if idx_list:
                assert len(idx_list) == 1
                self.data_indices[key] = idx_list[0]
        self.fallback_name = 'webbody' if 'webbody' in self.data_indices else list(self.data_indices.keys())[0]


    def set_dataset_name(self, dataset_name, output_dir=None, epoch=None, step=None, rank=None):
        self.dataset_name = dataset_name # setting dataset name for testing

        if output_dir is not None and rank == 0:
            for name, idx in self.data_indices.items():
                mask = self.learned_mask[idx].detach().sigmoid().cpu().numpy()
                self.save_mask(mask, output_dir, name, epoch, step)
            

    def save_mask(self, mask, output_dir, dataset_name, epoch, step):
        # save as csv
        df = pd.DataFrame(mask, index=[f'part_{i}' for i in range(mask.shape[0])], columns=[f'epoch{epoch}_step{step}'])
        save_path = os.path.join(output_dir, 'head_mask_result',f'mask_{dataset_name}.csv')
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        if os.path.exists(save_path):
            # append to the existing file if it exists and column f'epoch{epoch}_step{step}' does not exist
            prev = pd.read_csv(save_path, index_col=0)
            if f'epoch{epoch}_step{step}' not in prev.columns:
                df = pd.concat([prev, df], axis=1)
                df.to_csv(save_path)
        else:
            df.to_csv(save_path)

    def forward(self, x, x_mask_ids_keep, pos_embs, keypoint_embs, return_intermediate=False, ldmks=None, record_reader_indices=None, *args, **kwargs):

        # some keypoint_embs could be all zero if it is missing keypoint
        if x.size(1) - 1 == pos_embs.size(1):
            x = x[:, 1:]

        keypoint_embs = keypoint_embs.transpose(1, 2).unsqueeze(2)
        keypoint_embs = keypoint_embs.repeat(1, 1, self.n_multiply_per_query, 1)
        keypoint_embs = keypoint_embs.flatten(1, 2)
        keypoint_embs = keypoint_embs + self.query_pos_emb

        # learnable keypoint pooling
        x_learn_pooled, attn_weights = self.attn(query=keypoint_embs, key=pos_embs, value=x)

        is_missing_ldmk = (ldmks == -1).all(2).unsqueeze(2).repeat(1, 1, self.n_multiply_per_query).flatten(1, 2)
        x_learn_pooled[is_missing_ldmk] = 0
        
        # pool by keypoint's most similar position
        with torch.no_grad():
            norm_fn = partial(torch.nn.functional.normalize, p=2)
            sim = norm_fn(pos_embs, dim=2) @ norm_fn(keypoint_embs.transpose(1, 2), dim=1)
            sim = sim.detach()
        topk_sim, topk_idx = sim.topk(k=1, dim=1)
        topk_idx = topk_idx.transpose(1, 2).flatten(1).unsqueeze(2)
        x_point_selected = torch.gather(x, 1, topk_idx.expand(-1, -1, x.size(2)))
        x_point_selected = x_point_selected.view(x.size(0), -1, x.size(2))
        x_point_selected[is_missing_ldmk] = 0

        features = torch.cat([x_learn_pooled, x_point_selected], dim=1)

        # mask features by learned mask and dataset type
        if self.training and record_reader_indices is not None:
            data_selector = torch.nn.functional.one_hot(record_reader_indices, self.n_dataset).float()
            mask = torch.matmul(data_selector, self.learned_mask.sigmoid())
        else:
            # test time uses the mask of the dataset. default to webbody
            assert not self.training, 'Only support inference time mask for non-training'
            if self.dataset_name == 'avg':
                mask = self.learned_mask.sigmoid().mean(0).unsqueeze(0).repeat(x.size(0), 1)
            else:
                mask_idx = self.data_name_to_idx(self.dataset_name)
                mask = self.learned_mask.sigmoid()[mask_idx].unsqueeze(0).repeat(x.size(0), 1)
        features = features * mask.unsqueeze(2)

        flat_features = features.flatten(1, 2)
        out = self.flatten_feature(flat_features)

        is_missing_ldmk_mask = torch.cat([is_missing_ldmk, is_missing_ldmk], dim=1)

        if return_intermediate:
            return out, (features, is_missing_ldmk_mask)
        return out



    def data_name_to_idx(self, dataset_name):
        # cloth changing: longterm
        # cloth unchanging: shortterm
        # cloth unchanging eval datasets: ['market_1501_test', 'msmt17_test']
        # else: cloth changing protocol is there or face dataset
        if 'market' in dataset_name:
            return self.data_indices.get('market', self.data_indices[self.fallback_name])
        elif 'msmt17' in dataset_name:
            return self.data_indices.get('msmt17', self.data_indices[self.fallback_name])
        elif 'ltcc' in dataset_name:
            return self.data_indices.get('ltcc', self.data_indices[self.fallback_name])
        elif 'prcc' in dataset_name:
            return self.data_indices.get('prcc', self.data_indices[self.fallback_name])
        elif 'celeb_reid' in dataset_name:
            return self.data_indices.get('celeb_reid', self.data_indices[self.fallback_name])
        elif 'ccvid' in dataset_name:
            return self.data_indices.get('ccvid', self.data_indices[self.fallback_name])
        elif 'deep_change' in dataset_name:
            return self.data_indices.get('deep_change', self.data_indices[self.fallback_name])
        elif 'luperson' in dataset_name:
            return self.data_indices.get('luperson', self.data_indices[self.fallback_name])
        elif 'partial_reid' in dataset_name:
            return self.data_indices.get('deep_change', self.data_indices[self.fallback_name])
        else:
            return self.data_indices[self.fallback_name]