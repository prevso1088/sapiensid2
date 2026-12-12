from functools import partial
from itertools import product

import numpy as np
import torch

from .patch_utils.patchify import (patchify_with_stride, unpatchify_with_stride,
                                   patchify_without_stride, unpatchify_without_stride)
from .patch_utils.patchify_gpu import (patchifying_matrix_with_stride,
                                       patchifying_matrix_without_stride,
                                       cv2_param_to_torch_theta,
                                       grid_sample_from_theta)


class PatchAugmenterEval():

    def __init__(self, options):
        self._patch_size = options.image_size
        self._base_size = options.patch_eval.base_size
        self._base_stride = options.patch_eval.stride

        if self._base_stride is None:
            self._patchify = patchify_without_stride
            self._unpatchify = unpatchify_without_stride
        else:
            self._patchify = patchify_with_stride
            self._unpatchify = unpatchify_with_stride
            if self._patch_size[0] % self._base_stride[0] > 0 or \
                    self._patch_size[1] % self._base_stride[1] > 0:
                raise ValueError('Stride must be divisible by patch_size')

        flips = [{False, f} for f in options.patch_eval.flip]
        self._flip = sorted(product(*flips))

        self.grid_sample_from_theta = grid_sample_from_theta


    def _input_preprocess(self, image):
        return image

    def _input_normalization(self, image):
        # Normalization
        image -= 0.5
        image /= 0.5
        return image

    def augment(self, pil_image):
        image = np.array(pil_image)
        image = image.astype(np.float32) / np.iinfo(image.dtype).max

        # Photometric process
        image = self._input_preprocess(image)

        # Input normalization
        image = self._input_normalization(image)

        # Patchify image
        if self._base_stride is not None:
            patches, reverse_kwargs = self._patchify(image,
                                                     self._patch_size,
                                                     self._base_size,
                                                     self._flip,
                                                     self._base_stride)

        else:
            patches, reverse_kwargs = self._patchify(image,
                                                     self._base_size,
                                                     self._flip,
                                                     self._patch_size)

        # Define reverse function
        reverse_func = partial(self._unpatchify, **reverse_kwargs)

        retval = {
            'image': torch.from_numpy(patches),
            'reverse_func': reverse_func,
        }
        return retval


    def augment_gpu(self, input_tensor):
        if self._base_stride is not None:
            assert input_tensor.ndim == 4
            assert input_tensor.shape[0] == 1
            image_shape = input_tensor.shape[2:]
            transformation_matrices, reverse_kwargs = patchifying_matrix_with_stride(image_shape,
                                                                                     self._patch_size,
                                                                                     self._base_size,
                                                                                     self._flip,
                                                                                     self._base_stride)
            output_height, output_width = self._patch_size
            image_height, image_width = image_shape
            thetas = cv2_param_to_torch_theta(transformation_matrices[:, :2], image_width, image_height, output_width, output_height)
            n = thetas.shape[0]
            patches = grid_sample_from_theta(input_tensor.repeat(n, 1, 1, 1), thetas, output_height, output_width)
        else:
            assert input_tensor.ndim == 4
            assert input_tensor.shape[0] == 1
            image_shape = input_tensor.shape[2:]
            transformation_matrices, reverse_kwargs = patchifying_matrix_without_stride(image_shape,
                                                                                        self._patch_size,
                                                                                        self._base_size,
                                                                                        self._flip)
            output_height, output_width = self._patch_size
            image_height, image_width = image_shape
            thetas = cv2_param_to_torch_theta(transformation_matrices[:, :2], image_width, image_height, output_width, output_height)
            n = thetas.shape[0]
            patches = grid_sample_from_theta(input_tensor.repeat(n, 1, 1, 1), thetas, output_height, output_width)
        reverse_func = partial(unpatchify_with_stride, **reverse_kwargs)

        retval = {
            'image': patches,
            'reverse_func': reverse_func,
            'transformation_matrices': transformation_matrices,
            'thetas': thetas
        }
        return retval
