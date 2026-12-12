from itertools import product
import numpy as np
import skimage.util
import cv2


def patchify_with_stride(image, patch_size, base_sizes, flips, base_stride):
    patches = []
    image_indices = []
    base_sizes_ = []
    flips_ = []
    patch_indices = [0]
    num_grids = []
    pads = []
    strides = []

    # Pre-calculate base-sized images because resize is heavy calculation
    base_images = []
    for bs in base_sizes:
        scale_ratio = bs / max(image.shape)
        base_images.append(cv2.resize(image, (0, 0), fx=scale_ratio, fy=scale_ratio))

    # Generate N images
    image_idx = 0
    for base_image, (h_flip, v_flip) in product(base_images, flips):
        bs = base_image.shape
        # Flip image
        if h_flip and v_flip:
            base_image = cv2.flip(base_image, -1)
        elif h_flip:
            base_image = cv2.flip(base_image, 1)
        elif v_flip:
            base_image = cv2.flip(base_image, 0)

        it_y = range(patch_size[0] // base_stride[0])
        it_x = range(patch_size[1] // base_stride[1])

        # For each base image, get stacked grid
        for superposition_y_index, superposition_x_index in product(it_y, it_x):
            stride_t = superposition_y_index * base_stride[0]
            stride_l = superposition_x_index * base_stride[1]
            pad_t = 0
            pad_l = 0
            exceed_b = (base_image.shape[0] - stride_t) % patch_size[0]
            pad_b = (patch_size[0] - exceed_b) % patch_size[0]
            exceed_r = (base_image.shape[1] - stride_l) % patch_size[1]
            pad_r = (patch_size[1] - exceed_r) % patch_size[1]

            # Apply stride and pad
            current_image = base_image[stride_t:, stride_l:]
            current_image = np.pad(current_image,
                                   pad_width=((pad_t, pad_b), (pad_l, pad_r), (0, 0)),
                                   mode='constant')

            # Normalize coordinates
            stride = tuple([v / current_image.shape[0] for v in [stride_t, stride_l]])
            pad = tuple([v / current_image.shape[0] for v in [pad_t, pad_l, pad_b, pad_r]])

            # Patchify image
            p = skimage.util.view_as_blocks(current_image, tuple(patch_size + [3]))
            num_grid = p.shape[0], p.shape[1]
            p = np.resize(p, [p.shape[0] * p.shape[1]] + patch_size + [3])
            p = p.transpose([0, 3, 1, 2])

            # from .patchify_gpu import generate_cv2_transformation_matrix
            # temp_images = []
            # image_shape = current_image.shape[:2]
            # for i in range(num_grid[0]):
            #     for j in range(num_grid[1]):
            #         cx = j * patch_size[1] + patch_size[1] / 2
            #         cy = i * patch_size[0] + patch_size[0] / 2
            #         rotation_angle = 0  # Assuming no rotation for simplicity
            #         transformation_matrix = generate_cv2_transformation_matrix(
            #             patch_size, image_shape[:2], max(image_shape), cx, cy,
            #             False, v_flip, rotation_angle)
            #         _image = cv2.warpPerspective(current_image,
            #                                     transformation_matrix,
            #                                     patch_size[::-1],
            #                                     borderValue=(-1, -1, -1))
            #         temp_images.append(_image[None, :, :, :])
            # temp_p = np.concatenate(temp_images, axis=0).astype(np.float32).transpose([0, 3, 1, 2])
            # p = temp_p

            # Store current information
            patches.append(p)
            image_indices.append(image_idx)
            patch_indices.append(patch_indices[-1] + p.shape[0])
            num_grids.append(num_grid)
            pads.append(pad)
            strides.append(stride)
        base_sizes_.append(bs)
        flips_.append((h_flip, v_flip))
        image_idx += 1

    # Aggregate all informations
    patches = np.concatenate(patches, axis=0)
    patch_indices = patch_indices[1:-1]
    kwargs = {
        'image_indices': image_indices,
        'patch_indices': patch_indices,
        'base_sizes': base_sizes_,
        'flips': flips_,
        'num_grids': num_grids,
        'pads': pads,
        'strides': strides
    }
    return patches, kwargs


def unpatchify_with_stride(patches, target_size, **kwargs):
    patches = np.split(patches, kwargs['patch_indices'], axis=0)
    image_indices = kwargs['image_indices']
    flips = kwargs['flips']
    num_grids = kwargs['num_grids']
    pads = kwargs['pads']
    strides = kwargs['strides']
    intra_ensemble = kwargs['intra_ensemble'] if 'intra_ensemble' in kwargs else 'avg'
    inter_ensemble = kwargs['inter_ensemble'] if 'inter_ensemble' in kwargs else 'avg'

    agg_image = None
    agg_count = 0
    img_idx = -1
    cur_image = None
    cur_count = None

    def register_image():
        # Normalize image
        cur_image_ = cur_image / cur_count

        # Before register image, revert flip
        h_flip, v_flip = flips[img_idx]
        if h_flip and v_flip:
            cur_image_ = cv2.flip(cur_image_, -1)
        elif h_flip:
            cur_image_ = cv2.flip(cur_image_, 1)
        elif v_flip:
            cur_image_ = cv2.flip(cur_image_, 0)

        # Register
        if agg_image is None:
            agg_image_ = cur_image_
            agg_count_ = 1
        else:
            agg_image_ = agg_image

            # Fix one-pixel disparity
            if cur_image_.shape[0] < agg_image_.shape[0]:
                cur_image_ = cv2.resize(cur_image_, agg_image_.shape[::-1])
            elif cur_image.shape[0] > agg_image_.shape[0]:
                agg_image_ = cv2.resize(agg_image_, cur_image_.shape[::-1])

            # ensemble
            if inter_ensemble == 'avg':
                agg_image_ = agg_image_ + cur_image_
                agg_count_ = agg_count + 1
            elif inter_ensemble == 'max':
                agg_image_ = np.maximum(agg_image_, cur_image_)
                agg_count_ = agg_count
            else:
                raise ValueError('Unknown inter-ensemble type {}'.format(inter_ensemble))

        return agg_image_, agg_count_

    for p, i, stride, pad, g in zip(patches, image_indices, strides, pads, num_grids):
        # If image index is changed, register current image and reset it
        if i != img_idx:
            if cur_image is not None:
                agg_image, agg_count = register_image()
            # Reset
            img_idx = i
            cur_image, cur_count = None, None

        # Revert stacked patch into image
        p = np.resize(p, [g[0], g[1], p.shape[2], p.shape[3]])
        p = np.transpose(p, [0, 2, 1, 3])
        p = np.resize(p, [p.shape[0] * p.shape[1], p.shape[2] * p.shape[3]])

        # Calculate coordinate in dependent size
        pad_t, pad_l, pad_b, pad_r = [int(v * p.shape[0] + 0.5) for v in pad]
        stride_t, stride_l = [int(v * p.shape[0] + 0.5) for v in stride]

        # Strip off pad
        p = p[pad_t:p.shape[0]-pad_b, pad_l:p.shape[1]-pad_r]

        # There can be one-pixel disparity, if exists correct it
        if cur_image is not None:
            shape_diff = cur_image.shape[0] - stride_t != p.shape[0] or \
                         cur_image.shape[1] - stride_l != p.shape[1]
            if shape_diff:
                p = cv2.resize(p, (cur_image.shape[1] - stride_l, cur_image.shape[0] - stride_t))

        # Apply stride and aggregate
        if cur_image is None:
            cur_image = p
            cur_count = np.ones_like(cur_image)
        elif intra_ensemble == 'avg':
            cur_image[stride_t:, stride_l:] += p
            cur_count[stride_t:, stride_l:] += 1
        elif intra_ensemble == 'max':
            cur_image[stride_t:, stride_l:] = np.maximum(cur_image[stride_t:, stride_l:], p)
        else:
            raise ValueError('Unknown intra-ensemble type {}'.format(intra_ensemble))

    # Register last image
    agg_image, agg_count = register_image()

    # Resize to target_size and return
    r = target_size / max(agg_image.shape)
    agg_image = cv2.resize(agg_image, (0, 0), fx=r, fy=r)
    return agg_image / agg_count


def patchify_without_stride(image, base_sizes, flip_flags, patch_size):
    patches = []
    pads = []
    flips = []

    size_ratio = max(patch_size) / max(image.shape)
    patch_shape = int(round(image.shape[0] * size_ratio)), int(round(image.shape[1] * size_ratio))

    for base_size in base_sizes:
        patch = np.zeros(list(patch_shape)+[3], dtype=np.float32)

        size_ratio = base_size / max(image.shape)
        base_shape = int(round(image.shape[0] * size_ratio)), \
            int(round(image.shape[1] * size_ratio))
        base_image = cv2.resize(image, base_shape[::-1])

        pad_y = (patch_shape[0] - base_shape[0]) // 2
        pad_x = (patch_shape[1] - base_shape[1]) // 2
        pad = (pad_y / patch_shape[0], pad_x / patch_shape[1])

        if pad_x < 0 or pad_y < 0:
            assert pad_x < 0 and pad_y < 0
            patch[:, :] = base_image[-pad_y:-pad_y + patch_shape[0], -pad_x:-pad_x + patch_shape[1]]
        else:
            patch[pad_y:pad_y + base_shape[0], pad_x:pad_x + base_shape[1]] = base_image

        for flip in flip_flags:
            patch_flip = patch
            if flip[0]: patch_flip = np.fliplr(patch_flip)
            if flip[1]: patch_flip = np.flipud(patch_flip)
            patches.append(patch_flip[None, :, :].copy())
            flips.append(flip)
            pads.append(pad)
    patches = np.concatenate(patches, axis=0)
    patches = patches.transpose([0, 3, 1, 2])
    kwargs = {
        'pads': pads,
        'flips': flips
    }
    return patches, kwargs


def unpatchify_without_stride(patches, target_size, **kwargs):
    flips = kwargs['flips']
    pads = kwargs['pads']

    patches = np.squeeze(patches, axis=1)
    size_ratio = target_size / max(patches[0].shape)
    target_shape = int(round(patches[0].shape[0] * size_ratio)), \
        int(round(patches[0].shape[1] * size_ratio))

    for i, (patch, flip, pad) in enumerate(zip(patches, flips, pads)):

        if pad[0] < 0 or pad[1] < 0:
            assert pad[0] < 0 and pad[1] < 0
            pad_y = int(round(patch.shape[0] * -pad[0]))
            pad_x = int(round(patch.shape[1] * -pad[1]))
            base_image = np.zeros((patch.shape[1]+2*pad_y, patch.shape[0]+2*pad_x), dtype=np.float32)
            base_image[pad_y:patch.shape[0] + pad_y, pad_x:patch.shape[1] + pad_x] = patch
        else:
            pad_y = int(round(patch.shape[0] * pad[0]))
            pad_x = int(round(patch.shape[1] * pad[1]))
            base_image = patch[pad_y:patch.shape[0] - pad_y, pad_x:patch.shape[1] - pad_x]
        if flip[0]: base_image = np.fliplr(base_image)
        if flip[1]: base_image = np.flipud(base_image)

        base_image = cv2.resize(base_image, target_shape[::-1])
        if i == 0:
            agg_image = base_image.copy()
        else:
            agg_image += base_image.copy()

    agg_image /= len(patches)

    return agg_image


