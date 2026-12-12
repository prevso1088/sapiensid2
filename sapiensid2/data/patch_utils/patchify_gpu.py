import numpy as np
from skimage import transform as trans
import torch
from torch.nn import functional as F
from itertools import product

def cv2_param_to_torch_theta(cv2_tfms, image_width, image_height, output_width, output_height):
    # https://github.com/wuneng/WarpAffine2GridSample
    """4.Affine Transformation Matrix to theta"""
    assert cv2_tfms.ndim == 3  # N, 2, 3
    assert cv2_tfms.shape[1] == 2
    assert cv2_tfms.shape[2] == 3

    srcs = np.array([[0, 0], [0, 1], [1, 1]], dtype=np.float32)
    srcs = np.expand_dims(srcs, axis=0).repeat(cv2_tfms.shape[0], axis=0)
    dsts = np.matmul(srcs, cv2_tfms[:, :, :2].transpose(0, 2, 1)) + cv2_tfms[:, :, 2:3].transpose(0, 2, 1)

    # normalize to [-1, 1]
    srcs = srcs / np.array([[[image_width, image_height]]]) * 2 - 1
    dsts = dsts / np.array([[[output_width, output_height]]]) * 2 - 1

    thetas = []
    for src, dst in zip(srcs, dsts):
        theta = trans.estimate_transform("affine", src=dst, dst=src).params[:2]
        thetas.append(theta)
    thetas = np.stack(thetas, axis=0)
    thetas = torch.from_numpy(thetas).float()
    return thetas


def grid_sample_from_theta(inputs, thetas, out_height, out_width):
    assert inputs.ndim == 4
    # img_height, img_width = inputs.shape[2:]
    # thetas = cv2_param_to_torch_theta(matrix[:2, ][None, :, :], img_width, img_height, out_width, out_height)
    thetas = thetas.to(inputs.device)
    output_size = torch.Size((len(thetas), 3, out_height, out_width))
    grid = F.affine_grid(thetas, output_size, align_corners=True)
    # aligned = F.grid_sample(inputs + 1, grid, align_corners=True) - 1  # +1, -1 for making padding pixel 0
    aligned = F.grid_sample(inputs, grid, align_corners=True)  # padded pixel will be 0.5 (0 in [-1, 1] range)

    # from general_utils.img_utils import tensor_to_pil
    # vis = np.concatenate([(image * 255).astype('uint8'), new_img.astype('uint8')])

    return aligned


def generate_cv2_transformation_matrix(patch_size, original_shape, base_size, cx, cy,
                                       horizontal_flip, vertical_flip, rotation_angle):
    assert len(original_shape) == 2
    assert len(patch_size) == 2
    p_height, p_width = patch_size
    o_height, o_width = original_shape

    matrices = []

    # Define flip matrix
    flip_matrix = np.eye(3, dtype=np.float32)
    if horizontal_flip:
        flip_matrix = np.asarray([[-1, 0, o_width],
                                  [0, 1, 0],
                                  [0, 0, 1]], dtype=np.float32)
    if vertical_flip:
        vertical_flip_matrix = np.asarray([[1, 0, 0],
                                           [0, -1, o_height],
                                           [0, 0, 1]], dtype=np.float32)
        flip_matrix = np.matmul(vertical_flip_matrix, flip_matrix)

    matrices.append(flip_matrix)

    # Define translation matrix to move patch center to origin
    translation_matrix = np.asarray([[1, 0, -cx],
                                     [0, 1, -cy],
                                     [0, 0, 1]], dtype=np.float32)
    matrices.append(translation_matrix)

    # Define scaling matrix according to base size and aspect ratio
    base_size_ratio = base_size / max(original_shape)
    aspect_ratio = 1.0
    scaling_matrix = np.asarray([[base_size_ratio / aspect_ratio ** 0.5, 0, 0],
                                 [0, base_size_ratio * aspect_ratio ** 0.5, 0],
                                 [0, 0, 1]], dtype=np.float32)
    matrices.append(scaling_matrix)

    # flip_matrix = np.eye(3, dtype=np.float32)
    # if horizontal_flip:
    #     flip_matrix[0, 0] *= -1
    # if vertical_flip:
    #     flip_matrix[1, 1] *= -1

    # Define rotation matrix
    alpha = np.cos(np.deg2rad(rotation_angle))
    beta = np.sin(np.deg2rad(rotation_angle))
    rotation_matrix = np.asarray([[alpha, -beta, 0],
                                  [beta, alpha, 0],
                                  [0, 0, 1]], dtype=np.float32)
    matrices.append(rotation_matrix)

    # Define translation matrix to move patch center from origin
    revert_t_matrix = np.asarray([[1, 0, patch_size[1] / 2],
                                  [0, 1, patch_size[0] / 2],
                                  [0, 0, 1]], dtype=np.float32)
    matrices.append(revert_t_matrix)

    # Aggregate all transformation matrices
    matrix = np.eye(3)
    for m_ in matrices:
        matrix = np.matmul(m_, matrix)
    return matrix


def patchifying_matrix_with_stride(image_shape, patch_size, base_sizes, flips, base_stride):
    image_indices = []
    base_sizes_ = []
    flips_ = []
    patch_indices = [0]
    num_grids = []
    pads = []
    strides = []
    transformation_matrices = []

    # Pre-calculate base-sized images because resize is heavy calculation
    base_image_sizes = []
    for bs in base_sizes:
        scale_ratio = bs / max(image_shape)
        _base_image_size = (int(image_shape[0] * scale_ratio), int(image_shape[1] * scale_ratio), 3)
        base_image_sizes.append(_base_image_size)

    # Generate N images
    image_idx = 0
    for bs, (h_flip, v_flip) in product(base_image_sizes, flips):

        it_y = range(patch_size[0] // base_stride[0])
        it_x = range(patch_size[1] // base_stride[1])

        # For each base image, get stacked grid
        for superposition_y_index, superposition_x_index in product(it_y, it_x):
            stride_t = superposition_y_index * base_stride[0]
            stride_l = superposition_x_index * base_stride[1]
            pad_t = 0
            pad_l = 0
            exceed_b = (bs[0] - stride_t) % patch_size[0]
            pad_b = (patch_size[0] - exceed_b) % patch_size[0]
            exceed_r = (bs[1] - stride_l) % patch_size[1]
            pad_r = (patch_size[1] - exceed_r) % patch_size[1]

            # Apply stride and pad
            current_image_shape = (bs[0] - stride_t + pad_t + pad_b, bs[1] - stride_l + pad_l + pad_r)

            # Normalize coordinates
            stride = tuple([v / current_image_shape[0] for v in [stride_t, stride_l]])
            pad = tuple([v / current_image_shape[0] for v in [pad_t, pad_l, pad_b, pad_r]])

            # Calculate num_grid
            num_grid_y = (current_image_shape[0] - patch_size[0]) // patch_size[0] + 1
            num_grid_x = (current_image_shape[1] - patch_size[1]) // patch_size[1] + 1
            num_grid = (num_grid_y, num_grid_x)
            num_patches = num_grid[0] * num_grid[1]

            # Store current information
            image_indices.append(image_idx)
            patch_indices.append(patch_indices[-1] + num_patches)
            num_grids.append(num_grid)
            pads.append(pad)
            strides.append(stride)

            # Calculate transformation matrix for each patch
            # import skimage.util
            # p = skimage.util.view_as_blocks(current_image, tuple(patch_size + [3]))
            for i in range(num_grid[0]):
                for j in range(num_grid[1]):
                    cx = pad_l + stride_l + j * patch_size[1] + patch_size[1] / 2
                    cy = pad_t + stride_t + i * patch_size[0] + patch_size[0] / 2
                    cx = cx / max(bs) * max(image_shape)
                    cy = cy / max(bs) * max(image_shape)
                    rotation_angle = 0  # Assuming no rotation for simplicity
                    transformation_matrix = generate_cv2_transformation_matrix(
                        patch_size, image_shape, max(bs), cx, cy,
                        h_flip, v_flip, rotation_angle)
                    transformation_matrices.append(transformation_matrix)

        base_sizes_.append(bs)
        flips_.append((h_flip, v_flip))
        image_idx += 1

    # Aggregate all informations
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
    transformation_matrices = np.stack(transformation_matrices, axis=0)
    return transformation_matrices, kwargs



def patchifying_matrix_without_stride(image_shape, patch_size, base_sizes, flips):
    image_indices = []
    base_sizes_ = []
    flips_ = []
    patch_indices = [0]
    num_grids = []
    pads = []
    strides = []
    transformation_matrices = []

    # Pre-calculate base-sized images because resize is heavy calculation
    base_image_sizes = []
    for bs in base_sizes:
        scale_ratio = bs / max(image_shape)
        _base_image_size = (int(image_shape[0] * scale_ratio), int(image_shape[1] * scale_ratio), 3)
        base_image_sizes.append(_base_image_size)

    # Generate N images
    image_idx = 0
    for bs, (h_flip, v_flip) in product(base_image_sizes, flips):

        stride_t = 0
        stride_l = 0
        pad_t = 0
        pad_l = 0
        exceed_b = (bs[0] - stride_t) % patch_size[0]
        pad_b = (patch_size[0] - exceed_b) % patch_size[0]
        exceed_r = (bs[1] - stride_l) % patch_size[1]
        pad_r = (patch_size[1] - exceed_r) % patch_size[1]

        # Apply stride and pad
        current_image_shape = (bs[0] - stride_t + pad_t + pad_b, bs[1] - stride_l + pad_l + pad_r)

        # Normalize coordinates
        stride = tuple([v / current_image_shape[0] for v in [stride_t, stride_l]])
        pad = tuple([v / current_image_shape[0] for v in [pad_t, pad_l, pad_b, pad_r]])

        # Calculate num_grid
        num_grid_y = (current_image_shape[0] - patch_size[0]) // patch_size[0] + 1
        num_grid_x = (current_image_shape[1] - patch_size[1]) // patch_size[1] + 1
        num_grid = (num_grid_y, num_grid_x)
        num_patches = num_grid[0] * num_grid[1]

        # Store current information
        image_indices.append(image_idx)
        patch_indices.append(patch_indices[-1] + num_patches)
        num_grids.append(num_grid)
        pads.append(pad)
        strides.append(stride)

        # Calculate transformation matrix for each patch
        # import skimage.util
        # p = skimage.util.view_as_blocks(current_image, tuple(patch_size + [3]))
        cx = bs[1] / 2
        cy = bs[0] / 2
        cx = cx / max(bs) * max(image_shape)
        cy = cy / max(bs) * max(image_shape)
        rotation_angle = 0  # Assuming no rotation for simplicity
        transformation_matrix = generate_cv2_transformation_matrix(
            patch_size, image_shape, max(bs), cx, cy,
            h_flip, v_flip, rotation_angle)
        transformation_matrices.append(transformation_matrix)

    base_sizes_.append(bs)
    flips_.append((h_flip, v_flip))
    image_idx += 1

    # Aggregate all informations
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
    transformation_matrices = np.stack(transformation_matrices, axis=0)
    return transformation_matrices, kwargs
