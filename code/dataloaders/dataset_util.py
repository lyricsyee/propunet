import numpy as np 
import cv2
import math

import itertools
from torch.utils.data.sampler import Sampler

import skimage.measure as measure

def get_erode_mask(binary_mask, erode_prop=(0.1, 0.1), kernel_size=None):
    new_mask = np.zeros_like(binary_mask)
    if kernel_size is None:
        label, num = measure.label(binary_mask, connectivity=2, return_num=True)
        # if num > 1:
        #     import pdb; pdb.set_trace()

        for idx in range(1, num+1):
            comp = (label == idx).astype(np.uint8)
            yy, xx = np.where(comp)
            y_length = yy.max() - yy.min() + 1
            x_length = xx.max() - xx.min() + 1
            y_kernel = max(1, math.ceil(erode_prop[0] * y_length))
            x_kernel = max(1, math.ceil(erode_prop[1] * x_length))
            kernel = np.ones((y_kernel, x_kernel), dtype=np.uint8)
            erode_comp = cv2.erode(comp, kernel, 1)
            new_mask[erode_comp!=0] = 1
    return new_mask


def back_get_erode_mask(binary_mask, erode_prop=(0.1, 0.1), kernel_size=None):
    """
    binary_mask
    erode_prop: y, x
    """
    if kernel_size is None:        
        x_min_kernel, y_min_kernel = 1, 1
        binary_mask = binary_mask.astype(np.uint8)
        x_inds, y_inds = np.where(binary_mask.sum(axis=0))[0], np.where(binary_mask.sum(axis=1))[0]

        if len(x_inds) == 0:
            x_length = 0
        else:
            x_min, x_max = x_inds[[0, -1]]
            x_length = x_max - x_min + 1
        if len(y_inds) == 0:
            y_length = 0
        else:
            y_min, y_max = y_inds[[0, -1]]
            y_length = y_max - y_min + 1
            
        y_kernel = max(y_min_kernel, math.ceil(erode_prop[0] * y_length))
        x_kernel = max(x_min_kernel, math.ceil(erode_prop[1] * x_length))
        kernel = np.ones((y_kernel, x_kernel), dtype=np.uint8)
    else:
        assert isinstance(kernel_size, (tuple, list))
        kernel = np.ones(kernel_size, dtype=np.uint8)
    new_mask = cv2.erode(binary_mask, kernel, 1)
    return new_mask