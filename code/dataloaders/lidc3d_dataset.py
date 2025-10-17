import os
import torch 
import numpy as np 
import pandas as pd 
from glob import glob 
from os.path import join as pjoin
import random, math

# import logging
from torch.utils.data import Dataset

from copy import deepcopy
from functools import partial 

from dataloaders.dataset_util import get_erode_mask

class LIDC3DDatasetPU(Dataset):
    def __init__(self, root, split="test", consensus_label=False, load_anno_masks=False, 
                 erode_mask=False, erode_prop=0.1, use_cc_prior=False, u_exclude_pos=True, 
                 transforms=None
        ):
        super(LIDC3DDatasetPU, self).__init__()

        self.root = root
        self.consensus_label = consensus_label
        self.load_anno_masks = load_anno_masks
        self.erode_mask = erode_mask
        self.erode_prop = (erode_prop,) * 2     # erode x,y patch
        self.use_cc_prior = use_cc_prior
        self.u_exclude_pos = u_exclude_pos

        self.transforms = transforms

        if not isinstance(split, (list, tuple)):
            split = (split, )

        datalist = []
        for spt in split:
            with open(pjoin(root, f"{spt}.list"), "r") as f:
                dt_l = f.readlines()
                cur_list = [it_.replace("\n", "") for it_ in dt_l]
                # cur_list.sort()
            datalist += cur_list
        self.dataset = datalist

    def __getitem__(self, index):
        nod_id = self.dataset[index]
        image = np.load(pjoin(self.root, nod_id, "image.npy"))
        gt_mask = np.load(pjoin(self.root, nod_id, "gt.npy"))

        if self.consensus_label:
            train_mask = np.load(pjoin(self.root, nod_id, "pu.npy"))
        else:
            train_mask = np.load(pjoin(self.root, nod_id, "gt.npy"))

        if self.load_anno_masks:
            annofs = glob(pjoin(self.root, nod_id, "anno*.npy"))
            annofs.sort()
            anno_masks = np.stack([np.load(an) for an in annofs], axis=0)   # NumAnno, D, H, W 

        if self.erode_mask:
            fn = partial(get_erode_mask, erode_prop=self.erode_prop)
            train_mask = np.stack([fn(_p) if (_p).sum() > 0 else _p for _p in train_mask], axis=0)

        sample = {
            "image": image, 
            "train_mask": train_mask, 
            "gt_mask": gt_mask, 
            "index": np.asarray([index]), 
            "case_id": nod_id
        }
        if self.load_anno_masks:
            sample["annos"] = anno_masks
        if self.transforms is not None:
            sample = self.transforms(sample)

        # if self.use_cc_prior:
        if self.u_exclude_pos:
            numer = sample['gt_mask'].sum(axis=(-3,-2,-1)) - sample['train_mask'].sum(axis=(-3,-2,-1))
            denom = np.prod(sample['train_mask'].shape[1:]) - sample['train_mask'].sum(axis=(-3,-2,-1))
        else:
            numer = sample['gt_mask'].sum(axis=(-3,-2,-1))
            denom = np.prod(sample['train_mask'].shape[1:])
        case_control_prior = numer / (denom + 1e-12) 
        sample['training_priors'] = case_control_prior
        return sample


    def __len__(self):
        return len(self.dataset)



class LIDCNormalize(object):
    def __init__(self, bound=[-1000, 400], cover=[0.0, 1.0]):
        self.minbound = min(bound)
        self.maxbound = max(bound)
        self.target_min = min(cover)
        self.target_max = max(cover)

    def __call__(self, x):
        x = x.astype(float)
        out = (x - self.minbound) / (self.maxbound - self.minbound)
        out[out>self.target_max] = self.target_max
        out[out<self.target_min] = self.target_min
        return out
    

class Generate3DSegNodules(object):
    def __init__(self, patch_size=(64, 96, 96), crop_method='center', bound=[-1000, 400], cover=[0.0, 1.0]):
        if not isinstance(patch_size, (tuple, list)):
            raise NotImplementedError
        self.patch_size = patch_size
        if crop_method == 'center':
            self.aug = None
        elif crop_method == 'random':
            self.aug = [RandomFlip(), RandomRotation()]
            self.aug_params = [(random.random() < 0.5, random.random() < 0.5), random.randint(0, 3)]
        else:
            raise NotImplementedError
        self.norm_values = LIDCNormalize(bound=bound, cover=cover)

    def __call__(self, sample):
        image = sample["image"]
        train_mask = sample["train_mask"]
        gt_mask = sample["gt_mask"]

        z, y, x = np.asarray(image.shape)
        image = self.norm_values(image) 

        start_z = (z - self.patch_size[0]) // 2
        start_y = (y - self.patch_size[1]) // 2
        start_x = (x - self.patch_size[2]) // 2

        # import pdb; pdb.set_trace()
        if self.aug is not None:
            start_z += random.randint(-start_z//4, start_z//4)
            start_y += random.randint(-start_y//4, start_y//4)
            start_x += random.randint(-start_x//4, start_x//4)

        image = image[start_z:start_z+self.patch_size[0], start_y:start_y+self.patch_size[1], start_x:start_x+self.patch_size[2]]
        train_mask = train_mask[start_z:start_z+self.patch_size[0], start_y:start_y+self.patch_size[1], start_x:start_x+self.patch_size[2]]
        gt_mask = gt_mask[start_z:start_z+self.patch_size[0], start_y:start_y+self.patch_size[1], start_x:start_x+self.patch_size[2]]
        if "annos" in sample:
            annos = sample["annos"][:, start_z:start_z+self.patch_size[0], start_y:start_y+self.patch_size[1], start_x:start_x+self.patch_size[2]]

        if self.aug is not None:
            aug_params = [(random.random() < 0.5, random.random() < 0.5, random.random() < 0.5), random.randint(0, 3)]
            for idx, aug in enumerate(self.aug):
                image = aug(image, aug_params[idx])
                train_mask = aug(train_mask, aug_params[idx])
                gt_mask = aug(gt_mask, aug_params[idx])
                if "annos" in sample:
                    annos = aug(annos, aug_params[idx])

        trans_sample = {k : v for k, v in sample.items() if k not in ["image", "train_mask", "gt_mask", "annos"]}
        trans_sample["image"] = torch.from_numpy(image[None, ...].astype(np.float32).copy())
        trans_sample["train_mask"] = torch.from_numpy(train_mask[None, ...].copy()).long()
        trans_sample["gt_mask"] = torch.from_numpy(gt_mask[None, ...].copy()).long()
        if "annos" in sample:
            train_mask["annos"] = torch.from_numpy(annos[None].copy()).long()
        return trans_sample
        


class RandomFlip(object):
    def __call__(self, patch, param):
        # (z_flip, y_flip, x_flip) -> (x_flip, y_flip, z_flip)
        for idx, sign in enumerate(reversed(param)):    
            if sign:
                patch = np.flip(patch, axis=-(idx+1))
        return patch

class RandomRotation(object):
    def __call__(self, patch, param):
        axial_rot_num = param
        patch = np.rot90(patch, k=axial_rot_num, axes=(-2, -1))
        return patch