import os
import torch 
import numpy as np 
import pandas as pd 
from glob import glob 

from PIL import Image

from imgaug import SegmentationMapsOnImage as SegMapsImg
import imgaug.augmenters as iaa
from imgaug.augmenters import Augmenter

from torch.utils.data import Dataset

from functools import partial

from dataloaders.dataset_util import get_erode_mask



def gt_mask_read(path):
    gt_mask = np.asarray(Image.open(path).convert('L')).astype(np.uint8) / 255.
    assert gt_mask.ndim == 2
    gt_disc = gt_mask.copy()
    gt_disc[gt_disc != 0] = 1
    gt_cup = gt_mask.copy()
    gt_cup[gt_cup != 1.] = 0
    gt_mask = np.stack((gt_disc, gt_cup), axis=0)
    return gt_mask.astype(np.uint8)

def base_apply_augs(sample, aug):
    image, _mask = sample['image'], sample['train_mask']
    image = aug(image=image)
    mask_disc, mask_cup = SegMapsImg(_mask[0], shape=_mask.shape[1:]), SegMapsImg(_mask[1], shape=_mask.shape[1:])
    mask_disc, mask_cup = aug(segmentation_maps=mask_disc).get_arr(), aug(segmentation_maps=mask_cup).get_arr()
    sample['image'] = image
    sample['train_mask'] = np.stack((mask_disc, mask_cup), axis=0)
    if 'gt_mask' in sample:
        gt_disc = SegMapsImg(sample['gt_mask'][0], shape=sample['gt_mask'].shape[1:])
        gt_cup =  SegMapsImg(sample['gt_mask'][1], shape=sample['gt_mask'].shape[1:])
        gt_disc, gt_cup = aug(segmentation_maps=gt_disc).get_arr(), aug(segmentation_maps=gt_cup).get_arr()
        sample['gt_mask'] = np.stack((gt_disc, gt_cup), axis=0)
    if 'annos' in sample:
        trans_annos = []
        for idx in range(len(sample['annos'])):
            anno_disc = SegMapsImg(sample['annos'][idx][0], shape=sample['annos'][idx].shape[1:])
            anno_cup =  SegMapsImg(sample['annos'][idx][1], shape=sample['annos'][idx].shape[1:])
            anno_disc, anno_cup = aug(segmentation_maps=anno_disc).get_arr(), aug(segmentation_maps=anno_cup).get_arr()
            trans_annos.append(np.stack((anno_disc, anno_cup), axis=0))
        sample['annos'] = np.stack(trans_annos, axis=0)
    return sample

def apply_w2s_augs(sample, weak_aug, strong_aug, norm):
    image, _mask = sample['image'], sample['train_mask']
    # import pdb; pdb.set_trace()
    w_image = weak_aug(image=image)
    sample['image'] = norm(image=w_image)
    s_image = strong_aug(image=w_image)
    sample['strong_image'] = norm(image=s_image)

    mask_disc, mask_cup = SegMapsImg(_mask[0], shape=_mask.shape[1:]), SegMapsImg(_mask[1], shape=_mask.shape[1:])
    mask_disc, mask_cup = weak_aug(segmentation_maps=mask_disc).get_arr(), weak_aug(segmentation_maps=mask_cup).get_arr()
    sample['train_mask'] = np.stack((mask_disc, mask_cup), axis=0)
    if 'gt_mask' in sample:
        gt_disc = SegMapsImg(sample['gt_mask'][0], shape=sample['gt_mask'].shape[1:])
        gt_cup =  SegMapsImg(sample['gt_mask'][1], shape=sample['gt_mask'].shape[1:])
        gt_disc, gt_cup = weak_aug(segmentation_maps=gt_disc).get_arr(), weak_aug(segmentation_maps=gt_cup).get_arr()
        sample['gt_mask'] = np.stack((gt_disc, gt_cup), axis=0)
    if 'annos' in sample:
        trans_annos = []
        for idx in range(len(sample['annos'])):
            anno_disc = SegMapsImg(sample['annos'][idx][0], shape=sample['annos'][idx].shape[1:])
            anno_cup =  SegMapsImg(sample['annos'][idx][1], shape=sample['annos'][idx].shape[1:])
            anno_disc, anno_cup = weak_aug(segmentation_maps=anno_disc).get_arr(), weak_aug(segmentation_maps=anno_cup).get_arr()
            trans_annos.append(np.stack((anno_disc, anno_cup), axis=0))
        sample['annos'] = np.stack(trans_annos, axis=0)

    return sample


class RIGADatasetPU(Dataset):
    def __init__(self, root, data_csv, split='test', consensus_label=False, load_anno_masks=False, 
            erode_mask=False, erode_prop=0.1, use_cc_prior=False, u_exclude_pos=True, num_valid=None, 
            reshaper=None, normalization=None, augmentations=None, strong_augs=None, 
        ):

        super(RIGADatasetPU, self).__init__()

        datal_path = os.path.join(root, data_csv)
        assert os.path.exists(datal_path), f"File {datal_path} not exists. "
        df = pd.read_csv(datal_path)
        datalist = []
        for _, row in df.iterrows():
            if row['stage'] != split:
                continue
            index = row['data index']
            image_path = os.path.join(root, row['image path'])
            pu_path = os.path.join(root, row['pu path'])
            gt_path = os.path.join(root, row['gt path'])
            anno_paths = glob(os.path.join(root, row['gt path'].replace('FinalLabel', 'Rater*')))
            anno_paths.sort()
            line = [index, image_path, pu_path, gt_path, anno_paths]
            datalist.append(line)
        
        if num_valid is not None:
            datalist = datalist[:num_valid]

        self.dataset = datalist
        # self.split = split
        self.consensus_label = consensus_label
        
        self.erode_mask = erode_mask
        self.erode_prop = (erode_prop,) * 2
        self.use_cc_prior = use_cc_prior
        self.u_exclude_pos = u_exclude_pos
        # import pdb; pdb.set_trace()

        self._augmentations = iaa.Noop()
        self._reshaper = iaa.Noop()
        self._normalization = iaa.Noop()

        if augmentations is not None:
            self._augmentations = augmentations
        if reshaper is not None:
            self._reshaper = reshaper
        if normalization is not None:
            self._normalization = normalization

        # self._strong_aug = None
        # if strong_augs is not None:
        self._strong_aug = strong_augs

        self.load_anno_masks = load_anno_masks


    def __getitem__(self, index):
        case_id, image, pu, gt, annos = self.dataset[index]
        image = Image.open(image).convert('RGB')
        image = np.asarray(image).astype(np.uint8)
        
        if self.consensus_label:
            train_mask = np.load(pu).astype(np.uint8)
        else:
            train_mask = gt_mask_read(gt)
        
        if self.load_anno_masks:
            anno_masks = [gt_mask_read(anno) for anno in annos]

        gt_mask = gt_mask_read(gt)

        if self.erode_mask:
            # fn = partial(get_erode_mask, y_prop=self.erode_prop[0], x_prop=self.erode_prop[1])
            fn = partial(get_erode_mask, erode_prop=self.erode_prop)
            mask_disc, mask_cup = fn(train_mask[0]), fn(train_mask[1])
            train_mask = np.stack((mask_disc, mask_cup), axis=0)

        sample = {
                'image': image, 
                'train_mask': train_mask, 
                'gt_mask': gt_mask, 
                'index': np.asarray([index]), 
                'case_id': case_id
            }
        if self.load_anno_masks:
            sample['annos'] = anno_masks
        
        if self._strong_aug is not None:
            waug_det = iaa.Sequential([self._reshaper, self._augmentations]).to_deterministic()
            saug_det = self._strong_aug.to_deterministic()
            sample = apply_w2s_augs(sample, waug_det, saug_det, self._normalization)
        else:
            aug = iaa.Sequential([self._reshaper, self._augmentations, self._normalization])
            aug_det = aug.to_deterministic()
            sample = base_apply_augs(sample, aug_det)

        # if self.use_cc_prior: 
        if self.u_exclude_pos:
            numer = sample['gt_mask'].sum((-2, -1)) - sample['train_mask'].sum((-2, -1))
            denom = np.prod(sample['train_mask'].shape[1:]) - sample['train_mask'].sum((-2, -1))
        else:
            numer = sample['gt_mask'].sum((-2, -1))
            denom = np.prod(sample['train_mask'].shape[1:])
        case_control_prior = numer / (denom + 1e-12) 
        sample['training_priors'] = case_control_prior
        
        return sample
 
    def __len__(self):
        return len(self.dataset)


    @staticmethod
    def collate_fn(data):
        out = dict()
        for k in data[0].keys():
            # if k == 'image':
            if k in ['image', 'strong_image']:
                out[k] = torch.stack([ torch.from_numpy( np.rollaxis(data[i][k], -1) ).float() for i in range(len(data)) ], dim=0)
            elif k in ['mask', 'pu_mask', 'gt_mask', 'index', 'train_mask', 'annos']:
                out[k] = torch.stack([ torch.from_numpy( data[i][k] ).long() for i in range(len(data)) ], dim=0)
            elif k == 'training_priors':
                out[k] = torch.stack([ torch.from_numpy( data[i][k] ).float() for i in range(len(data))], dim=0)
            else:
                out[k] = [data[i][k] for i in range(len(data))]
        return out

    

class RIGANormalize(Augmenter):
    def __init__(self, mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225], name=None, random_state=None):
        super(RIGANormalize, self).__init__(name=name, random_state=random_state)
        self.mean = mean
        self.std = std
        self.n_chans = len(self.mean)

    def _augment_images(self, images, random_state, parents, hooks):
        nb_images = len(images)
        for i in range(nb_images):
            if (images[i].dtype == np.uint8):
                images[i] = images[i] / 255.
            assert images[i].max() <= 1. and self.n_chans == 3
            images[i] = [(images[i][..., c] - self.mean[c]) / self.std[c] for c in range(self.n_chans)]
            images[i] = np.moveaxis(np.array(images[i]), 0, -1)
            # images[i] = np.asarray(images[i])
            images[i] = images[i].astype(float)
        return images

    def _augment_segmentation_maps(self, segmaps, random_state, parents, hooks):
        return segmaps

    def _augment_keypoints(self, keypoints_on_images, random_state, parents,
                           hooks):
        return keypoints_on_images

    def _augment_heatmaps(self, heatmaps, random_state, parents, hooks):
        return heatmaps

    def get_parameters(self):
        return [self.mean, self.std]


class Rescale(Augmenter):
    def __init__(self,
                 min_=[0., 0., 0.],
                 max_=[1., 1., 1.],
                 name=None,
                 random_state=None):
        super(Rescale, self).__init__(name=name, random_state=random_state)
        self.min_ = min_
        self.max_ = max_

    def _augment_images(self, images, random_state, parents, hooks):
        nb_images = len(images)
        for i in range(nb_images):
            if (images[i].dtype == np.uint8):
                images[i] = images[i] / 255
            n_chans = 1 if images[i].ndim == 2 else images[i].shape[-1]
            # assert images[i].max() > 1 and n_chans == 3
            assert images[i].max() <= 1. and n_chans == 3
            images[i] = [(images[i][..., c] - self.min_[c]) / (self.max_[c] - self.min_[c]) for c in range(n_chans)]
            images[i] = np.moveaxis(np.array(images[i]), 0, -1)
            images[i] = images[i].astype(float)
        return images

    def _augment_segmentation_maps(self, segmaps, random_state, parents, hooks):
        return segmaps

    def _augment_keypoints(self, keypoints_on_images, random_state, parents,
                           hooks):
        return keypoints_on_images

    def _augment_heatmaps(self, heatmaps, random_state, parents, hooks):
        return heatmaps

    def get_parameters(self):
        return [self.min_, self.max_]

def make_normalizer(arg):
    normalizer = iaa.Noop()
    if isinstance(arg, iaa.Augmenter):
        normalizer = arg
    elif isinstance(arg, str):
        if arg not in ['rescale', 'std']:
            raise ValueError
        if arg == 'std':
            normalizer = RIGANormalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        elif arg == 'rescale':
            normalizer = Rescale(min_=[0., 0., 0.], max_=[1., 1., 1.],)
        else:
            raise NotImplementedError
    return normalizer


def make_data_aug(
    aug_blur_color_low=100, aug_blur_color_high=150, aug_blur_space_low=100, aug_blur_space_high=150, 
    aug_gamma_low=1.0, aug_gamma_high=2.0, aug_noise=0.06, aug_scale=0.3, phase=2):
    assert phase in ["train", "test"]
    transf = iaa.Sequential([
        iaa.OneOf([
            iaa.BilateralBlur(d=8,
                              sigma_color=(aug_blur_color_low, aug_blur_color_high),
                              sigma_space=(aug_blur_space_low, aug_blur_space_high)),
            iaa.AdditiveGaussianNoise(scale=(0, aug_noise * 255)),
            iaa.GammaContrast((aug_gamma_low, aug_gamma_high))
        ]), 
        iaa.Flipud(p=0.5),
        iaa.Fliplr(p=0.5),
        iaa.Rot90((1, 3))
    ])
    if phase == 'test':
        return iaa.Noop()

    return transf

def make_w2s_aug(aug_blur_color_low=100, aug_blur_color_high=150, aug_blur_space_low=100, aug_blur_space_high=150, 
                 aug_gamma_low=1.0, aug_gamma_high=2.0, aug_noise=0.06, aug_scale=0.3):
    
    w_transf = iaa.Sequential([
        iaa.Flipud(p=0.5),
        iaa.Fliplr(p=0.5),
        iaa.Rot90((1, 3))
    ])
    s_transf = iaa.Sequential([
        iaa.OneOf([
            iaa.BilateralBlur(d=8,
                            sigma_color=(aug_blur_color_low, aug_blur_color_high),
                            sigma_space=(aug_blur_space_low, aug_blur_space_high)),
            iaa.AdditiveGaussianNoise(scale=(0, aug_noise * 255)),
            iaa.GammaContrast((aug_gamma_low, aug_gamma_high))
        ]), 
    ])

    return w_transf, s_transf
