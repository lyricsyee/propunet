"""
This implementation is borrowed from SSL4MIS: https://github.com/HiLab-git/SSL4MIS.git
"""

import torch.nn as nn 
from networks.unet import InjectionUNet
from networks.encoder import ConvEncoder, ConvEncoder3D
from networks.propunet import ProPUNet
from networks.unet_3D import PU_UNet_3D
from networks.vnet import PUVNet

from functools import partial


def net_factory(backbone="unet", mode="train", is_prob=False, in_chns=1, class_num=4, patch_size=(128, 128), feature_chns=16, 
                inject_dim=0, num_1x1_conv=3, lbs_head=False, lat_enc_depth=4, normalization="batchnorm"):

    assert mode in ["train", "test"]
    has_dropout = True if mode == "train" or is_prob else False
    kwargs = dict(has_dropout=has_dropout)

    twod_net = ["unet",]
    threed_net = ["unet_3D", "pu_unet_3D", "vnet", "pu_vnet"]
    assert backbone in twod_net or backbone in threed_net

    if normalization == "batchnorm": 
        norm_op = nn.BatchNorm2d if backbone in twod_net else nn.BatchNorm3d
    elif normalization == "instancenorm":
        norm_op = nn.InstanceNorm2d if backbone in twod_net else nn.InstanceNorm3d
    else:
        raise NotImplementedError
    
    if backbone in twod_net:
        EncodeModel = partial(ConvEncoder, norm_op=nn.InstanceNorm2d, activation_op=nn.LeakyReLU)
    else:
        EncodeModel = partial(ConvEncoder3D, norm_op=norm_op, activation_op=nn.ReLU)

    if backbone == "unet":
        backbone = InjectionUNet(in_chns, class_num, lbs_head=lbs_head, inject_dim=inject_dim, num_1x1_conv=num_1x1_conv, feature_chns=feature_chns, has_dropout=has_dropout)
    elif backbone == "pu_unet_3D":
        backbone = PU_UNet_3D(in_chns, class_num, False, inject_dim, num_1x1_conv, feature_chns, normalization=normalization, **kwargs)
    elif backbone == "pu_vnet":
        kwargs.update(dict(normalization=normalization, has_residual=False))
        backbone = PUVNet(in_chns, class_num, lbs_head, inject_dim, num_1x1_conv, feature_chns, **kwargs)
    else:
        raise NotImplementedError

    if is_prob:
        prob_kwargs = dict(num_feature_maps=feature_chns, block_depth=2, depth=lat_enc_depth, norm_depth=lat_enc_depth) 
        prior_net = EncodeModel(in_chns=in_chns, out_chns=inject_dim*2, input_size=patch_size, **prob_kwargs)
        posterior_net = EncodeModel(in_chns=in_chns+class_num*2, out_chns=inject_dim*2, input_size=patch_size, **prob_kwargs)
        model = ProPUNet(backbone, prior_net, posterior_net)
    else:
        model = backbone

    return model.cuda()

