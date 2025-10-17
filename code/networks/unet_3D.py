# -*- coding: utf-8 -*-
"""
An implementation of the 3D U-Net paper:
     Özgün Çiçek, Ahmed Abdulkadir, Soeren S. Lienkamp, Thomas Brox, Olaf Ronneberger:
     3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation.
     MICCAI (2) 2016: 424-432
Note that there are some modifications from the original paper, such as
the use of batch normalization, dropout, and leaky relu here.
The initial implementation is borrowed from: https://github.com/ozan-oktay/Attention-Gated-Networks

The current code is borrowed from SSL4MIS: https://github.com/HiLab-git/SSL4MIS.git
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from networks.networks_other import init_weights
from networks.networks_utils import OutputHead

class UnetConv3(nn.Module):
    def __init__(self, in_size, out_size, normalization="batchnorm", kernel_size=(3,3,1), padding_size=(1,1,0), init_stride=(1,1,1)):
        super(UnetConv3, self).__init__()

        if normalization == "batchnorm":
            norm_op = nn.BatchNorm3d
        elif normalization == "instancenorm":
            norm_op = nn.InstanceNorm3d
        else:
            norm_op = nn.Identity
            raise NotImplementedError
        
        self.conv1 = nn.Sequential(nn.Conv3d(in_size, out_size, kernel_size, init_stride, padding_size),
                                   norm_op(out_size), 
                                   nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv3d(out_size, out_size, kernel_size, 1, padding_size),
                                   norm_op(out_size),
                                   nn.ReLU(inplace=True),)

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, inputs):
        outputs = self.conv1(inputs)
        outputs = self.conv2(outputs)
        return outputs
    

class UnetUp3_CT(nn.Module):
    def __init__(self, in_size, out_size, normalization="batchnorm"):
        super(UnetUp3_CT, self).__init__()
        self.conv = UnetConv3(in_size + out_size, out_size, normalization, kernel_size=(3,3,3), padding_size=(1,1,1))
        self.up = nn.Upsample(scale_factor=(2, 2, 2), mode='trilinear', align_corners=True)

        # initialise the blocks
        for m in self.children():
            if m.__class__.__name__.find('UnetConv3') != -1: continue
            init_weights(m, init_type='kaiming')

    def forward(self, inputs1, inputs2):
        outputs2 = self.up(inputs2)
        offset = outputs2.size()[2] - inputs1.size()[2]
        padding = 2 * [offset // 2, offset // 2, 0]
        outputs1 = F.pad(inputs1, padding)
        return self.conv(torch.cat([outputs1, outputs2], 1))


class Encoder(nn.Module):
    def __init__(self, in_chns, filters, normalization="batchnorm", is_deconv=True, block=UnetConv3):
        super(Encoder, self).__init__()
        self.is_deconv = is_deconv
        self.in_channels = in_chns
        self.normalization = normalization

        self.conv1 = block(self.in_channels, filters[0], self.normalization, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool1 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv2 = block(filters[0], filters[1], self.normalization, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool2 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv3 = block(filters[1], filters[2], self.normalization, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool3 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.conv4 = block(filters[2], filters[3], self.normalization, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        self.maxpool4 = nn.MaxPool3d(kernel_size=(2, 2, 2))

        self.center = block(filters[3], filters[4], self.normalization, kernel_size=(
            3, 3, 3), padding_size=(1, 1, 1))
        
        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm3d):
                init_weights(m, init_type='kaiming')
        
    def forward(self, inputs):
        conv1 = self.conv1(inputs)
        maxpool1 = self.maxpool1(conv1)

        conv2 = self.conv2(maxpool1)
        maxpool2 = self.maxpool2(conv2)

        conv3 = self.conv3(maxpool2)
        maxpool3 = self.maxpool3(conv3)

        conv4 = self.conv4(maxpool3)
        maxpool4 = self.maxpool4(conv4)

        center = self.center(maxpool4)
        features = [conv1, conv2, conv3, conv4, center]
        return features

class Decoder(nn.Module):
    def __init__(self, class_num, filters, lbs_head=False, inject_dim=6, num_1x1_conv=3, normalization="batchnorm", has_dropout=False):
        super(Decoder, self).__init__()
        self.has_dropout = has_dropout

        # upsampling
        self.up_concat4 = UnetUp3_CT(filters[4], filters[3], normalization)
        self.up_concat3 = UnetUp3_CT(filters[3], filters[2], normalization)
        self.up_concat2 = UnetUp3_CT(filters[2], filters[1], normalization)
        self.up_concat1 = UnetUp3_CT(filters[1], filters[0], normalization)

        self.dropout1 = nn.Dropout(p=0.3)
        self.dropout2 = nn.Dropout(p=0.3)

        self.final = OutputHead(filters[0], class_num, inject_dim, num_1x1_conv, conv_op=nn.Conv3d)
        if lbs_head:
            self.lbs_conv = OutputHead(filters[0], class_num, inject_dim, num_1x1_conv, conv_op=nn.Conv3d)
        else:
            self.lbs_conv = None

        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm3d):
                init_weights(m, init_type='kaiming')

    def forward(self, features, injection1=None, injection2=None):
        activations = self.forward_for_activations(features)
        return self.forward_head(activations, injection1, injection2)
        
    def forward_for_activations(self, features):
        conv1 = features[0]
        conv2 = features[1]
        conv3 = features[2]
        conv4 = features[3]
        center = features[4]

        if self.has_dropout:
            # center = self.dropout1(center)
            center = F.dropout(center, p=0.3)
        up4 = self.up_concat4(conv4, center)
        up3 = self.up_concat3(conv3, up4)
        up2 = self.up_concat2(conv2, up3)
        up1 = self.up_concat1(conv1, up2)
        if self.has_dropout:
            # up1 = self.dropout2(up1)
            up1 = F.dropout(up1, p=0.3)
        return up1

    def forward_head(self, x, injection1=None, injection2=None):
        output = self.final(x, injection=injection1)
        if self.lbs_conv is not None:
            lbs = self.lbs_conv(x, injection=injection2)
            return (output, lbs)
        else:
            return (output, )


class PU_UNet_3D(nn.Module):
    def __init__(self, in_chns, class_num, lbs_head=False, inject_dim=6, num_1x1_conv=3, feature_chns=16, 
                 is_deconv=True, normalization="batchnorm", has_dropout=False):
        super(PU_UNet_3D, self).__init__()
        self.is_deconv = is_deconv
        self.in_channels = in_chns
        filters = [feature_chns * (2**d) for d in range(5)]

        self.encoder = Encoder(in_chns, filters, normalization=normalization, block=UnetConv3)
        decode_params = dict(lbs_head=False, inject_dim=inject_dim, num_1x1_conv=num_1x1_conv, normalization=normalization)
        self.decoder1 = Decoder(class_num, filters, has_dropout=has_dropout, **decode_params)
        self.decoder2 = Decoder(class_num, filters, has_dropout=has_dropout, **decode_params)

        self.activations1 = None
        self.activations2 = None

        # initialise weights
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                init_weights(m, init_type='kaiming')
            elif isinstance(m, nn.BatchNorm3d):
                init_weights(m, init_type='kaiming')

    def forward(self, x, injection1=None, injection2=None, reuse_activations=False):
        if not reuse_activations:
            feature = self.encoder(x)
            output1 = self.decoder1(feature, injection1=injection1)[0]
            output2 = self.decoder2(feature, injection1=injection2)[0]
        elif self.activations1 is None and self.activations2 is None:
            feature = self.encoder(x)
            activations1 = self.decoder1.forward_for_activations(feature)
            activations2 = self.decoder2.forward_for_activations(feature)
            output1 = self.decoder1.forward_head(activations1, injection1=injection1)[0]
            output2 = self.decoder2.forward_head(activations2, injection1=injection2)[0]
            self.activations1 = activations1
            self.activations2 = activations2
        else:
            output1 = self.decoder1.forward_head(self.activations1, injection1=injection1)[0]
            output2 = self.decoder2.forward_head(self.activations2, injection1=injection2)[0]
        return (output1, output2)
    
    def reset(self):
        self.activations1 = None
        self.activations2 = None

