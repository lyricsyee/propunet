# -*- coding: utf-8 -*-
"""
The implementation is borrowed from: https://github.com/HiLab-git/PyMIC
"""
from __future__ import division, print_function

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.uniform import Uniform
from networks.networks_utils import OutputHead

    
class ConvBlock(nn.Module):
    """two convolution layers with batch norm and leaky relu"""

    def __init__(self, n_conv, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        in_chns = in_channels
        self.n_conv = n_conv

        if n_conv-1 > 0:
            layers = []
            for _ in range(n_conv-1):
                layers.append(nn.Conv2d(in_chns, out_channels, kernel_size=3, padding=1))
                layers.append(nn.BatchNorm2d(out_channels))
                layers.append(nn.LeakyReLU(inplace=True))
                in_chns = out_channels
            self.conv1 = nn.Sequential(*layers)

        self.conv_next = nn.Sequential(
            nn.Conv2d(in_chns, out_channels, kernel_size=3, padding=1), 
            nn.BatchNorm2d(out_channels), 
            nn.LeakyReLU(inplace=True))

    def forward(self, x, dropout_r=0.):
        if self.n_conv > 1:
            x = self.conv1(x)
        if dropout_r > 0:
            x = F.dropout2d(x, dropout_r)
        x = self.conv_next(x)
        return x


class DownBlock(nn.Module):
    """Downsampling followed by ConvBlock"""

    def __init__(self, n_conv, in_channels, out_channels):
        super(DownBlock, self).__init__()
        self.down = nn.AvgPool2d(2)     # nn.MaxPool2d(2)
        self.conv = ConvBlock(n_conv, in_channels, out_channels)

    def forward(self, x, dropout_r):
        x = self.down(x)
        return self.conv(x, dropout_r)


class UpBlock(nn.Module):
    """Upssampling followed by ConvBlock"""

    def __init__(self, n_conv, in_channels1, in_channels2, out_channels, bilinear=True):
        super(UpBlock, self).__init__()
        self.bilinear = bilinear
        if bilinear:
            self.conv1x1 = nn.Conv2d(in_channels1, in_channels2, kernel_size=1)
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels1, in_channels2, kernel_size=2, stride=2)
        self.conv = ConvBlock(n_conv, in_channels2 * 2, out_channels)

    def forward(self, x1, x2):
        if self.bilinear:
            x1 = self.conv1x1(x1)
        x1 = self.up(x1)
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x, dropout_r=0.)


class Encoder(nn.Module):
    def __init__(self, params):
        super(Encoder, self).__init__()
        self.params = params
        self.in_chns = self.params['in_chns']
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        self.bilinear = self.params['bilinear']
        self.dropout = self.params['dropout']
        assert (len(self.ft_chns) == 5)
        self.in_conv = ConvBlock(self.params['n_convs'][0], 
            self.in_chns, self.ft_chns[0])
        self.down1 = DownBlock(self.params['n_convs'][1], 
            self.ft_chns[0], self.ft_chns[1])
        self.down2 = DownBlock(self.params['n_convs'][2], 
            self.ft_chns[1], self.ft_chns[2])
        self.down3 = DownBlock(self.params['n_convs'][3], 
            self.ft_chns[2], self.ft_chns[3])
        self.down4 = DownBlock(self.params['n_convs'][4], 
            self.ft_chns[3], self.ft_chns[4])

    def forward(self, x, use_dropout=True):
        dropout_r = self.dropout if use_dropout else [0.] * 5
        x0 = self.in_conv(x, dropout_r[0])
        x1 = self.down1(x0, dropout_r[1])
        x2 = self.down2(x1, dropout_r[2])
        x3 = self.down3(x2, dropout_r[3])
        x4 = self.down4(x3, dropout_r[4])
        return [x0, x1, x2, x3, x4]

class Decoder(nn.Module):
    def __init__(self, params):
        super(Decoder, self).__init__()
        self.params = params
        self.in_chns = self.params['in_chns']
        self.ft_chns = self.params['feature_chns']
        self.n_class = self.params['class_num']
        self.bilinear = self.params['bilinear']
        inject_dim = self.params['inject_dim']
        num_1x1_conv = self.params['num_1x1_conv']
        lbs_head = self.params['lbs_head']
        assert (len(self.ft_chns) == 5)

        self.up1 = UpBlock(self.params['n_convs'][3], 
            self.ft_chns[4], self.ft_chns[3], self.ft_chns[3])
        self.up2 = UpBlock(self.params['n_convs'][2], 
            self.ft_chns[3], self.ft_chns[2], self.ft_chns[2])
        self.up3 = UpBlock(self.params['n_convs'][1], 
            self.ft_chns[2], self.ft_chns[1], self.ft_chns[1])
        self.up4 = UpBlock(self.params['n_convs'][0], 
            self.ft_chns[1], self.ft_chns[0], self.ft_chns[0])

        self.out_conv = OutputHead(self.ft_chns[0], self.n_class, inject_dim, num_1x1_conv, conv_op=nn.Conv2d)
        if lbs_head:
            self.lbs_conv = OutputHead(self.ft_chns[0], self.n_class, inject_dim, num_1x1_conv, conv_op=nn.Conv2d)
        else:
            self.lbs_conv = None

    def forward(self, feature, injection1=None, injection2=None):
        activations = self.forward_for_activations(feature)
        return self.forward_head(activations, injection1, injection2)
        
    def forward_for_activations(self, feature):
        x0 = feature[0]
        x1 = feature[1]
        x2 = feature[2]
        x3 = feature[3]
        x4 = feature[4]

        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        x = self.up4(x, x0)
        return x
    
    def forward_head(self, x, injection1=None, injection2=None):
        output = self.out_conv(x, injection=injection1)
        if self.lbs_conv is not None:
            lbs = self.lbs_conv(x, injection=injection2)
            return (output, lbs)
        else:
            return (output, )


class InjectionUNet(nn.Module):
    def __init__(self, in_chns, class_num, lbs_head=False, inject_dim=6, num_1x1_conv=3, feature_chns=16, n_convs=None, has_dropout=True):
        super(InjectionUNet, self).__init__()

        feature_chns = [feature_chns * (2**d) for d in range(5)]
        dropout = [0.05, 0.1, 0.2, 0.3, 0.5] if has_dropout else [0.] * 5
        n_convs = [2] * 5
        params = {'in_chns': in_chns,
                  'feature_chns': feature_chns, 
                  'n_convs': n_convs, 
                  'dropout': dropout,
                  # 'dropout': [0.0] * 5,
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu', 
                  'inject_dim': inject_dim, 
                  'num_1x1_conv': num_1x1_conv, 
                  'lbs_head': False}

        self.encoder = Encoder(params)
        self.decoder1 = Decoder(params)
        self.decoder2 = Decoder(params)

        self.activations1 = None
        self.activations2 = None

    def forward(self, x, injection1=None, injection2=None, reuse_activations=False):
        # import pdb; pdb.set_trace()
        if not reuse_activations:
            feature = self.encoder(x)
            output1 = self.decoder1(feature, injection1=injection1)[0]
            output2 = self.decoder2(feature, injection1=injection2)[0]
        elif self.activations1 is None or self.activations2 is None:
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
        # import pdb; pdb.set_trace()
        return (output1, output2)
    
    def reset(self):
        self.activations1 = None
        self.activations2 = None

class UNet(nn.Module):
    def __init__(self, in_chns, class_num):
        super(UNet, self).__init__()

        params = {'in_chns': in_chns,
                  'feature_chns': [16, 32, 64, 128, 256],
                  'dropout': [0.05, 0.1, 0.2, 0.3, 0.5],
                  'class_num': class_num,
                  'bilinear': False,
                  'acti_func': 'relu'}

        self.encoder = Encoder(params)
        self.decoder = Decoder(params)

    def forward(self, x):
        feature = self.encoder(x)
        output = self.decoder(feature)
        return output


if __name__ == "__main__":
    from networks_utils import OutputHead
    model = InjectionUNet(1, 1, lbs_head=True, inject_dim=6, feature_chns=24)
    import pdb; pdb.set_trace()
    print(model)
    x = torch.rand(2, 1, 112, 112)
    injection = torch.rand(2, 6, 1, 1)
    out = model(x, injection=None)

