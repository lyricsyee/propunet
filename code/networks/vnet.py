import torch
from torch import nn
import torch.nn.functional as F

from networks.networks_utils import OutputHead

class ConvBlock(nn.Module):
    def __init__(self, n_stages, n_filters_in, n_filters_out, normalization='none'):
        super(ConvBlock, self).__init__()

        ops = []
        for i in range(n_stages):
            if i==0:
                input_channel = n_filters_in
            else:
                input_channel = n_filters_out

            ops.append(nn.Conv3d(input_channel, n_filters_out, 3, padding=1))
            if normalization == 'batchnorm':
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == 'groupnorm':
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == 'instancenorm':
                ops.append(nn.InstanceNorm3d(n_filters_out))
            elif normalization != 'none':
                assert False
            ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class ResidualConvBlock(nn.Module):
    def __init__(self, n_stages, n_filters_in, n_filters_out, normalization='none'):
        super(ResidualConvBlock, self).__init__()

        ops = []
        for i in range(n_stages):
            if i == 0:
                input_channel = n_filters_in
            else:
                input_channel = n_filters_out

            ops.append(nn.Conv3d(input_channel, n_filters_out, 3, padding=1))
            if normalization == 'batchnorm':
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == 'groupnorm':
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == 'instancenorm':
                ops.append(nn.InstanceNorm3d(n_filters_out))
            elif normalization != 'none':
                assert False

            if i != n_stages-1:
                ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = (self.conv(x) + x)
        x = self.relu(x)
        return x


class DownsamplingConvBlock(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, stride=2, normalization='none'):
        super(DownsamplingConvBlock, self).__init__()

        ops = []
        if normalization != 'none':
            ops.append(nn.Conv3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))
            if normalization == 'batchnorm':
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == 'groupnorm':
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == 'instancenorm':
                ops.append(nn.InstanceNorm3d(n_filters_out))
            else:
                assert False
        else:
            ops.append(nn.Conv3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))

        ops.append(nn.ReLU(inplace=True))
        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x


class UpsamplingDeconvBlock(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, stride=2, normalization='none'):
        super(UpsamplingDeconvBlock, self).__init__()

        ops = []
        if normalization != 'none':
            ops.append(nn.ConvTranspose3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))
            if normalization == 'batchnorm':
                ops.append(nn.BatchNorm3d(n_filters_out))
            elif normalization == 'groupnorm':
                ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
            elif normalization == 'instancenorm':
                ops.append(nn.InstanceNorm3d(n_filters_out))
            else:
                assert False
        else:
            ops.append(nn.ConvTranspose3d(n_filters_in, n_filters_out, stride, padding=0, stride=stride))

        ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x
    

class Upsampling(nn.Module):
    def __init__(self, n_filters_in, n_filters_out, stride=2, normalization='none'):
        super(Upsampling, self).__init__()

        ops = []
        ops.append(nn.Upsample(scale_factor=stride, mode="trilinear",align_corners=True))
        ops.append(nn.Conv3d(n_filters_in, n_filters_out, kernel_size=3, padding=1))
        if normalization == 'batchnorm':
            ops.append(nn.BatchNorm3d(n_filters_out))
        elif normalization == 'groupnorm':
            ops.append(nn.GroupNorm(num_groups=16, num_channels=n_filters_out))
        elif normalization == 'instancenorm':
            ops.append(nn.InstanceNorm3d(n_filters_out))
        elif normalization != 'none':
            assert False
        ops.append(nn.ReLU(inplace=True))

        self.conv = nn.Sequential(*ops)

    def forward(self, x):
        x = self.conv(x)
        return x
    
class Encoder(nn.Module):
    def __init__(self, in_chns, filters, normalization='none', has_dropout=False, has_residual=False, layers=None):
        super(Encoder, self).__init__()
        self.has_dropout = has_dropout
        convBlock = ConvBlock if not has_residual else ResidualConvBlock

        if layers is None:
            layers = [1, 2, 3, 3, 3]
        else:
            layers = layers

        self.block_one = convBlock(layers[0], in_chns, filters[0], normalization=normalization)
        self.block_one_dw = DownsamplingConvBlock(filters[0], filters[1], normalization=normalization)

        self.block_two = convBlock(layers[1], filters[1], filters[1], normalization=normalization)
        self.block_two_dw = DownsamplingConvBlock(filters[1], filters[2], normalization=normalization)

        self.block_three = convBlock(layers[2], filters[2], filters[2], normalization=normalization)
        self.block_three_dw = DownsamplingConvBlock(filters[2], filters[3], normalization=normalization)

        self.block_four = convBlock(layers[3], filters[3], filters[3], normalization=normalization)
        self.block_four_dw = DownsamplingConvBlock(filters[3], filters[4], normalization=normalization)

        self.block_five = convBlock(layers[4], filters[4], filters[4], normalization=normalization)
        
        self.dropout = nn.Dropout3d(p=0.5, inplace=False)

    def forward(self, input):
        x1 = self.block_one(input)
        x1_dw = self.block_one_dw(x1)

        x2 = self.block_two(x1_dw)
        x2_dw = self.block_two_dw(x2)

        x3 = self.block_three(x2_dw)
        x3_dw = self.block_three_dw(x3)

        x4 = self.block_four(x3_dw)
        x4_dw = self.block_four_dw(x4)

        x5 = self.block_five(x4_dw)

        if self.has_dropout:
            # x5 = self.dropout(x5)
            x5 = F.dropout3d(x5, p=0.5)

        res = [x1, x2, x3, x4, x5]
        return res

class Decoder(nn.Module):
    def __init__(self,  class_num, filters, lbs_head=False, inject_dim=6, num_1x1_conv=3, 
                 normalization='none', has_dropout=False, has_residual=False, layers=None):
        super(Decoder, self).__init__()
        self.has_dropout = has_dropout
        convBlock = ConvBlock if not has_residual else ResidualConvBlock
        
        if layers is None:
            layers = [1, 2, 3, 3, 3]
        else:
            layers = layers

        upsampling = UpsamplingDeconvBlock ## using transposed convolution

        self.block_five_up = upsampling(filters[4], filters[3], normalization=normalization)

        self.block_six = convBlock(layers[3], filters[3], filters[3], normalization=normalization)
        self.block_six_up = upsampling(filters[3], filters[2], normalization=normalization)

        self.block_seven = convBlock(layers[2], filters[2], filters[2], normalization=normalization)
        self.block_seven_up = upsampling(filters[2], filters[1], normalization=normalization)

        self.block_eight = convBlock(layers[1], filters[1], filters[1], normalization=normalization)
        self.block_eight_up = upsampling(filters[1], filters[0], normalization=normalization)

        self.block_nine = convBlock(layers[0], filters[0], filters[0], normalization=normalization)
        # self.out_conv = nn.Conv3d(n_filters, n_classes, 1, padding=0)

        self.dropout = nn.Dropout3d(p=0.5, inplace=False)

        self.final = OutputHead(filters[0], class_num, inject_dim, num_1x1_conv, conv_op=nn.Conv3d)
        if lbs_head:
            self.lbs_conv = OutputHead(filters[0], class_num, inject_dim, num_1x1_conv, conv_op=nn.Conv3d)
        else:
            self.lbs_conv = None

        self.activations = None

    def reset(self):
        self.activations = None

    def forward(self, features, injection1=None, injection2=None):
        activations = self.forward_for_activations(features)
        return self.forward_head(activations, injection1, injection2)
    
    def forward_for_activations(self, features):
        x1 = features[0]
        x2 = features[1]
        x3 = features[2]
        x4 = features[3]
        x5 = features[4]
        
        x5_up = self.block_five_up(x5)
        x5_up = x5_up + x4

        x6 = self.block_six(x5_up)
        x6_up = self.block_six_up(x6)
        x6_up = x6_up + x3

        x7 = self.block_seven(x6_up)
        x7_up = self.block_seven_up(x7)
        x7_up = x7_up + x2

        x8 = self.block_eight(x7_up)
        x8_up = self.block_eight_up(x8)
        x8_up = x8_up + x1
        x9 = self.block_nine(x8_up)
        if self.has_dropout:
            # x9 = self.dropout(x9)
            x9 = F.dropout3d(x9, p=0.5)
        return x9 

    def forward_head(self, x, injection1=None, injection2=None):
        output = self.final(x, injection=injection1)
        if self.lbs_conv is not None:
            lbs = self.lbs_conv(x, injection=injection2)
            return (output, lbs)
        else:
            return (output, )

class VNet(nn.Module):
    def __init__(self, in_chns, class_num, lbs_head=False, inject_dim=0, num_1x1_conv=3, feature_chns=16, 
                 normalization='none', has_dropout=False, has_residual=False):
        super(VNet, self).__init__()

        filters = [feature_chns * (2**d) for d in range(5)]
        print(filters)

        self.encoder = Encoder(in_chns, filters, normalization, has_dropout, has_residual)
        self.decoder = Decoder(class_num, filters, lbs_head, inject_dim, num_1x1_conv, normalization, has_dropout, has_residual)
    
    def forward(self, input, injection1=None, injection2=None, reuse_activations=False):
        features = self.encoder(input)
        out_seg1 = self.decoder(features, injection1, injection2)
        return out_seg1
    
    def reset(self):
        pass


class PUVNet(nn.Module):
    def __init__(self, in_chns, class_num, lbs_head=False, inject_dim=6, num_1x1_conv=3, feature_chns=16, 
                 normalization='none', has_dropout=False, has_residual=False):
        super(PUVNet, self).__init__()
        filters = [feature_chns * (2**d) for d in range(5)]
        print(filters)

        self.encoder = Encoder(in_chns, filters, normalization, has_dropout, has_residual)
        decode_params = dict(lbs_head=False, inject_dim=inject_dim, num_1x1_conv=num_1x1_conv, 
                             normalization=normalization, has_dropout=has_dropout, has_residual=has_residual)
        self.decoder1 = Decoder(class_num, filters, **decode_params)
        self.decoder2 = Decoder(class_num, filters, **decode_params)

        self.activations1 = None
        self.activations2 = None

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
