import torch
import torch.nn as nn

from networks.networks_other import init_weights

def match_to(x, ref, keep_axes=(1,)):

    target_shape = list(ref.shape)
    for i in keep_axes:
        target_shape[i] = x.shape[i]
    target_shape = tuple(target_shape)
    if x.shape == target_shape:
        pass
    if x.dim() == 1:
        x = x.unsqueeze(0)
    if x.dim() == 2:
        while x.dim() < len(target_shape):
            x = x.unsqueeze(-1)

    x = x.expand(*target_shape).contiguous()
    x = x.to(device=ref.device, dtype=ref.dtype)

    return x


class OutputHead(nn.Module):
    
    def __init__(self, in_chns, num_classes, inject_dim=0, num_1x1_at_end=3, conv_op=nn.Conv2d):
        super(OutputHead, self).__init__()

        self.num_1x1_at_end = num_1x1_at_end

        _layers = []
        for i in range(self.num_1x1_at_end):
            in_ch = in_chns + inject_dim if i == 0 and inject_dim > 0 else in_chns
            out_ch = num_classes if i == self.num_1x1_at_end - 1 else in_chns
            _layers.append(conv_op(in_ch, out_ch, 1, bias=True))
            if i != self.num_1x1_at_end - 1:
                _layers.append(nn.ReLU(inplace=True))
        self.layers = nn.Sequential(*_layers)

        # initialise the blocks
        for m in self.children():
            init_weights(m, init_type='kaiming')

    def forward(self, x, injection=None):
        if injection is not None:
            injection = match_to(injection, x, keep_axes=(0, 1))
            x = torch.cat((x, injection), 1)
        x = self.layers(x)
        return x

