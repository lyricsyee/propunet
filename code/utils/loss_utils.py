import torch
import torch.nn as nn 
import torch.nn.functional as F



class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        # import pdb; pdb.set_trace()
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict & target shape do not match'
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes


class ProPU_Loss(nn.Module):
    def __init__(self, prop_alpha=1.):
        super(ProPU_Loss, self).__init__()

        self.prop_alpha = prop_alpha
    
    def forward(self, post_logits, S, lb_logits, py_condi_sx):
        
        post_logits = post_logits.flatten(2)
        S = S.flatten(2).float()
        lb_logits = lb_logits.flatten(2)
        py_condi_sx = py_condi_sx.flatten(2)

        post_loss = F.binary_cross_entropy_with_logits(post_logits, py_condi_sx, reduction='none')
        label_bias_loss = F.binary_cross_entropy_with_logits(lb_logits, S, reduction='none')
        label_bias_loss.multiply_(py_condi_sx)     

        post_loss = post_loss.sum(-1).mean()
        label_bias_loss = label_bias_loss.sum(-1).mean()

        loss = post_loss + self.prop_alpha * label_bias_loss

        return loss, post_loss, label_bias_loss

