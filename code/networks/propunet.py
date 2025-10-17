"""
This implementation is adapted from repo: 'https://github.com/jenspetersen/probabilistic-unet.git'. 
"""

import torch
import torch.nn as nn
import numpy as np 
import torch.nn.functional as F
  
class ProPUNet(nn.Module):
    def __init__(self, backbone, prior_net, posterior_net):
        super(ProPUNet, self).__init__()
        self.backbone = backbone
        self.prior_net = prior_net
        self.posterior_net = posterior_net

        self._prior = None
        self._posterior = None

    @property
    def prior(self):
        return self._prior

    @property
    def posterior(self):
        return self._posterior

    def reset(self):
        self._prior = None
        self._posterior = None
        self.backbone.reset()
    
    def train(self, mode=True):
        super(ProPUNet, self).train(mode)
        self.reset()

    def eval(self):
        self.train(False)

    def forward(self, inputs, pu_label=None, exp_py=None):
        self.encode_prior(inputs)
        if self.training:
            assert pu_label is not None, "During training, arguments 'pu_label' and 'exp_py' must be provided. "
            self.encode_posterior(inputs, pu_label, exp_py)
            sample1 = self.posterior.rsample()
            sample2 = self.posterior.rsample()
        else:
            sample1 = self.prior.sample()
            sample2 = self.prior.sample()
            
        return self.backbone(inputs, injection1=sample1, injection2=sample2)

    def sample_prior(self, inputs):
        if self.prior is None:
            self.encode_prior(inputs)
        return self.backbone(inputs, self.prior.sample(), self.prior.sample(), reuse_activations=True)

    def encode_prior(self, inputs):
        rep = self.prior_net(inputs)
        if isinstance(rep, tuple):
            mean, logvar = rep
        elif torch.is_tensor(rep):
            mean, logvar = torch.split(rep, rep.shape[1] // 2, dim=1)
        self._prior = torch.distributions.Normal(mean, logvar.mul(0.5).exp())
        return self._prior

    def encode_posterior(self, inputs, pu_label, exp_py):
        if pu_label.dim() != inputs.dim():
            pu_label = pu_label[:, None]
        if exp_py.dim() != inputs.dim():
            exp_py = exp_py[:, None]

        with torch.no_grad():
            exp_py = (exp_py > 0.5).to(inputs.dtype)

        rep = self.posterior_net(torch.cat((inputs, pu_label.to(inputs.dtype), exp_py), 1))
        if isinstance(rep, tuple):
            mean, logvar = rep
        elif torch.is_tensor(rep):
            mean, logvar = torch.split(rep, rep.shape[1] // 2, dim=1)
        self._posterior = torch.distributions.Normal(mean, logvar.mul(0.5).exp())
        return self._posterior

    def kl_divergence(self, weights):
        """Compute current KL, requires existing prior and posterior."""
        if self.posterior is None or self.prior is None:
            raise ValueError("'prior' and 'posterior' must not be None, but prior={} and posterior={}".format(self.prior, self.posterior))
        assert len(weights) == self.posterior.loc.size(0)
        kl_div = torch.distributions.kl_divergence(self.posterior, self.prior)
        kl_div = torch.sum(kl_div.flatten(1).mean(-1) * weights) / weights.sum()
        return kl_div
    
    def pu_elbo(self, post_logits, pu_label, lbe_logits, py, criterion, beta=1.):
        kl = self.kl_divergence(weights=torch.ones(post_logits.size(0), dtype=post_logits.dtype, device=post_logits.device))
        reconstruction_loss, post_l, lbs_l = criterion(post_logits, pu_label, lbe_logits, py)
        return reconstruction_loss + beta * kl, reconstruction_loss, kl, post_l, lbs_l

    

    

