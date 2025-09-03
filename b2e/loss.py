"""Collection of loss functions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from omegaconf import DictConfig

from typing import List, Union, Optional

class InfoNCE(nn.Module):
    """
    """
    
    def __init__(self, cfg: DictConfig, batch_size: Union[int, None] = None):
        """
        """
        
        super().__init__()
        
        # setup parameters
        t_prime = 0.0 if cfg.t_prime is None else cfg.t_prime
        self.t_prime = nn.Parameter(torch.tensor(t_prime), requires_grad = cfg.learn)
    
    @property
    def hyper(self) -> List[float]:
        """
        """
        
        with torch.no_grad():
            return [torch.exp(self.t_prime).detach().cpu().item()]

    @property
    def hyper_names(self) -> List[str]:
        """
        """
        
        return ['temperature'] 
    
    def forward(self, x: torch.Tensor, y: torch.Tensor, positive_mask: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        """
        
        # normalise
        x = F.normalize(x, dim = -1)
        y = F.normalize(y, dim = -1)

        # compute pairwise
        logits = torch.matmul(x, y.t()) / torch.exp(self.t_prime)
        
        # compute numerator and denominator
        exp_logits = torch.exp(logits)
        numerator = (exp_logits * positive_mask.float()).sum(dim = 1)
        denominator = exp_logits.sum(dim = 1).clamp(min = 1e-6)
        
        return -torch.log(numerator / denominator).mean()

class CLIP(nn.Module):
    """
    """
    
    def __init__(self, cfg: DictConfig, batch_size: Union[int, None] = None):
        """
        """
        
        super().__init__()
        
        # setup parameters
        t_prime = cfg.t_prime if cfg.t_prime is not None else 0.0
        self.t_prime = nn.Parameter(torch.tensor(t_prime), requires_grad = cfg.learn)
    
    @property
    def hyper(self) -> List[float]:
        """
        """
        
        with torch.no_grad():
            return [torch.exp(self.t_prime).detach().cpu().item()]

    @property
    def hyper_names(self) -> List[str]:
        """
        """
        
        return ['temperature'] 
    
    def forward(self, x: torch.Tensor, y: torch.Tensor, positive_mask: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        """
        
        # compute t
        t = torch.exp(self.t_prime)
        
        # normalise (for cosine)
        x = F.normalize(x, dim = -1)
        y = F.normalize(y, dim = -1)
        
        # compute logits
        logits_x = t * (x @ y.t())
        logits_y = logits_x.t()
        
        # compute labels
        labels = torch.arange(logits_x.shape[0], device = x.device)
        
        # compute loss
        loss = 0.5 * (
                    F.cross_entropy(logits_x, labels) + 
                    F.cross_entropy(logits_y, labels)
                )
        
        return loss

class MultiCLIP(nn.Module):
    """
    """
    
    def __init__(self, cfg: DictConfig, batch_size: Union[int, None] = None):
        """
        """
        
        super().__init__()
        
        # setup parameters
        t_prime = cfg.t_prime if cfg.t_prime is not None else 0.0
        self.t_prime = nn.Parameter(torch.tensor(t_prime), requires_grad = cfg.learn)
    
    @property
    def hyper(self) -> List[float]:
        """
        """
        
        with torch.no_grad():
            return [torch.exp(self.t_prime).detach().cpu().item()]

    @property
    def hyper_names(self) -> List[str]:
        """
        """
        
        return ['temperature'] 
    
    def forward(self, x: torch.Tensor, y: torch.Tensor, positive_mask: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        """
        
        # compute t
        t = torch.exp(self.t_prime)
        
        # normalise (for cosine)
        x = F.normalize(x, dim = -1)
        y = F.normalize(y, dim = -1)
        
        # compute logits
        logits_x = t * (x @ y.t())
        logits_y = logits_x.t()
        
        # normalise mask
        target = positive_mask.float()
        target = target / target.sum(dim = 1, keepdim = True).clamp(min = 1e-6, max = 1.0)
        
        # compute loss
        loss = 0.5 * (
                    -(target * F.log_softmax(logits_x, dim = 1)).sum(dim = 1).mean() + \
                    -(target * F.log_softmax(logits_y, dim = 1)).sum(dim = 1).mean()
                )
        
        return loss

class SigLIP(nn.Module):
    """
    """
    
    def __init__(self, cfg: DictConfig, batch_size: Union[int, None] = None):
        """
        
        Notes
        -----
        In the original SigLIP paper, they recommend:
            t' = log(10)
            b = -10
        
        My intuition here is that, technically speaking,
        we can get closer to the real prior by chosing
        the bias term to best represent the expected
        true distribution. For a deduplicated batch,
        this would effectively mean:

            p(positive) = 1 / batch_size
            b = ln -p(positive) (p(positive) - 1)
        
        such that:

            sigmoid(batch) ~ p(positive)
        
        I suppose this likely won't scale for very big
        batch sizes (commonly seen for CLIP models),
        but it might work well here.
        """
        
        super().__init__()
        
        # set parameters
        self.batch_size = batch_size
        
        # compute optimal parameters
        if self.batch_size is None:
            o = torch.tensor(-10.0)
        else:
            p_positive = torch.tensor(1 / batch_size)
            o = torch.log(-p_positive / (p_positive - 1))
        
        # setup None-safe
        t_prime = 0.0 if cfg.t_prime is None else cfg.t_prime
        bias = 0.0 if cfg.bias is None else cfg.bias
        
        # setup parameters
        self.t_prime = nn.Parameter(torch.tensor(t_prime).log() if cfg.t_prime is not None else o.clone().abs().log(), requires_grad = cfg.learn)
        self.bias = nn.Parameter(torch.tensor(bias) if cfg.bias is not None else o.clone(), requires_grad = cfg.learn)
    
    def forward(self, x: torch.Tensor, y: torch.Tensor, positive_mask: torch.Tensor) -> torch.Tensor:
        """Computes the SigLIP loss.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, F)
        y : torch.Tensor
            Input tensor of shape (B, F)
        positive_mask : torch.Tensor
            Boolean mask of positive cases of shape (B, B)
        
        Returns
        -------
        loss : torch.Tensor
            SigLIP loss.
        """
        
        # compute t
        t = torch.exp(self.t_prime)
        
        # compute cosine matrix
        x = F.normalize(x, dim = -1)
        y = F.normalize(y, dim = -1)
        cosine = torch.matmul(x, y.t())
        
        # compute z
        z = (2 * positive_mask.float()) - 1 # (-1, 1) for (negative, positive) now
        
        # compute scores
        scores = t * cosine + self.bias
        
        return -F.logsigmoid(z * scores).sum() / scores.shape[0]

class DSigLIP(nn.Module):
    """
    """
    
    def __init__(self, cfg: DictConfig, batch_size: Union[int, None] = None):
        """
        
        Notes
        -----
        This computes the loss as detailed in:

            d'Ascoli, S., Bel, C., Rapin, J., Banville, H., Benchetrit, Y., Pallier, C., & King, J.R. (2024). Decoding individual words from non-invasive brain recordings across 723 participants. arXiv. 10.48550/arXiv.2412.17829
        
        In the original SigLIP paper, they recommend:
            t' = log(10)
            b = -10
        
        My intuition here is that, technically speaking,
        we can get closer to the real prior by chosing
        the bias term to best represent the expected
        true distribution. For a deduplicated batch,
        this would effectively mean:

            p(positive) = 1 / batch_size
            b = ln -p(positive) / (p(positive) - 1)
        
        such that:

            sigmoid(batch) ~ p(positive)
        
        I suppose this likely won't scale for very big
        batch sizes (commonly seen for CLIP models),
        but it might work well here.
        """
        
        super().__init__()
        
        # set parameters
        self.batch_size = batch_size
        
        # compute optimal parameters
        if self.batch_size is None:
            o = torch.tensor(-10.0)
        else:
            p_positive = torch.tensor(1 / batch_size)
            o = torch.log(-p_positive / (p_positive - 1))
        
        # setup None-safe
        t_prime = 0.0 if cfg.t_prime is None else cfg.t_prime
        bias = 0.0 if cfg.bias is None else cfg.bias
        
        # setup parameters
        self.t_prime = nn.Parameter(torch.tensor(t_prime).log() if cfg.t_prime is not None else o.clone().abs().log(), requires_grad = cfg.learn)
        self.bias = nn.Parameter(torch.tensor(bias) if cfg.bias is not None else o.clone(), requires_grad = cfg.learn)
        self.mask_by_sim = cfg.mask_by_sim
        self.weighted = cfg.weighted
        
    @property
    def hyper(self) -> List[float]:
        """
        """
        
        with torch.no_grad():
            return [torch.exp(self.t_prime).detach().cpu().item(), self.bias.detach().cpu().item()]

    @property
    def hyper_names(self) -> List[str]:
        """
        """
        
        return ['temperature', 'bias'] 
    
    def forward(self, x: torch.Tensor, y: torch.Tensor, positive_mask: torch.Tensor, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Computes the D-SigLIP loss.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, F)
        y : torch.Tensor
            Input tensor of shape (B, F)
        positive_mask : torch.Tensor
            Boolean mask of positive cases of shape (B, B)
        
        Returns
        -------
        loss : torch.Tensor
            D-SigLIP loss.
        """
        
        # compute t
        t = torch.exp(self.t_prime)
        
        # compute cosine matrix
        x = F.normalize(x, dim = -1)
        y = F.normalize(y, dim = -1)
        cosine = torch.matmul(x, y.t())
        
        # compute z
        z = (2.0 * positive_mask.float()) - 1.0 # (-1, 1) for (negative, positive) now
        
        # compute scores
        scores = t * cosine + self.bias
        
        # compute mask
        if not self.mask_by_sim:
            D = positive_mask.clone()
        else:
            cosine = torch.matmul(y, y.t())
            D = torch.isclose(cosine, torch.ones_like(cosine))

        D.fill_diagonal_(False)
        
        # compute masked sigmoid
        log_p = F.logsigmoid(z * scores)
        log_p.masked_fill_(D, 0.0)
        
        # add weighting
        if weights is not None and self.weighted:
            weights = weights / weights.mean().clamp(min = 1e-9)
        else:
            weights = torch.ones(
                log_p.shape[0], 
                dtype = log_p.dtype, 
                device = log_p.device
            )
        
        # compute final loss
        loss = -(log_p * weights.unsqueeze(1)).sum() / D.shape[0]
        
        return loss

class PairwiseMSE(nn.Module):
    """
    """
    
    def __init__(self, cfg: DictConfig, batch_size: Union[int, None] = None):
        """
        """
        
        super().__init__()
    
    @property
    def hyper(self) -> List:
        """
        """
        
        with torch.no_grad():
            return []

    @property
    def hyper_names(self) -> List:
        """
        """
        
        return [] 
    
    
    def forward(self, x: torch.Tensor, y: torch.Tensor, mask: Union[torch.Tensor, None] = None, weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Computes MSE over pairwise similarities.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, F)
        y : torch.Tensor
            Input tensor of shape (B, F)
        mask : torch.Tensor, default=None
            Mask to apply before mse loss (or None).
        
        Returns
        -------
        loss : torch.Tensor
            Pairwise loss
        """
        
        # compute norms
        x_norm = F.normalize(x, dim = -1)
        y_norm = F.normalize(y, dim = -1)
        
        # compute similarities
        observed = torch.matmul(x_norm, x_norm.T)
        expected = torch.matmul(y_norm, y_norm.T)
        
        if mask is not None:
            return F.mse_loss(observed[mask], expected[mask])
        
        return F.mse_loss(observed, expected)

def create(cfg: DictConfig, batch_size: Union[int, None] = None) -> nn.Module:
    """
    """
    
    # setup losses
    losses = dict(
        dsiglip = DSigLIP,
        siglip = SigLIP,
        infonce = InfoNCE,
        clip = CLIP,
        multiclip = MultiCLIP,
        pairwisemse = PairwiseMSE
    )
    
    # check loss exists
    if cfg.name not in losses:
        raise ValueError(f'Loss `{cfg.name}` unknown.')
    
    return losses[cfg.name](cfg, batch_size = batch_size)