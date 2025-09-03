import torch
import torch.nn as nn
import numpy as np

from omegaconf import DictConfig

from typing import Any

def load(model: nn.Module, cfg: DictConfig) -> Any:
    """
    """
    
    # setup learning rate scaling factor
    scale_lr = np.sqrt(cfg.train.batch_accumulate)
    
    if cfg.optimizer.name == "adamw":
        # setup AdamW
        optimiser = torch.optim.AdamW(filter(lambda p: p.requires_grad, 
                                             model.parameters()),
                                      lr = scale_lr * cfg.optimizer.lr,
                                      weight_decay = cfg.optimizer.weight_decay,
                                      betas = (cfg.optimizer.beta1, cfg.optimizer.beta2))
    else:
        raise ValueError(f'Optimiser `{cfg.optimizer.name}` unknown.')
    
    # setup scheduler
    if cfg.optimizer.lr_scheduler.name == "cosine":
        # setup cosine annealing
        if cfg.optimizer.lr_scheduler.disable:
            scheduler = None
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser,
                                                                   T_max = cfg.optimizer.lr_scheduler.eta_epochs,
                                                                   eta_min = scale_lr * cfg.optimizer.lr_scheduler.eta_min)
    else:
        raise ValueError(f'Scheduler `{cfg.optimizer.lr_scheduler.name}` unknown.')
    
    # if required, load states
    if cfg.model.pretrained.path is not None:
        # load checkpoint
        checkpoint = torch.load(cfg.model.pretrained.path, 
                                weights_only = cfg.model.pretrained.weights_only)
        
        # load optimiser states
        optimiser.load_state_dict(checkpoint['optimiser_state_dict'])
        
        # load scheduler states
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    return optimiser, scheduler