import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from omegaconf import DictConfig

from .data import WordSplit
from . import loss

from x_transformers import ContinuousTransformerWrapper, Encoder

from .components import (
    SpatialFourierAttention,
    SubjectLayers,
    ConvolutionBlock,
    TemporalAttentionPooling,
    SubjectConvTransposeLoRA,
    SubjectMLP,
    SubjectGate,
    all_gather,
    all_gather_group
)

from typing import Optional

class Conv(nn.Module):
    """
    """
    
    def __init__(self, 
                 C: int, T: int, F: int, 
                 n_subjects: int, sensor_coords: torch.Tensor, batch_size: int, 
                 cfg: DictConfig):
        """
        """
        
        super().__init__()
        
        # setup parameters
        self.batch_all_gather = cfg.train.batch_all_gather
        self.static_mask_subjects = cfg.train.static.mask_subjects
        self.dynamic_mask_subjects = cfg.train.dynamic.mask_subjects
        self.cfg = cfg
        
        # setup activations
        acts = dict(gelu = nn.GELU,
                    relu = nn.ReLU)

        if cfg.model.activation not in acts:
            raise ValueError(f'Activation function `{cfg.model.activation}` unknown.')
        
        self.act = acts[cfg.model.activation]
        
        # setup trainable loss parameters
        self.register_buffer('scale_static', torch.tensor(cfg.train.static.scale, requires_grad = False))
        self.register_buffer('scale_dynamic', torch.tensor(cfg.train.dynamic.scale, requires_grad = False))
        self.register_buffer('scale_trans', torch.tensor(cfg.train.trans.scale, requires_grad = False))
        
        self.loss_static = loss.create(cfg.train.static.loss, batch_size = batch_size)
        self.loss_dynamic = loss.create(cfg.train.dynamic.loss, batch_size = batch_size)
        self.loss_trans = loss.create(cfg.train.trans.loss, batch_size = batch_size)
        
        # setup dimensions
        n_channels, n_timepoints, n_features = C, T, F
        
        # spatial attention
        if cfg.model.spatial_attn.enable:
            n_channels = cfg.model.spatial_attn.dim
            
            self.spatial_attn = SpatialFourierAttention(
                sensor_coords = sensor_coords,
                output_dim = cfg.model.spatial_attn.dim,
                pos_dim = cfg.model.spatial_attn.pos_dim,
                margin = cfg.model.spatial_attn.margin,
                dropout = cfg.model.spatial_attn.dropout,
                usage_penalty = 0.0,
                n_subjects = n_subjects,
                per_subject = cfg.model.spatial_attn.per_subject
            )
        
        # linear 1x1 conv
        if cfg.model.linear.enable:
            linear = []
            
            for _ in range(cfg.model.linear.depth):
                linear += [
                    self.act(),
                    nn.Conv1d(n_channels, cfg.model.linear.dim, 1, padding = 0, dilation = 1),
                ]
                
                n_channels = cfg.model.linear.dim
            
            if cfg.model.linear.nonlinearity:
                linear += [self.act()]
            
            self.linear = nn.Sequential(*linear)
        
        # subject embeddings
        if cfg.model.subject_proj.enable:
            self.subject_proj = SubjectLayers(
                n_subjects = n_subjects,
                in_channels = n_channels,
                out_channels = n_channels
            )
        
        # convolution blocks
        if cfg.model.conv_blocks.enable:
            blocks = []
            
            for k in range(1, cfg.model.conv_blocks.depth + 1, 1):
                d0, d1 = (n_channels, cfg.model.conv_blocks.dim) if k == 1 else (cfg.model.conv_blocks.dim, cfg.model.conv_blocks.dim)
                
                blocks.append(
                    ConvolutionBlock(
                        d0,
                        d1,
                        kernel_size = cfg.model.conv_blocks.kernel_size,
                        k = k - 1,
                        K = cfg.model.conv_blocks.depth,
                        scale = cfg.model.conv_blocks.scale,
                        norm = cfg.model.conv_blocks.norm.enable,
                        norm_by = cfg.model.conv_blocks.norm.by,
                        norm_shape = [d1, n_timepoints], 
                        act = self.act,
                        dropout = cfg.model.conv_blocks.dropout
                    )  
                )
            
            self.conv_blocks = nn.Sequential(*blocks)
            
            if cfg.model.conv_blocks.depth > 0:
                n_channels = cfg.model.conv_blocks.dim
        
        # convolution head
        if cfg.model.conv_head.enable:
            self.conv_head = nn.Sequential(
                nn.Conv1d(n_channels, cfg.model.conv_head.dim, 1, padding = 0, dilation = 1),
                self.act()
            )
            
            n_channels = cfg.model.conv_head.dim
        
        # static head
        self.static_head = nn.ConvTranspose1d(
            n_channels, n_features, cfg.model.static.conv_transpose.kernel_size, 
            stride = cfg.model.static.conv_transpose.stride, padding = cfg.model.static.conv_transpose.padding
        )
        
        self.static_pool = TemporalAttentionPooling(
            n_features, 
            dropout = cfg.model.static.attention.dropout
        )
        
        # dynamic head(s)
        if cfg.model.dynamic.conv_transpose.per_subject:
            self.dynamic_head = SubjectConvTransposeLoRA(
                n_subjects = n_subjects,
                n_hidden = n_channels,
                n_features = n_features,
                n_rank = cfg.model.dynamic.conv_transpose.rank
            )
        else:
            self.dynamic_head = nn.ConvTranspose1d(
                n_channels, n_features, cfg.model.static.conv_transpose.kernel_size, 
                stride = cfg.model.static.conv_transpose.stride, padding = cfg.model.static.conv_transpose.padding
            )
        
        if cfg.model.dynamic.attention.per_subject:
            self.dynamic_pool = TemporalAttentionPooling(
                n_features, 
                n_subjects = n_subjects, 
                dropout = cfg.model.dynamic.attention.dropout
            )
        else:
            self.dynamic_pool = TemporalAttentionPooling(
                n_features, 
                dropout = cfg.model.dynamic.attention.dropout
            )
        
        # dynamic gate (flexible residualisation)
        if cfg.model.dynamic.gate.enable:
            self.dynamic_gate = SubjectGate(
                n_subjects = n_subjects,
                n_features = n_features
            )
        
        # translation layer
        if cfg.model.translation.layer == 'subject_mlp':
            self.translation = SubjectMLP(
                n_subjects = n_subjects,
                n_features = n_features,
                n_depth = cfg.model.subject_mlp.depth,
                n_hidden = cfg.model.subject_mlp.hidden,
                act = self.act,
                dropout = cfg.model.subject_mlp.dropout
            )
        else:
            raise ValueError(f'Translation layer `{cfg.model.translation.layer}` unknown.')
        
        # translation gate (flexible residualisation)
        if cfg.model.translation.gate.enable:
            self.translation_gate = SubjectGate(
                n_subjects = n_subjects,
                n_features = n_features
            )
    
    def fw_translate(self, y: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        """
        """
        
        # translation
        trans = self.translation(y, subject_ids)                        # (batch, features)
        
        # residualise translation
        if self.cfg.model.translation.gate.enable:
            trans = self.translation_gate(y, trans, subject_ids)        # (batch, features)
        
        return trans

    def fw_static_dynamic(self, x: torch.Tensor, y: torch.Tensor, word_ids: torch.Tensor, subject_ids: torch.Tensor) -> tuple[torch.Tensor]:
        """
        """
        
        # spatial attention
        if self.cfg.model.spatial_attn.enable: 
            x = self.spatial_attn(x)                            # (batch, spatial, time)
        
        # linear layer
        if self.cfg.model.linear.enable:
            x = self.linear(x)                                  # (batch, spatial, time)
        
        # subject projection
        if self.cfg.model.subject_proj.enable:
            x = self.subject_proj(x, subject_ids)               # (batch, spatial, time)
        
        # convolution blocks
        if self.cfg.model.conv_blocks.enable:
            x = self.conv_blocks(x)                             # (batch, spatial, time)
        
        # convolution head
        if self.cfg.model.conv_head.enable:
            x = self.conv_head(x)                               # (batch, hidden, time)
        
        # static read-out
        static = self.static_pool(self.static_head(x))          # (batch, features, time)
        
        # dynamic head
        if self.cfg.model.dynamic.conv_transpose.per_subject:
            dynamic = self.dynamic_head(x, subject_ids)         # (batch, features, time)
        else:
            dynamic = self.dynamic_head(x)                      # (batch, features, time)
        
        # dynamic read-out
        if self.cfg.model.dynamic.attention.per_subject:
            dynamic = self.dynamic_pool(dynamic, subject_ids)   # (batch, features)
        else:
            dynamic = self.dynamic_pool(dynamic)                # (batch, features)
        
        # residualise dynamic
        if self.cfg.model.dynamic.gate.enable:
            dynamic = self.dynamic_gate(static, dynamic, subject_ids)   # (batch, features)

        return static, dynamic

    def fw_masks(self, word_ids: torch.Tensor, subject_ids: torch.Tensor):
        """
        """
        
        # setup base masks
        m_words = word_ids.unsqueeze(1) == word_ids.unsqueeze(0)
        m_subjects = subject_ids.unsqueeze(1) == subject_ids.unsqueeze(0)
        
        # setup static + dynamic
        m_static = m_words.clone()
        m_dynamic = m_words.clone()
        
        # setup conditionals
        if self.static_mask_subjects:
            m_static = m_static & m_subjects
        
        if self.dynamic_mask_subjects:
            m_dynamic = m_dynamic & m_subjects
        
        return m_static, m_dynamic
        
    def forward(self, x: torch.Tensor, y: torch.Tensor, word_ids: torch.Tensor, subject_ids: torch.Tensor, sentence_ids: torch.Tensor, gather: bool = True, weights: Optional[torch.Tensor] = None) -> tuple[torch.Tensor]:
        """
        """
        
        # get static and dynamic
        static, dynamic = self.fw_static_dynamic(x, y, word_ids, subject_ids)
        
        # translate
        trans = self.fw_translate(y, subject_ids)
        
        # if desired, gather now
        if self.batch_all_gather and gather:
            # produces (WORLD_SIZE * batch, ...) tensors
            static, dynamic, trans, y, word_ids, subject_ids = all_gather_group(
                (static, True),
                (dynamic, True),
                (trans, True),
                (y, False),
                (word_ids, False),
                (subject_ids, False)
            )
            
            if weights is not None:
                weights = all_gather(weights, grad = False)
        
        # compute masks
        mask_static, mask_dynamic = self.fw_masks(word_ids, subject_ids)
        
        # compute losses
        loss_static = self.scale_static * self.loss_static(static, y, mask_static, weights = weights)
        loss_dynamic = self.scale_dynamic * self.loss_dynamic(dynamic, trans, mask_dynamic, weights = weights)
        loss_trans = self.scale_trans * self.loss_trans(trans, y, weights = weights)
        
        return static, dynamic, trans, loss_static, loss_dynamic, loss_trans

class ConvTransformer(Conv):
    """
    """
    
    def __init__(self, 
                 C: int, T: int, F: int, 
                 n_subjects: int, sensor_coords: torch.Tensor, batch_size: int, 
                 cfg: DictConfig):
        """
        """
        
        # initialise the conv model
        super().__init__(
            C, T, F,
            n_subjects, sensor_coords, batch_size,
            cfg
        )
        
        # make sure we are sampling sentences
        if cfg.train.batch_sampler != 'sentence':
            raise ValueError(f'`ConvTransformer` model requires cfg.train.batch_sampler=`sentence`.')

        # setup transformer
        dim = F if bool(cfg.model.transformer.dim) else None
        self.transformer = ContinuousTransformerWrapper(
            dim_in = dim,
            dim_out = dim,
            use_abs_pos_emb = cfg.model.transformer.use_abs_pos_emb,
            max_seq_len = cfg.model.transformer.max_seq_len,
            attn_layers = Encoder(
                dim = F,
                depth = cfg.model.transformer.depth,
                heads = cfg.model.transformer.heads,
                rotary_pos_emb = cfg.model.transformer.rotary_pos_emb,
                attn_dropout = cfg.model.transformer.attn_dropout,
                attn_flash = cfg.model.transformer.attn_flash
            )
        )
    
    def fw_static_dynamic_transformer(self, static: torch.Tensor, dynamic: torch.Tensor, sentence_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        """
        
        # let's stack our data quickly to make this efficient
        x = torch.cat(
            (static, dynamic),
            dim = 0
        )
        
        sentence_ids = torch.cat(
            (sentence_ids, sentence_ids + sentence_ids.max() + 1),
            dim = 0
        )
        
        # make cont
        x = x.contiguous()
        sentence_ids = sentence_ids.contiguous()
        
        # grab dims (must be equal across static/dynamic anyway)
        N, F = x.shape
        
        # find sentences and counts
        unq_sids, n_counts = torch.unique_consecutive(sentence_ids, return_counts = True)
        B = unq_sids.numel()
        #L_max = int(n_counts.max().item())
        L_max = 128
        
        # create offsets
        offsets = torch.zeros(B, dtype = torch.long, device = x.device)
        offsets[1:] = n_counts.cumsum(0)[:-1]
        
        # build mask
        range_L = torch.arange(L_max, device = x.device) \
                    .unsqueeze(0).expand(B, L_max)
        mask = range_L < n_counts.unsqueeze(1) # (B, L_max)
        
        # gather padded data
        flat_idx = (offsets.unsqueeze(1) + range_L).clamp_max(N - 1)
        x_padded = torch.zeros(
            B, L_max, F, 
            device = x.device, 
            dtype = x.dtype
        )
        x_padded[mask] = x[flat_idx[mask]]
        
        # forward pass
        y_padded = self.transformer(x_padded, mask = mask)
        
        # unpad
        y = torch.empty_like(x)
        y[flat_idx[mask]] = y_padded[mask]
        
        # and unstack our data
        y_static = y[:static.shape[0]]
        y_dynamic = y[static.shape[0]:]
        
        return y_static, y_dynamic
        
    def forward(self, x: torch.Tensor, y: torch.Tensor, word_ids: torch.Tensor, subject_ids: torch.Tensor, sentence_ids: torch.Tensor, gather: bool = True, weights: Optional[torch.Tensor] = None) -> tuple[torch.Tensor]:
        """
        """
            
        # conv pass
        static, dynamic = self.fw_static_dynamic(x, y, word_ids, subject_ids)
        
        # transformer pass
        static, dynamic = self.fw_static_dynamic_transformer(static, dynamic, sentence_ids)
        
        # translation
        trans = self.fw_translate(y, subject_ids)
        
        # if desired, gather now
        if self.batch_all_gather and gather:
            # produces (WORLD_SIZE * batch, ...) tensors
            static, dynamic, trans, y, word_ids, subject_ids = all_gather_group(
                (static, True),
                (dynamic, True),
                (trans, True),
                (y, False),
                (word_ids, False),
                (subject_ids, False)
            )
            
            if weights is not None:
                weights = all_gather(weights, grad = False)
        
        # compute masks
        mask_static, mask_dynamic = self.fw_masks(word_ids, subject_ids)
        
        # compute losses
        loss_static = self.scale_static * self.loss_static(static, y, mask_static, weights = weights)
        loss_dynamic = self.scale_dynamic * self.loss_dynamic(dynamic, trans, mask_dynamic, weights = weights)
        loss_trans = self.scale_trans * self.loss_trans(trans, y, weights = weights)
        
        return static, dynamic, trans, loss_static, loss_dynamic, loss_trans

def load(train_data: WordSplit, n_channels: int, n_timepoints: int, n_features: int, n_subjects: int, sensor_coords: torch.Tensor, cfg: DictConfig) -> nn.Module:
    """
    """
    
    # determine effective batch sizes
    batch_size = cfg.train.word.batch_size
    
    if cfg.train.batch_sampler == 'sentence' and cfg.train.sentence.batch_in_sentences:
        batch_size = cfg.train.sentence.batch_size
        _, n_counts = torch.unique(torch.from_numpy(train_data.base_ds.hashes_int[train_data.indices]).float(), return_counts = True)
        batch_size *= n_counts.float().mean().detach().cpu().item()
    elif cfg.train.batch_sampler == 'sentence':
        batch_size = cfg.train.sentence.batch_size
    elif cfg.train.batch_sampler == 'bundle':
        batch_size = cfg.train.bundle.batch_W * cfg.train.bundle.batch_S * cfg.train.bundle.batch_K
    
    batch_size_eff = cfg.world_size * batch_size if cfg.train.batch_all_gather else batch_size
    
    # setup opts
    opts = [n_channels, n_timepoints, n_features, n_subjects, sensor_coords, batch_size_eff, cfg]
    
    # create model
    if cfg.model.name == 'conv':
        model = Conv(*opts)
    elif cfg.model.name == 'transformer':
        model = ConvTransformer(*opts)
    else:
        raise ValueError(f'Model `{cfg.model.name}` unknown.')

    # rewrite batchnorm for DDP support
    model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    
    # if required, load a pretrained model
    if cfg.model.pretrained.path is not None:
        checkpoint = torch.load(cfg.model.pretrained.path, 
                                weights_only = cfg.model.pretrained.weights_only)
        model.load_state_dict(checkpoint['model_state_dict'])

    # move to device
    model = model.cuda(cfg.local_rank)
    
    # if required, compile the model
    if cfg.model.compile.enable:
        model = torch.compile(model, mode = cfg.model.compile.mode)
    
    return model