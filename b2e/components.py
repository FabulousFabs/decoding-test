import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

from typing import Union, Optional

class SpatialFourierAttention(nn.Module):
    """Implements spatial attention based on fourier approach.
    
    Attributes
    ----------
    sensor_coords : torch.Tensor
        Coordinates of the sensors (C, 2).
    output_dim : int
        Dimensionality of outputs.
    pos_dim : int
        Dimensionality to use for frequency dimension.
    margin : float, default=0.2
        Margin by which we offset positions to offset phase.
    dropout : float, default = 0.2
        Probability of feature dropout.
    usage_penalty : float, default=0.0
        How strongly to penalise the attention weights.
    per_subject : bool, default=False
        Should attention be estimated per subject?
    n_subjects : int, default=1
        How many subjects are there?
    p_x : torch.Tensor
        Positional encoding in x.
    p_y : torch.Tensor
        Position encoding in y.
    heads : torch.Tensor
        The attention heads.
    
    Notes
    -----
    This implements the attention module originally described in:

        Défossez, A., Caucheteux, C., Rapin, J., Kabeli, O., & King, J.R. (2023). Decoding spech perception from non-invasive brain recordings. Nature Machine Intelligence, 5, 1097-1107. 10.1038/s42256-023-00714-5
    """
    
    def __init__(self, 
                 sensor_coords: torch.Tensor,
                 output_dim: int,
                 pos_dim: int = 512,
                 margin: float = 0.2,
                 dropout: float = 0.2,
                 usage_penalty: float = 0.0,
                 n_subjects: int = 1,
                 per_subject: bool = False):
        """Create a new SpatialFourierAttention layer.
        
        Parameters
        ----------
        sensor_coords : torch.Tensor
            Coordinates of the sensors (C, 2).
        output_dim : int
            Dimensionality of outputs.
        pos_dim : int
            Dimensionality to use for frequency dimension.
        margin : float, default=0.2
            Margin by which we offset positions to offset phase.
        dropout : float, default = 0.2
            Probability of feature dropout.
        usage_penalty : float, default=0.0
            How strongly to penalise the attention weights.
        per_subject : bool, default=False
            Should attention be estimated per subject?
        n_subjects : int, default=1
            How many subjects are there?
        """
        
        super().__init__()
        
        C, D = sensor_coords.shape
        assert D % 2 == 0, "sensor_coords should be (C, 2)"
        assert pos_dim % 2 == 0, "pos_dim must be even"
        
        # register fixed coords
        self.register_buffer('sensor_coords', sensor_coords) # (C, 2)
        self.output_dim = output_dim
        self.pos_dim = pos_dim
        self.margin = margin
        self.dropout = dropout
        self.usage_penalty = usage_penalty
        self.per_subject = per_subject
        self.n_subjects = n_subjects
        
        # precompute freqs, etc.
        n_freqs = int((pos_dim // 2) ** 0.5)
        freqs = torch.arange(n_freqs).float()
        width = 1 + 2 * margin
        scale = 2 * math.pi / width
        
        self.register_buffer('p_x', (freqs * scale).view(1, n_freqs, 1))
        self.register_buffer('p_y', (freqs * scale).view(1, 1, n_freqs))
        
        # setup heads (subjects, output_dim, pos_dim) or (output_dim, pos_dim)
        if per_subject:
            self.heads = nn.Parameter(torch.randn(n_subjects, output_dim, pos_dim) * pos_dim ** -0.5, requires_grad = True)
        else:
            self.heads = nn.Parameter(torch.randn(output_dim, pos_dim) * pos_dim ** -0.5, requires_grad = True)
        
        self._penalty = torch.tensor(0.0)
    
    @property
    def training_penalty(self):
        """Obtain the training penalty.
        
        Returns
        -------
        penalty : torch.Tensor
            Penalty to apply.
        """
        
        return self._penalty.to(self.heads.device)

    def forward(self, x: torch.Tensor, subject_ids: Union[torch.Tensor, None] = None) -> torch.Tensor:
        """Forward pass.
        
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, C, T).
        subject_ids : Union[torch.Tensor, None], default=None
            Input tensor indicating subjects of shape (B,), if required.
        
        Returns
        -------
        y : torch.Tensor
            Spatial attention tensor of shape (B, V, T).
        """
        
        # get shape
        B, C, T = x.shape
        
        # apply margins
        width = 1 + 2 * self.margin
        pos = self.sensor_coords * width - self.margin
        
        # split into x,y and reshape to (C, 1, 1)
        pos_x = pos[:,0].view(C, 1, 1)
        pos_y = pos[:,1].view(C, 1, 1)
        
        # compute fourier feature grid
        loc = pos_x * self.p_x + pos_y * self.p_y # (C, n_freqs, n_freqs)
        
        # flatten and sin/cos
        half = self.pos_dim // 2
        loc = loc.view(C, half) # (C, pos_dim / 2)
        pos_emb = torch.cat([torch.cos(loc), torch.sin(loc)], dim = -1) # (C, pos_dim)
        
        # expand to batch
        pos_emb = pos_emb.unsqueeze(0).expand(B, -1, -1) # (B, C, pos_dim)
        
        # select heads
        if self.per_subject:
            assert subject_ids is not None, "Must supply subject_ids if per_subject=True"
            H = self.heads[subject_ids] # (B, output_dim, pos_dim)
            _, cout, pos_dim = self.heads.shape
        else:
            H = self.heads.unsqueeze(0).expand(B, -1, -1) # (B, output_dim, pos_dim)
        
        # compute scores
        scores = torch.einsum('bcd,bod->boc', pos_emb, H) # (B, output_dim, C)
        
        # apply masks
        if self.training and self.dropout > 0:
            centre = torch.rand(2, device = self.sensor_coords.device)
            banned = (self.sensor_coords - centre).norm(dim = -1) <= self.dropout # (C,)
            banned = banned.expand(scores.shape[0], scores.shape[1], -1)
            scores[banned] += float('-inf')
        
        # apply softmax
        weights = F.softmax(scores, dim = 2) # (B, output_dim, C)
        out = torch.einsum('bct,boc->bot', x, weights) # (B, output_dim, T)
        
        # usage penalty
        if self.training and self.usage_penalty > 0:
            usage = weights.mean(dim = (0, 1)).sum()
            self._penalty = self.usage_penalty * usage
        
        return out

class SubjectLayers(nn.Module):
    """Implements a subject-specific 1x1 convolution.
    
    Attributes
    ----------
    weights : torch.Tensor
        Convolution weights of shape (n_subjects, in_channels, out_channels).
    
    Notes
    -----
    This was originally described in:
    
        Défossez, A., Caucheteux, C., Rapin, J., Kabeli, O., & King, J.R. (2023). Decoding spech perception from non-invasive brain recordings. Nature Machine Intelligence, 5, 1097-1107. 10.1038/s42256-023-00714-5
    """
    
    def __init__(self, n_subjects: int, in_channels: int, out_channels: int, init_id: bool = True):
        """Create a set of SubjectLayers.
        
        Parameters
        ----------
        n_subjects : int
            Number of subjects to model.
        in_channels : int
            Number of input channels.
        out_channels : int
            Number of output channels.
        init_id : bool, default=True
            Should we initialise weights as an identity matrix (only possible if in_channels == out_channels).
        """
        
        super().__init__()
        
        # setup layers
        self.weights = nn.Parameter(torch.randn(n_subjects, in_channels, out_channels))
        
        if init_id:
            assert in_channels == out_channels, "in_channels must equal out_channels in SubjectLayers if init_id=True."
            
            with torch.no_grad():
                eye = torch.eye(in_channels, device = self.weights.device)
                self.weights.data.copy_(eye.unsqueeze(0).expand(n_subjects, -1, -1))
        
        self.weights.data *= in_channels ** -0.5
    
    def forward(self, x: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        x : torch.Tensor
            Input tensor of shape (B, V, T)
        subject_ids : torch.Tensor
            Subject identifiers of shape (B,)
        """
        
        # gather weights
        W = self.weights[subject_ids.long()] # (B, C, D)
        
        return torch.einsum('bct,bcd->bdt', x, W) # (B, D, T)

class LayerScale(nn.Module):
    """https://arxiv.org/pdf/2103.17239.pdf
    """
    
    def __init__(self, channels: int, init: float = 0.1, boost: float = 5.0):
        """
        """
        
        super().__init__()
        
        self.scale = nn.Parameter(torch.zeros(channels, requires_grad = True))
        self.scale.data[:] = init / boost
        self.boost = boost
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        """
        
        return (self.boost * self.scale[:,None]) * x

class ConvolutionBlock(nn.Module):
    """
    """
    
    def __init__(self, 
                 input_dim: int,
                 output_dim: int,
                 kernel_size: int = 3,
                 k: int = 0,
                 K: int = 0,
                 dropout: float = 0.1,
                 norm: bool = True,
                 norm_by: str = 'batch',
                 norm_shape: list = None,
                 act: nn.Module = nn.GELU,
                 scale: bool = True):
        """
        """
        
        super().__init__()
        
        # setup layers
        d1 = 2 ** ((2 * k) % K)
        d2 = 2 ** ((2 * k + 1) % K)
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.scale = scale
        
        # setup block1
        block1 = [nn.Conv1d(input_dim, output_dim, kernel_size,
                      padding = (kernel_size // 2) * d1,
                      dilation = d1)]
        if norm & (norm_by == 'batch'):
            block1 += [nn.BatchNorm1d(output_dim)]
        elif norm & (norm_by == 'layer'):
            block1 += [nn.LayerNorm(norm_shape)]
        elif norm:
            raise ValueError(f'Norm `{norm_by}` unknown.')
        block1 += [act(), nn.Dropout(dropout)]
        self.block1 = nn.Sequential(*block1)
        
        if scale: 
            self.scale1 = LayerScale(output_dim)
        
        # setup block2
        block2 = [nn.Conv1d(output_dim, output_dim, kernel_size,
                      padding = (kernel_size // 2) * d2,
                      dilation = d2)]
        if norm & (norm_by == 'batch'):
            block2 += [nn.BatchNorm1d(output_dim)]
        elif norm & (norm_by == 'layer'):
            block2 += [nn.LayerNorm(norm_shape)]
        elif norm:
            raise ValueError(f'Norm `{norm_by}` unknown.')
        block2 += [act(), nn.Dropout(dropout)]
        self.block2 = nn.Sequential(*block2)
        
        if scale:
            self.scale2 = LayerScale(output_dim)
        
        # setup block3
        self.block3 = nn.Sequential(
            nn.Conv1d(output_dim, 2 * output_dim, kernel_size,
                      padding = (kernel_size // 2) * 1,
                      dilation = 1),
            nn.GLU(dim = 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        """
        
        # first pass (with skip, if possible)
        if x.shape[1] == self.output_dim:
            y = x + self.block1(x)
        else:
            y = self.block1(x)
        
        # scale first pass, if desired
        if self.scale:
            y = self.scale1(y)
        
        # second pass (with skip)
        y = y + self.block2(y)
        
        # scale second pass, if desired
        if self.scale:
            y = self.scale2(y)
        
        # third pass
        y = self.block3(y)
        
        return y

class TemporalAttentionPooling2(nn.Module):
    """
    Safari, P, India, M., & Hernando, J. (2020). Self-attention encoding and pooling for speaker recognition. arXiv. 10.48550/arXiv.2008.01077
    """
    
    def __init__(self, 
                 feature_dim: int,
                 n_subjects: Union[None, int] = None,
                 dropout: float = 0.2):
        """
        """
        
        super().__init__()
        
        # setup layer
        self.feature_dim = feature_dim
        self.n_subjects = n_subjects
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.tensor(feature_dim))
        
        if n_subjects is None:
            self.per_subject = False
            self.Q = nn.Parameter(torch.randn(feature_dim) * feature_dim ** -0.5)
        else:
            self.per_subject = True
            self.Q = nn.Parameter(torch.randn(n_subjects, feature_dim) * feature_dim ** -0.5)
    
    def forward(self, x: torch.Tensor, subject_ids: Union[torch.Tensor, None] = None) -> torch.Tensor:
        """
        """
        
        # reshape
        B, H, T = x.shape
        x_t = x.permute(0, 2, 1) # (B, T, H)
        
        # select query
        if self.per_subject:
            assert subject_ids is not None, "per_subject=True requires subject_ids!=None for TemporalAttentionPooling."
            Q = self.Q[subject_ids] # (B, F)
        else:
            Q = self.Q.unsqueeze(0).expand(B, -1) # (B, F)
        
        # compute scores
        scores = torch.einsum('bth,bh->bt', x_t, Q) / self.scale # (B, T)
        
        # compute attention
        attention = F.softmax(scores, dim = 1) # (B, T)
        
        # apply dropout
        x_t = self.dropout(x_t) # (B, T)
        
        # apply attention
        pooled = torch.bmm(attention.unsqueeze(1), x_t).squeeze(1) # (B, F)
        
        return pooled

class TemporalAttentionPooling3(nn.Module):
    """
    Single-head self-attention pooling with optional per-subject queries.
    Collapses a sequence of shape (B, feature_dim, T) into (B, feature_dim).

    If n_subjects is provided, learns a separate attention query for each subject.
    """
    def __init__(self, feature_dim: int, n_subjects: int = None, dropout: float = 0.1):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_subjects = n_subjects
        # dropout applied to attention weights
        self.dropout = nn.Dropout(dropout)
        # projection to compute non-linear attention features
        self.proj = nn.Linear(feature_dim, feature_dim)
        # attention query vector(s)
        if n_subjects is None:
            # single shared query
            self.v = nn.Parameter(torch.randn(feature_dim) * (feature_dim ** -0.5))
        else:
            # one query per subject
            self.v = nn.Parameter(torch.randn(n_subjects, feature_dim) * (feature_dim ** -0.5))

    def forward(self, x: torch.Tensor, subject_ids: torch.Tensor = None) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, feature_dim, T).
        subject_ids : torch.Tensor, optional
            Long tensor of shape (B,) containing subject indices when using per-subject queries.

        Returns
        -------
        torch.Tensor
            Pooled output of shape (B, feature_dim).
        """
        B, H, T = x.shape
        # reshape to (B, T, H)
        x_t = x.transpose(1, 2)
        # non-linear projection
        u = torch.tanh(self.proj(x_t))  # (B, T, H)
        # select query vector(s)
        if self.n_subjects is not None:
            assert subject_ids is not None, "subject_ids must be provided when n_subjects is set"
            v = self.v[subject_ids]       # (B, H)
        else:
            v = self.v.unsqueeze(0).expand(B, -1)  # (B, H)
        # compute attention scores: (B, T)
        scores = torch.einsum('bth,bh->bt', u, v)
        # normalize to get weights
        alpha = F.softmax(scores, dim=1)  # (B, T)
        # apply dropout on attention weights
        alpha = self.dropout(alpha)
        # weighted sum of original features
        pooled = torch.einsum('bt,bth->bh', alpha, x_t)  # (B, H)
        return pooled

class TemporalAttentionPooling(nn.Module):
    """
    Single‐head attention pooling over the time dimension.

    Args:
        embed_dim:       number of features F
        n_subjects:      if provided, learn one query vector per subject ID [0..n_subjects-1]
    """
    def __init__(self, embed_dim: int, n_subjects: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_subjects = n_subjects

        # learnable key/value projections
        self.to_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.to_v = nn.Linear(embed_dim, embed_dim, bias=False)

        if n_subjects is not None:
            # one query vector per subject
            self.subject_query = nn.Embedding(n_subjects, embed_dim)
        else:
            # a single global query
            self.query = nn.Parameter(torch.randn(embed_dim))

    def forward(self, 
                x: torch.Tensor, 
                subject_ids: Optional[torch.Tensor] = None
               ) -> torch.Tensor:
        """
        Args:
            x:            (B, F, T) — batch of feature×time
            subject_ids:  (B,)  — integer IDs in [0..n_subjects-1]; required if n_subjects was set

        Returns:
            context:      (B, F)  — pooled features
            attn_weights: (B, T)  — softmax weights over time
        """
        
        b, f, t = x.shape
        assert f == self.embed_dim, f"expected F={self.embed_dim}, got F={f}"

        # move time to sequence dimension
        x_t = x.permute(0, 2, 1)       # (B, T, F)

        # compute keys and values
        K = self.to_k(x_t)            # (B, T, F)
        V = self.to_v(x_t)            # (B, T, F)

        # select or build query
        if self.n_subjects is not None:
            if subject_ids is None:
                raise ValueError("subject_ids must be provided when n_subjects is set")
            # (B, F)
            Q = self.subject_query(subject_ids)
        else:
            # expand the single global query to batch
            Q = self.query.unsqueeze(0).expand(b, -1)  # (B, F)

        # scaled dot‐product: score each time step t by Qᵀ·Kₜ
        # scores: (B, T)
        scores = torch.einsum('btf,bf->bt', K, Q)  
        scores = scores / math.sqrt(self.embed_dim)

        # normalize over time
        attn_weights = F.softmax(scores, dim=1)      # (B, T)

        # weighted sum of V over time → (B, F)
        context = torch.einsum('btf,bt->bf', V, attn_weights)

        return context#, attn_weights

class SubjectConvTransposeLoRA(nn.Module):
    """
    """
    
    def __init__(self,
                 n_subjects: int = 1,
                 n_hidden: int = 600,
                 n_features: int = 50,
                 n_rank: int = 128):
        """
        """
        
        super().__init__()
        
        # shared base deconvolution
        self.shared = nn.ConvTranspose1d(n_hidden, 
                                         n_features, 
                                         kernel_size = 1,
                                         stride = 1,
                                         padding = 0,
                                         bias = True)
        
        # setup parameters
        self.n_subjects = n_subjects
        self.n_rank = n_rank
        
        # setup subject-specific low rank factors
        self.U = nn.Parameter(torch.randn(n_subjects, n_rank, n_hidden) * n_hidden ** -0.5)
        self.V = nn.Parameter(torch.randn(n_subjects, n_features, n_rank) * n_rank ** -0.5)
    
    def forward(self, x: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        """
        """
        
        # shared convolution
        y_s = self.shared(x) # (batch, features, time)
        
        # compute low-rank residual
        U = self.U[subject_ids] # (batch, rank, hidden)
        V = self.V[subject_ids] # (batch, features, rank)
        
        # residual convolutions
        y_u = torch.einsum('brh,bht->brt', U, x) # (batch, rank, time)
        y_r = torch.einsum('bfr,brt->bft', V, y_u) # (batch, features, time)
        
        return y_s + y_r

class SubjectMLP(nn.Module):
    """
    """
    
    def __init__(self,
                 n_subjects: int = 1, 
                 n_features: int = 50, 
                 n_depth: int = 2,
                 n_hidden: int = 50,
                 act: nn.Module = nn.GELU,
                 dropout: float = 0.2):
        """
        """
        
        super().__init__()
        
        # setup parameters
        self.n_subjects = n_subjects
        self.n_features = n_features
        self.n_depth = n_depth
        self.n_hidden = n_hidden
        
        # setup input projections
        self.proj_in = nn.Sequential(
            nn.Linear(n_features, n_hidden),
            act(),
            *(sum([[nn.Linear(n_hidden, n_hidden), act()] for _ in range(n_depth - 1)], [])),
            nn.Dropout(dropout)
        )
        
        # setup shared weights
        self.shared = nn.Sequential(
            nn.Linear(n_hidden, n_hidden),
            act(),
            *(sum([[nn.Linear(n_hidden, n_hidden), act()] for _ in range(n_depth - 1)], [])),
            nn.Dropout(dropout)
        )
        
        # setup individual
        self.individual = nn.Parameter(torch.zeros(n_depth, n_subjects, n_hidden, n_hidden))
        self.individual_acts = nn.ModuleList([act() for _ in range(n_depth)])
        self.individual_drop = nn.ModuleList([nn.Dropout(dropout) for _ in range(n_depth)])
        
        # setup output projections
        self.proj_out = nn.Sequential(
            *(sum([[nn.Linear(n_hidden, n_hidden), act()] for _ in range(n_depth - 1)], [])),
            nn.Linear(n_hidden, n_features)
        )
    
    def forward(self, x: torch.Tensor, subject_ids: torch.Tensor):
        """
        """
        
        # input projection
        x = self.proj_in(x)
        
        # shared projection
        x_s = self.shared(x)
        
        # individual projection
        for i in range(self.n_depth):
            x = x + self.individual_drop[i](
                self.individual_acts[i](
                    torch.einsum(
                        'bij,bj->bi', 
                        self.individual[i,subject_ids],
                        x
                    )
                )
            )
        
        # output projection
        x = self.proj_out(x_s + x)
        
        return x

class SubjectGate(nn.Module):
    """
    """
    
    def __init__(self, n_subjects: int = 1, n_features: int = 50):
        """
        """
        
        super().__init__()
        
        self.gate = nn.Parameter(torch.randn(n_subjects, n_features) * n_features ** -0.5)
    
    def forward(self, x: torch.Tensor, y: torch.Tensor, subject_ids: torch.Tensor) -> torch.Tensor:
        """
        """
        
        lam = torch.sigmoid(self.gate[subject_ids])
        
        return x + lam * y

def all_gather(x: torch.Tensor, grad: bool = True) -> torch.Tensor:
    """
    """
    
    # grab ddp info
    world = dist.get_world_size()
    rank = dist.get_rank()
    
    # prepare data
    x = x.contiguous()
    
    # share local length
    local_n = torch.tensor([x.size(0)], device = x.device, dtype = torch.long)
    sizes = [torch.zeros_like(local_n) for _ in range(world)]
    dist.all_gather(sizes, local_n)
    
    sizes = torch.stack([t.squeeze(0) for t in sizes])
    max_n = int(sizes.max().item())
    
    # pad local data
    pad_shape = list(x.shape)
    pad_shape[0] = max_n
    x_pad = x.new_zeros(pad_shape)
    x_pad.narrow(0, 0, x.size(0)).copy_(x)
    
    # gather data    
    if grad:
        # autograd-safe
        gathered = dist.nn.functional.all_gather(x_pad)
    else:
        # without grad
        gathered = [torch.empty_like(x_pad) for _ in range(world)]
        dist.all_gather(gathered, x_pad)
    
    # slice data back to remove padding
    parts = [g.narrow(0, 0, int(sizes[r].item())) for r, g in enumerate(gathered)]
    x_all = torch.cat(parts, dim = 0)

    return x_all
    
def all_gather_group(*args) -> tuple[torch.Tensor]:
    """
    """
    
    out = ()
    
    for arg in args:
        if arg[1]: out = (*out, all_gather(arg[0], grad = True),)
        else: out = (*out, all_gather(arg[0], grad = False))
    
    return out