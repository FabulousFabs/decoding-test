"""Collections of classes for data loading and handling.
"""

import h5py
import numpy as np
from pathlib import Path
from collections import defaultdict
from sklearn.preprocessing import RobustScaler

import torch
import torch.nn.functional as F
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import Sampler, DataLoader, Dataset, get_worker_info

from omegaconf import DictConfig
from loguru import logger

from typing import Union, Any, Dict, Iterator, List, Tuple, Optional

class WordData(Dataset):
    """Class for handling the full word-based dataset.
    
    Attributes
    ----------
    h5_dir : pathlib.Path
        Path to individual h5 files.
    files : List[str]
        All subject files in h5_dir.
    static_embedding : Any
        Embedding structure (gensim).
    words : np.ndarray[str]
        All word tags.
    subs : np.ndarray[int]
        All subject tags.
    lengths : np.ndarray[int]
        Length descriptors for all subject tags.
    cum_lengths : np.ndarray[int]
        Cumulative list for length of all subjects.
    total_len : int
        The total length of h5 files, concatenated.
    subj_by_idx : np.ndarray[int]
        Subject identifier given word index.
    local_by_idx : np.ndarray[int]
        Translation from global indices over h5 files to local indices within h5 files.
    unq_words : np.ndarray[str]
        List of unique words.
    unq_subs : np.ndarray[int]
        List of unique subjects.
    words_int : np.ndarray[int]
        List of all words as integers, for easier lookup.
    unq_embs : np.ndarray[float]
        List containing all static embeddings for all unique words.
    index : np.ndarray[int]
        Array containing all positions in full buffer as index[word][subject].
    _h5_handles : Dict[h5py.File]
        Stores handles for accessing all individual h5 files.
    """
    
    def __init__(self, 
                 dataset: str = 'meg-masc', 
                 embedding: Any = None,
                 preload_cpu: bool = False,
                 logger: Any = None,
                 sample_n_subjects: Optional[int] = None,
                 scalers: DictConfig = None,
                 seed: int = 42):
        """Create a new dataset.
        
        Parameters
        ----------
        dataset : str, default='meg-masc'
            Name of the dataset to load. Must exist in `./data/{dataset}/`.
        embedding : Any, default=None
            Embedding structure to use (gensim).
        """
        
        # setup files
        self.dataset = dataset
        self.h5_dir = Path(f'./data/{dataset}/h5/')
        self.files = sorted(self.h5_dir.glob('sub-*.h5'))
        
        if sample_n_subjects is not None:
            # if required, subsample subjects
            rng = np.random.RandomState(seed) if seed is not None else np.random
            self.files = rng.choice(np.array(self.files), replace = False, size = (sample_n_subjects,)).tolist()
        
        self.preload_cpu = preload_cpu
        self.data_ = []
        self.scalers = scalers
        
        # set static embedding
        assert embedding is not None, "embedding must be embedding structure, not None."
        self.static_embedding = embedding
        
        # arrays to build index
        all_hashes = []
        all_tags = []
        all_subj = []
        lengths = []
        
        # read tags & lengths, then close so we can still pickle this for n_workers
        for subj_idx, fn in enumerate(self.files):
            with h5py.File(fn, 'r', swmr = True) as hf:
                tags = hf['tags'][:]
                hashes = hf['hashes'][:]
                ex = hf['epochs'][0]
                self.C, self.T = ex.shape
                
                # if preloading is required, do it now
                if self.preload_cpu:
                    if logger is not None:
                        logger.info(f'Preloading data... {subj_idx}/{len(self.files)}')
                    
                    self.data_.append(hf['epochs'][:])
                
            n_i = tags.shape[0]
            all_hashes.append(hashes.astype(str))
            all_tags.append(tags.astype(str))
            all_subj.append(np.full(n_i, subj_idx, dtype = int))
            lengths.append(n_i)

        # flatten
        self.hashes = np.concatenate(all_hashes)
        self.words = np.concatenate(all_tags)
        self.subs = np.concatenate(all_subj)
        self.lengths = np.array(lengths)
        
        # there may occasionally be tags that are improperly
        # segmented (from a single-word point of view)
        # fix them here
        req_fix = {'It s': 'Its'}
        for k in req_fix: self.words[self.words == k] = req_fix[k]
        
        # cumulative lengths
        self.cum_lengths = np.concatenate(([0], np.cumsum(self.lengths)))
        self.total_len = int(self.cum_lengths[-1])
        
        # setup lazy vectors
        self.subj_by_idx = self.subs
        self.local_by_idx = np.arange(self.total_len)
        for subj in range(len(self.lengths)):
            start = self.cum_lengths[subj]
            self.local_by_idx[start:start + self.lengths[subj]] -= start
        
        # integerise
        self.unq_hashes = np.unique(self.hashes)
        self.unq_words = np.unique(self.words)
        self.unq_subs = np.unique(self.subs)
        
        # find sentences and hashes
        current_sentence = None
        sentence_n = -1
        self.hashes_int = np.zeros_like(self.words, dtype = int)
        self.sentences_int = np.zeros_like(self.words, dtype = int)
        
        for i, hash in enumerate(self.hashes):
            if hash != current_sentence:
                current_sentence = hash
                sentence_n += 1
            
            self.sentences_int[i] = sentence_n
        
        for i, hash in enumerate(self.unq_hashes):
            self.hashes_int[self.hashes == hash] = i
        
        # find words
        self.words_int = np.zeros_like(self.words, dtype = int)
        self.words_cnt = np.zeros(self.unq_words.shape[0], dtype = int)
        for i, w in enumerate(self.unq_words):
            mask = self.words == w
            self.words_int[mask] = i
            self.words_cnt[i] = mask.sum()
        
        self.unq_embs = np.vstack([
            self.static_embedding[w.lower()]
            for w in self.unq_words
        ]).astype(np.float32)
        
        # build the index for sampling
        self.index = defaultdict(lambda: defaultdict(list))
        for gi in range(self.total_len):
            wi = int(self.words_int[gi])
            si = int(self.subs[gi])
            self.index[wi][si].append(gi)
        
        # setup data scalers
        self.center_ = torch.zeros((np.unique(self.subs).shape[0],)).unsqueeze(-1).unsqueeze(-1).float()
        self.scale_ = torch.ones((np.unique(self.subs).shape[0],)).unsqueeze(-1).unsqueeze(-1).float()
        self.center_y_ = torch.zeros((self.unq_embs.shape[1],))
        self.scale_y_ = torch.ones((self.unq_embs.shape[1],))
        self.cache_key = None
        
        if self.scalers.norm_emb:
            self.unq_embs = np.linalg.norm(self.unq_embs, dim = -1)
    
    def fit_scalers(self, train: np.ndarray, logger: Any = None):
        """
        """
        
        # check rank
        if not torch.distributed.is_available() or not torch.distributed.is_initialized():
            raise RuntimeError('Distributed torch not available or not initialised.')
        rank = torch.distributed.get_rank()
        
        # hash our indices
        import hashlib, os
        self.cache_key = hashlib.sha256((','.join(train.astype(str).tolist())).encode()).hexdigest()
        
        # check if this has previously been cached
        path = f'./data/{self.dataset}/cache/'
        f_path = Path(path)
        f_path.mkdir(parents = True, exist_ok = True)
        
        current_cache = f'./data/{self.dataset}/cache/{self.cache_key}.pt'
        
        if os.path.exists(current_cache):
            cache = torch.load(current_cache, weights_only = True)
            
            if self.scalers.apply_meg:
                self.center_ = cache['center_']
                self.scale_ = cache['scale_']
            
            if self.scalers.apply_emb:
                self.center_y_ = cache['center_y_']
                self.scale_y_ = cache['scale_y_']
            
            return

        # otherwise, setup dummies
        center = []
        scale = []
        all_subs = np.unique(self.subs)
        
        for i, subj in enumerate(all_subs):
            # log
            if (rank == 0) and (logger is not None): 
                logger.info(f'Fitting scalers... {i}/{len(all_subs)}')
            
            # find indices
            indc = train[self.subs[train] == subj]
            local = self.local_by_idx[indc]
            
            # check handles
            if not hasattr(self, '_h5_handles'):
                self._h5_handles = {}
            
            if subj not in self._h5_handles:
                self._h5_handles[subj] = h5py.File(self.files[subj], 'r', swmr = True)
            
            # read data
            if self.preload_cpu:
                x = self.data_[subj][local]
            else:
                x = self._h5_handles[subj]['epochs'][local]
            
            # get dims
            N, C, T = x.shape
            
            # fit the scaler
            scaler = RobustScaler()
            scaler.fit(x.swapaxes(1, 2).reshape((N * T, C)))
            
            # save data
            center.append(scaler.center_)
            scale.append(scaler.scale_)
        
        # overwrite scalers
        center_ = torch.from_numpy(np.array(center)).float().unsqueeze(-1)
        scale_ = torch.from_numpy(np.array(scale)).float().unsqueeze(-1)
        
        if self.scalers.apply_meg:
            self.center_ = center_
            self.scale_ = scale_
        
        # fit y scalers
        unq_words = np.unique(self.words_int[train])
        center_y_ = torch.from_numpy(self.unq_embs[unq_words].mean(0)).float()
        scale_y_ = torch.from_numpy(self.unq_embs[unq_words].std(0)).float()
        
        if self.scalers.apply_emb:
            self.center_y_ = center_y_
            self.scale_y_ = scale_y_
        
        # if we are rank zero, we also want to cache these
        if rank == 0:
            torch.save(
                {
                    'center_': self.center_, 
                    'scale_': self.scale_,
                    'center_y_': center_y_,
                    'scale_y_': scale_y_
                }, 
                current_cache
            )
    
    def __len__(self) -> int:
        """Return the total number of epochs in the dataset.
        
        Returns
        -------
        total_len : int
            Total number of epochs in the dataset.
        """
        
        return self.total_len

    def __getitem__(self, gi: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get method by global index.
        
        Parameters
        ----------
        gi : int
            Global index of the item.
        
        Returns
        -------
        x : torch.Tensor
            Epoch data (channels, time).
        e : torch.Tensor
            Corresponding embedding (features,).
        w : torch.Tensor
            Corresponding integer word tag (1,).
        s : torch.Tensor
            Corresponding integer subject tag (1,).
        h : torch.Tensor
            Corresponding integer sentence tag (1,).
        """
        
        # locate item
        subj = self.subj_by_idx[gi]
        local = self.local_by_idx[gi]
        
        if self.preload_cpu:
            # grab from preloaded
            x = torch.from_numpy(self.data_[subj][local]).float()
        else:
            # grab handle
            trl = self._h5_handles[subj]['epochs'][local]
            
            # read trial
            x = torch.from_numpy(trl).float()
        
        # scale and clamp trial
        x = (x - self.center_[subj]) / self.scale_[subj] # scale data
        
        if self.scalers.clip_meg:
            x = torch.clamp(x, min = -5, max = 5) # clamp data
        
        # read embedding
        e = torch.from_numpy(self.unq_embs[self.words_int[gi]]).float()
        
        # scale and clamp embedding
        e = (e - self.center_y_) / self.scale_y_ # scale data
        
        if self.scalers.clip_emb:
            e = torch.clamp(e, min = -5, max = 5) # clamp data
        
        # read word/subject/sentence
        w = torch.tensor(self.words_int[gi], dtype = torch.long)
        s = torch.tensor(self.subs[gi], dtype = torch.long)
        h = torch.tensor(self.hashes_int[gi], dtype = torch.long)

        return x, e, w, s, h

    def __del__(self):
        """Destructor that releases all h5 handles.
        """
        
        # release h5 handles
        if hasattr(self, '_h5_handles'):
            for handle in self._h5_handles.values():
                handle.close()

def init_worker_load_h5(worker_id: int):
    """Function that, on worker startup, collects h5 handles.
    
    Parameters
    ----------
    worker_id : int
        The identifier of the current worker.
    """
    
    # grab dataset
    ds = get_worker_info().dataset
    if hasattr(ds, 'base_ds'): ds = ds.base_ds
    
    # preopen handles
    if hasattr(ds, '_h5_handles') == False:
        ds._h5_handles = {
            i: h5py.File(fn, 'r', swmr = True)
            for i, fn in enumerate(ds.files)
        }

class WordSplit(Dataset):
    """Class to split a full dataset into a subset.
    
    Attributes
    ----------
    base_ds : WordData
        The base dataset we are inheriting.
    indices : List[int]
        A list of the indices in our dataset.
    unq_embs : np.ndarray[float]
        Static embeddings for all unique words.
    unq_words : np.ndarray[str]
        All unique words.
    index : List[List[int]]
        Index structure into the dataset, refer to WordData.index.
    subs : np.ndarray[int]
        List of all subject tags.
    words : np.ndarray[str]
        List of all word tags.
    """
    
    def __init__(self, 
                 base_ds: WordData, 
                 indices: np.ndarray):
        """Create a new split of the data.
        
        Parameters
        ----------
        base_ds : WordData
            The base dataset we are inheriting.
        indices : np.ndarray
            The word indices to use for this split.
        """
        
        super().__init__()
        
        # identification
        self.base_ds = base_ds
        self.indices = list(indices)
        
        # grab base attributes
        self.unq_embs = base_ds.unq_embs
        self.unq_words = base_ds.unq_words
        
        # build the local index
        self.index = defaultdict(lambda: defaultdict(list))
        self.subs = []
        self.words = []
        
        for local_idx, global_idx in enumerate(self.indices):
            w = int(base_ds.words_int[global_idx])
            s = int(base_ds.subs[global_idx])
            self.words.append(w)
            self.subs.append(s)
            self.index[w][s].append(local_idx)
        
        self.subs = np.array(self.subs)
        self.words = np.array(self.words)
        
        # build counts
        self.words_cnt = np.zeros_like(base_ds.words_cnt)
        unq_words = np.unique(base_ds.words_int)
        
        for i, word in enumerate(unq_words):
            mask = self.words == word
            self.words_cnt[i] = mask.sum()
    
    def __len__(self) -> int:
        """Obtain full length of this split.
        
        Returns
        -------
        total_samples : int
            Length of the samples in this split.
        """
        
        return len(self.indices)

    def __getitem__(self, local_idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Get data for epoch at local index.
        
        Parameters
        ----------
        local_idx : int
            Local index to obtain.
        
        Returns
        -------
        x : torch.Tensor
            Epoch data (channels, time).
        e : torch.Tensor
            Corresponding embedding (features,).
        w : torch.Tensor
            Corresponding integer word tag (1,).
        s : torch.Tensor
            Corresponding integer subject tag (1,).
        h : torch.Tensor
            Corresponding integer sentence tag (1,).
        """
        
        # map local
        g = self.indices[local_idx]
        
        # obtain from base dataset
        return self.base_ds[g]

def split_hashed_train_val_test(dataset: WordData,
                                share_val: float = 0.1,
                                share_test: float = 0.1,
                                random_state: Union[None, int] = None,
                                logger: Any = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, WordSplit, WordSplit, WordSplit]:
    """
    """
    
    # setup random state
    rng = np.random.RandomState(random_state) if random_state is not None else np.random
    
    # grab unique identifiers
    unq_words, unq_counts = np.unique(dataset.words_int, return_counts = True)
    unq_hashes, unq_counts_h = np.unique(dataset.hashes, return_counts = True)
    unq_subs = np.unique(dataset.subs)
    
    # grab validation and test sets
    n_valid, n_test = int(unq_hashes.shape[0] * share_val), int(unq_hashes.shape[0] * share_test)
    h_valid = rng.choice(unq_hashes, size = (n_valid,), replace = False)
    h_test = rng.choice(np.setdiff1d(unq_hashes, h_valid), size = (n_test,), replace = False)
    valid_idxs = np.nonzero(np.isin(dataset.hashes, h_valid))[0]
    test_idxs = np.nonzero(np.isin(dataset.hashes, h_test))[0]
    train_idxs = np.setdiff1d(np.arange(dataset.hashes.shape[0]), np.concatenate((valid_idxs, test_idxs)))
    
    # grab individual words
    train = np.unique(dataset.words_int[train_idxs])
    valid = np.unique(dataset.words_int[valid_idxs])
    test = np.unique(dataset.words_int[test_idxs])
    
    # fit scalers on training data (inherited by splits)
    dataset.fit_scalers(train_idxs, logger = logger)
    
    # build subsets
    train_subset = WordSplit(dataset, train_idxs)
    val_subset = WordSplit(dataset, valid_idxs)
    test_subset = WordSplit(dataset, test_idxs)
    
    return (train, valid, test,
            train_idxs, valid_idxs, test_idxs,
            train_subset, val_subset, test_subset)

def split_bundled_train_val_test(dataset: WordData, 
                                 share_val: float = 0.1, 
                                 share_test: float = 0.1, 
                                 random_state: Union[None, int] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, WordSplit, WordSplit, WordSplit]:
    """Split a full dataset into train, validation and test sets.
    
    Parameters
    ----------
    dataset : WordData
        Full dataset to split.
    share_val : float, default=0.1
        How big of a share of the unique words should we use for the validation set?
    share_test : float, default=0.1
        How big of a share of the unique words should we use for the test set?
    random_state : Union[None, int], default=None
        If necessary, what random seed should we use?
    
    Returns
    -------
    train_words : np.ndarray[int]
        Unique indices of words in training set.
    val_words : np.ndarray[int]
        Unique indices of words in validation set.
    test_words : np.ndarray[int]
        Unique indices of words in test set.
    train_subset : WordSplit
        Training subset.
    val_subset : WordSplit
        Validation subset.
    test_subset : WordSplit
        Test subset.
    """
    
    # setup random state
    rng = np.random.RandomState(random_state) if random_state is not None else np.random
    
    # sample train/val/test split
    unq = np.unique(dataset.words_int)
    n_test = max(1, int(len(unq) * share_test))
    n_val = max(1, int(len(unq) * share_val))
    test_words = rng.choice(unq, size = n_test, replace = False)
    val_words = rng.choice(np.setdiff1d(unq, test_words), size = n_val, replace = False)
    train_words = np.setdiff1d(unq, np.concatenate((test_words, val_words)))
    
    # map from word ids to trial ids
    all_word_ids = dataset.words_int
    train_idxs = np.nonzero(np.isin(all_word_ids, train_words))[0].tolist()
    val_idxs = np.nonzero(np.isin(all_word_ids, val_words))[0].tolist()
    test_idxs = np.nonzero(np.isin(all_word_ids, test_words))[0].tolist()
    
    # build subsets
    train_subset = WordSplit(dataset, train_idxs)
    val_subset = WordSplit(dataset, val_idxs)
    test_subset = WordSplit(dataset, test_idxs)
    
    return (train_words, val_words, test_words,
            train_idxs, val_idxs, test_idxs,
            train_subset, val_subset, test_subset)

def get_train_val_test_loaders(train_data: WordSplit, train_ddp: Union[DistributedSampler], 
                               val_data: WordSplit, val_ddp: Union[DistributedSampler], 
                               test_data: WordSplit, test_ddp: Union[DistributedSampler],
                               cfg: DictConfig) -> tuple[DataLoader]:
    """
    """
    
    # setup common options
    opts = dict(shuffle = False, drop_last = False, pin_memory = True, 
                num_workers = cfg.train.batch_workers, prefetch_factor = cfg.train.batch_prefetch,
                persistent_workers = True, worker_init_fn = init_worker_load_h5)
    
    # handle training loaders for each type
    if cfg.train.batch_sampler == 'bundle':
        batch_size = cfg.train.bundle.batch_W * cfg.train.bundle.batch_S * cfg.train.bundle.batch_K
        train_dl = DataLoader(train_data,
                              batch_sampler = train_ddp,
                              **opts)
    elif cfg.train.batch_sampler == 'sentence':
        batch_size = cfg.train.sentence.batch_size
        train_dl = DataLoader(train_data,
                              batch_sampler = train_ddp,
                              **opts)
    else:
        batch_size = cfg.train.word.batch_size
        train_dl = DataLoader(train_data,
                              batch_size = batch_size,
                              sampler = train_ddp,
                              **opts)
    
    # bundle and word can use regular dataloaders for val/test
    if cfg.train.batch_sampler == 'sentence':
        # handle sentence sampling
        val_dl = DataLoader(val_data,
                            batch_sampler = val_ddp,
                            **opts)
        test_dl = DataLoader(test_data,
                             batch_sampler = test_ddp,
                             **opts)
    else:
        # create loaders for valid/test
        val_dl = DataLoader(val_data,
                            batch_size = batch_size,
                            sampler = val_ddp,
                            **opts)

        test_dl = DataLoader(test_data,
                            batch_size = batch_size,
                            sampler = test_ddp,
                            **opts)
    
    return train_dl, val_dl, test_dl