"""Collection of samplers for model fitting.
"""

import numpy as np
import random, math

import torch
from torch.utils.data import Sampler
from torch.utils.data.distributed import DistributedSampler

from omegaconf import DictConfig

from typing import Union, Any, Dict, Iterator, List, Tuple

from .data import WordData, WordSplit

class WordBatchSampler(Sampler):
    """Batch sampler that can dynamically create batches of data by (words_in_batch, subjects_per_word, repetitions_per_subject_per_word).
    
    Attributes
    ----------
    dataset : Union[WordData, WordSplit]
        The dataset to sample batches from.
    W : int
        The number of words to sample per batch.
    S : int
        The number of subjects to sample per word.
    K : int
        The number of repetitions to sample per subject per word.
    seed : int
        The random seed to use.
    epoch : int
        The current epoch (which advances the random seed).
    batch_size : int
        The result batch size (W x S x K).
    
    Notes
    -----
    In theory, this batch sampler supports infinite W, S, K. This is because, in order
    to guarantee equal batch sizes and numbers, we resample individual W, S, K from the
    full dataset whenever running out of one. Consequently, some caution should be applied
    with respect to reasonable numbers of these parameters that the dataset can support
    without mindlessly oversampling.
    """
    
    def __init__(self,
                 dataset: Union[WordData, WordSplit],
                 words_per_batch: int,
                 subjects_per_word: int,
                 samples_per_subject: int,
                 seed: int = 42):
        """Create a new word batch sampler.
        
        Parameters
        ----------
        dataset : Union[WordData, WordSplit]
            The dataset to sample.
        words_per_batch : int
            Number of words to sample per batch.
        subjects_per_word : int
            Number of subjects to sample per word.
        samples_per_subject : int
            Number of repetitions to sample per subject per word.
        seed : int, default=42
            The seed to use for randomness (advanced by epoch).
        """
        
        # set arguments
        self.dataset = dataset
        self.W = words_per_batch
        self.S = subjects_per_word
        self.K = samples_per_subject
        self.seed = seed
        self.epoch = 0
        
        # compute expected batch size
        self.batch_size = self.W * self.S * self.K
    
    def __len__(self) -> int:
        """Obtain number of total batches.
        
        Returns
        -------
        n_batches : int
            Number of batches.
        """
        
        n_reps = sum(
            len(sample_list)
            for word_dict in self.dataset.index.values()
            for sample_list in word_dict.values()
        )
        
        return math.ceil(n_reps / (self.W * self.S * self.K))
        
    def __iter__(self) -> Iterator[List[int]]:
        """Obtain an iterable over batches.
        
        Returns
        -------
        batches : Iterator[List[int]]
            Indices per batch.
        """
        
        # create seeded RNG
        rng = np.random.default_rng(seed = self.seed + self.epoch)
        
        # setup current chunks (removing all not available in current subset)
        chunks = [] # local stack (for popping)
        chunks_all = [] # full stack (for resampling)
        chunk_word_idx = [] # mapping of word indices
        chunk_word_subject_idx = [] # mapping of word-subject indices
        
        n_word = 0
        for i in range(len(self.dataset.index)):
            if len(self.dataset.index[i]) > 0:
                word = []
                word_all = []
                chunk_word_sub = []
                
                n_sub = 0
                for j in self.dataset.index[i]:
                    word.append(self.dataset.index[i][j].copy())
                    word_all.append(self.dataset.index[i][j].copy())
                    chunk_word_sub.append(n_sub)
                    n_sub += 1
                
                chunks.append(word)
                chunks_all.append(word_all)
                chunk_word_idx.append(n_word)
                chunk_word_subject_idx.append(chunk_word_sub)
                
                n_word += 1

        # start making batches
        n_batch = 0
        
        while (len(chunks) > 0) & (n_batch < self.__len__()):
            # setup batch
            batch_idx = []
            
            # select W words from chunks
            w_i = min(len(chunks), self.W)
            words_idx = rng.choice(np.arange(len(chunks)), replace = False, size = (w_i,))
            words_idx = np.sort(words_idx)[::-1] # sort, so we can always pop from the back
            words_is_pad = [False] * w_i
            words = [chunks[word] for word in words_idx]
            
            # if required, pad from full stack
            if w_i < self.W:
                words_sample_idx = rng.choice(np.arange(len(chunks_all)), replace = True, size = (self.W - w_i,))
                
                for word in words_sample_idx:
                    words.append(chunks_all[word])
                    if len(words_idx) == 0: words_idx = np.array([word])
                    else: words_idx = np.concatenate((words_idx, [word]))
                    words_is_pad.append(True)
            
            # loop over words and select subjects
            for word, word_idx, word_is_pad in zip(words, words_idx, words_is_pad):
                # grab full idx
                word_full_idx = word_idx if word_is_pad else chunk_word_idx[word_idx]
                
                # select S subjects
                s_i = min(len(word), self.S)
                subs_idx = rng.choice(np.arange(len(word)), replace = False, size = (s_i,))
                subs_idx = np.sort(subs_idx)[::-1] # sort, so we can always pop from the back
                subs_is_pad = [word_is_pad] * s_i
                subs = [word[sub] for sub in subs_idx]
                
                # if required, pad from full stack
                if s_i < self.S:
                    subs_sample_idx = rng.choice(np.arange(len(chunks_all[word_full_idx])), replace = True, size = (self.S - s_i,))
                    
                    for sub in subs_sample_idx:
                        subs.append(chunks_all[word_full_idx][sub])
                        if len(subs_idx) == 0: subs_idx = np.array([sub])
                        else: subs_idx = np.concatenate((subs_idx, [sub]))
                        subs_is_pad.append(True)
                
                # loop over subjects and select repetitions
                for sub, sub_idx, sub_is_pad in zip(subs, subs_idx, subs_is_pad):
                    # grab full idx
                    sub_full_idx = sub_idx if sub_is_pad else chunk_word_subject_idx[word_idx][sub_idx]
                    
                    # select K repetitions
                    k_i = min(len(sub), self.K)
                    reps_idx = rng.choice(np.arange(len(sub)), replace = False, size = (k_i,))
                    reps_idx = np.sort(reps_idx)[::-1] # sort, so we can always pop from the back
                    reps_is_pad = [sub_is_pad] * k_i
                    reps = [sub[rep] for rep in reps_idx]
                    
                    # if required, pad from full stack
                    if k_i < self.K:
                        reps_sample_idx = rng.choice(np.arange(len(chunks_all[word_full_idx][sub_full_idx])), replace = True, size = (self.K - k_i,))
                        
                        for rep in reps_sample_idx:
                            reps.append(chunks_all[word_full_idx][sub_full_idx][rep])
                            if len(reps_idx) == 0: reps_idx = np.array([rep])
                            else: reps_idx = np.concatenate((reps_idx, [rep]))
                            reps_is_pad.append(True)
                    
                    # loop over repetitions
                    for rep, rep_idx, rep_is_pad in zip(reps, reps_idx, reps_is_pad):
                        # add to batch
                        batch_idx.append(rep)
                        
                        # do we need to pop local stack?
                        if np.any([word_is_pad, sub_is_pad, rep_is_pad]) == False:                            
                            # pop items
                            chunks[word_idx][sub_idx].pop(rep_idx)
                            
                            # check if we need to remove subject
                            if len(chunks[word_idx][sub_idx]) == 0:
                                chunks[word_idx].pop(sub_idx)
                                chunk_word_subject_idx[word_idx].pop(sub_idx)

                            # check if we need to remove item
                            if len(chunks[word_idx]) == 0:
                                chunks.pop(word_idx)
                                chunk_word_subject_idx.pop(word_idx)
                                chunk_word_idx.pop(word_idx)
            
            yield batch_idx
            
            n_batch += 1
    
    def set_epoch(self, epoch: int):
        """Set current epoch.
        
        Parameters
        ----------
        epoch : int
            Epoch to set (advances RNG).
        """
        
        self.epoch = epoch

class DistributedWordBatchSampler(Sampler):
    """Class to support distributed data sampling in WordBatchSampler.
    
    Attributes
    ----------
    batch_sampler : WordBatchSampler
        The underlying batch sampler to use.
    num_replicas : int
        The world size of DDP.
    rank : int
        The rank of the current process.
    drop_last : bool, default=False
        Should any remaining uneven batches be dropped? If false, padding is applied.
    epoch : int
        Current epoch (advances RNG).
    num_batches : int
        Total number of batches in this sampler.
    """
    
    def __init__(self,
                 batch_sampler: WordBatchSampler,
                 num_replicas: int = None,
                 rank: int = None,
                 drop_last: bool = False):
        """Create new distributed sampler.
        
        Parameters
        ----------
        batch_sampler : WordBatchSampler
            The underlying batch sampler to use.
        num_replicas : int
            The world size.
        rank : int
            The rank of this process.
        drop_last : bool, default=False
            Should any remaining uneven batches be dropped? If false, padding is applied.
        """
        
        # setup rank and world size
        if num_replicas is None:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                raise RuntimeError('Distributed torch not available or not initialised.')

            num_replicas = torch.distributed.get_world_size()
        
        if rank is None:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                raise RuntimeError('Distributed torch not available or not initialised.')
            
            rank = torch.distributed.get_rank()
        
        # setup arguments
        self.batch_sampler = batch_sampler
        self.num_replicas = num_replicas
        self.rank = rank
        self.drop_last = drop_last
        self.epoch = 0
        
        # ensure all processes have the same view of total batches
        total_batches = len(batch_sampler)
        
        if drop_last:
            # drop incomplete batches
            self.num_batches = total_batches // num_replicas
        else:
            # include incomplete rounds
            self.num_batches = math.ceil(total_batches / num_replicas)
    
    def __iter__(self) -> Iterator[List[int]]:
        """Obtain an iterable over batches.
        
        Returns
        -------
        batches : Iterator[List[int]]
            Iterator over batches of indices.
        """
        
        # set epoch for base sampler
        self.batch_sampler.set_epoch(self.epoch)
        
        # generate all batches deterministically
        all_batches = list(self.batch_sampler)
        
        # if required, apply deterministic padding of batches
        if len(all_batches) < (self.num_batches * self.num_replicas):
            repetitions_needed = math.ceil((self.num_batches * self.num_replicas) / len(all_batches))
            all_batches = (all_batches * repetitions_needed)[:self.num_batches * self.num_replicas]
        
        # yield batches per rank
        for i in range(self.rank, min(len(all_batches), self.num_batches * self.num_replicas), self.num_replicas):
            yield all_batches[i]
    
    def __len__(self) -> int:
        """Get number of batches.
        
        num_batches : int
            Number of batches in sampler.
        """
        
        return self.num_batches
    
    def set_epoch(self, epoch: int):
        """Set current epoch.
        
        Parameters
        ----------
        epoch : int
            Current epoch (advances RNG).
        """
        
        self.epoch = epoch
        self.batch_sampler.set_epoch(epoch)

class DistributedSentenceBatchSampler(Sampler):
    """
    """
    
    def __init__(self, dataset: WordSplit, 
                       batch_size: int,
                       batch_in_sentences: bool,
                       num_replicas: Union[int, None] = None, 
                       rank = Union[int, None], 
                       shuffle: bool = True, 
                       drop_last: bool = False,
                       pad_last: bool = False,
                       seed: int = 0):
        """
        """
        
        # setup rank and world size
        if num_replicas is None:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                raise RuntimeError('Distributed torch not available or not initialised.')

            num_replicas = torch.distributed.get_world_size()
        
        if rank is None:
            if not torch.distributed.is_available() or not torch.distributed.is_initialized():
                raise RuntimeError('Distributed torch not available or not initialised.')
            
            rank = torch.distributed.get_rank()
        
        # setup parameters
        self.dataset = dataset
        self.batch_size = batch_size
        self.batch_in_sentences = batch_in_sentences
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.pad_last = pad_last
        self.seed = seed
        self.epoch = 0
        
        # setup shapes
        if self.batch_in_sentences:
            unq_sentences = np.unique(self.dataset.base_ds.sentences_int[self.dataset.indices])
            self.num_samples = int(len(unq_sentences) / self.num_replicas)
            self.total_size = self.num_samples * self.num_replicas
        else:
            self.num_samples = int(self.dataset.base_ds.sentences_int[self.dataset.indices].shape[0] / self.num_replicas)
            self.total_size = self.num_samples * self.num_replicas
    
    def __iter__(self) -> Iterator[List[int]]:
        """
        """
        
        # create seeded RNG
        rng = np.random.default_rng(seed = self.seed + self.epoch)
        
        # grab unique sentences
        unq_sentences = np.unique(self.dataset.base_ds.sentences_int[self.dataset.indices])
        
        # if requested, permute the data
        if self.shuffle:
            unq_sentences = rng.choice(unq_sentences, size = (unq_sentences.shape[0],), replace = False)
        
        # add samples to make evenly divisible
        if self.batch_in_sentences:
            if len(unq_sentences) < self.total_size:
                unq_sentences = np.concatenate((unq_sentences,
                                                unq_sentences[:(self.total_size - len(unq_sentences))]))
        
        # generate all batches
        n_batch = 0
        batches = []
        
        if self.batch_in_sentences:
            while True:
                # determine start and end
                s = n_batch * self.batch_size
                e = (n_batch + 1) * self.batch_size
                e = min(e, self.total_size)
                
                # break at end
                if s >= self.total_size:
                    break
                
                # grab word indices from batched sentences
                s_batch = unq_sentences[s:e]
                i_batch = np.nonzero(np.isin(self.dataset.base_ds.sentences_int[self.dataset.indices], s_batch))[0].tolist()
                
                # append
                batches.append(i_batch)
                
                # tally
                n_batch += 1
        else:
            # gather
            sids = self.dataset.base_ds.sentences_int[self.dataset.indices]
            starts = np.searchsorted(sids, unq_sentences, side = 'left')
            ends = np.searchsorted(sids, unq_sentences, side = 'right')
            all_indc = np.concatenate(
                [np.arange(s, e) for s, e in zip(starts, ends)],
                axis = 0
            )
            
            # run batches
            while True:
                # stop at end
                if all_indc.shape[0] == 0:
                    break
                
                # create batch
                batches.append(all_indc[:self.batch_size].tolist())
                all_indc = all_indc[self.batch_size:]
                n_batch += 1
        
        # ensure equal batches for DDP
        n_remainder = len(batches) % self.num_replicas
        if n_remainder != 0:
            # we have unequal batches
            if self.drop_last:
                # we can either drop final batches
                batches = batches[:-n_remainder]
            elif self.pad_last:
                # or pad to equalise
                batches += batches[0:self.num_replicas - n_remainder]
            else:
                # we could print a warning here, although
                # this is technically desirable for evaluation
                # and inference -- however, this is only valid
                # so long as there are no syncing calls
                pass
        
        # distribute across GPUs
        for i in range(self.rank, len(batches), self.num_replicas):
            yield batches[i]

    def __len__(self) -> int:
        """
        """
        
        return math.ceil(self.num_samples / self.batch_size)

    def set_epoch(self, epoch: int):
        """Set current epoch.
        
        Parameters
        ----------
        epoch : int
            Current epoch (advances RNG).
        """
        
        self.epoch = epoch

def get_train_val_test(train_data: WordSplit, val_data: WordSplit, test_data: WordSplit, cfg: DictConfig) -> tuple[Union[DistributedWordBatchSampler, DistributedSentenceBatchSampler, DistributedSampler]]:
    """
    """
    
    if cfg.train.batch_sampler == 'bundle':
        # setup bundled sampling for training
        sampler = WordBatchSampler(
            dataset = train_data,
            words_per_batch = cfg.train.bundle.batch_W,
            subjects_per_word = cfg.train.bundle.batch_S,
            samplers_per_subject = cfg.train.bundle.batch_K,
            seed = cfg.train.seed
        )
        
        train_ddp = DistributedWordBatchSampler(
            batch_sampler = sampler,
            num_replicas = cfg.world_size,
            rank = cfg.local_rank
        )
    elif cfg.train.batch_sampler == 'sentence':
        # setup sentence sampling for training
        train_ddp = DistributedSentenceBatchSampler(
            dataset = train_data,
            batch_size = cfg.train.sentence.batch_size,
            batch_in_sentences = cfg.train.sentence.batch_in_sentences,
            num_replicas = cfg.world_size,
            rank = cfg.local_rank,
            shuffle = True,
            pad_last = True,
            seed = cfg.train.seed
        )
    else:
        # otherwise, setup regular sampler
        train_ddp = DistributedSampler(
            train_data,
            num_replicas = cfg.world_size,
            rank = cfg.local_rank,
            shuffle = True,
            drop_last = True,
            seed = cfg.train.seed
        )
    
    # for bundled and word sampling, we want regular val/test samplers
    if cfg.train.batch_sampler in ['bundle', 'word']:
        # setup regular sampler for val
        val_ddp = DistributedSampler(
            val_data,
            num_replicas = cfg.world_size,
            rank = cfg.local_rank,
            shuffle = False,
            drop_last = False,
            seed = cfg.train.seed
        )
        
        # setup regular sampler for test
        test_ddp = DistributedSampler(test_data,
                                      num_replicas = cfg.world_size,
                                      rank = cfg.local_rank,
                                      shuffle = False,
                                      drop_last = False,
                                      seed = cfg.train.seed)
    else:
        # for sentences, we also need to sample val/test accordingly
        val_ddp = DistributedSentenceBatchSampler(dataset = val_data,
                                                  batch_size = cfg.train.sentence.batch_size,
                                                  batch_in_sentences = cfg.train.sentence.batch_in_sentences,
                                                  num_replicas = cfg.world_size,
                                                  rank = cfg.local_rank,
                                                  shuffle = False,
                                                  seed = cfg.train.seed)
        
        test_ddp = DistributedSentenceBatchSampler(dataset = test_data,
                                                   batch_size = cfg.train.sentence.batch_size,
                                                   batch_in_sentences = cfg.train.sentence.batch_in_sentences,
                                                   num_replicas = cfg.world_size,
                                                   rank = cfg.local_rank,
                                                   shuffle = False,
                                                   seed = cfg.train.seed)
    
    return train_ddp, val_ddp, test_ddp