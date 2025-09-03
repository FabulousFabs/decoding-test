import os
import psutil

# setup threads before we import anything else
AVAILABLE_CORES = psutil.cpu_count(logical = False)

os.environ['OMP_NUMP_THREADS'] = str(
    AVAILABLE_CORES // int(os.environ.get('WORLD_SIZE', 1))
)

os.environ['MKL_NUM_THREADS'] = str(
    AVAILABLE_CORES // int(os.environ.get('WORLD_SIZE', 1))
)

# finish imports
from pathlib import Path
import numpy as np
import embeddings as emb
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP

from omegaconf import DictConfig, OmegaConf
import hydra
from loguru import logger
import logging

import b2e

from typing import Union, Any, Dict, Iterator, List, Tuple

def perform_preconfigured_run(LOCAL_RANK: int, WORLD_SIZE: int, cfg: DictConfig):
    """
    """
    
    # shorthand for rank0
    IS_RANK0 = LOCAL_RANK == 0
    IS_CUDA = torch.cuda.is_available() if ((cfg.device is None) or (cfg.device[:4] == 'cuda')) else False
    
    # amend config
    OmegaConf.set_struct(cfg, False)
    cfg.local_rank = LOCAL_RANK
    cfg.world_size = WORLD_SIZE
    OmegaConf.set_struct(cfg, True)
    
    # initialise DDP
    if cfg.verbose:
        logger.info(f'Hello world! (LOCAL_RANK={LOCAL_RANK}, WORLD_SIZE={WORLD_SIZE})')
    dist.init_process_group(backend = cfg.train.dist_backend, init_method = cfg.train.dist_url)
    
    # torch setup
    if IS_CUDA:
        torch.cuda.set_device(LOCAL_RANK)
        torch.set_float32_matmul_precision('high')
        
        if cfg.train.batch_sampler in ['bundle', 'word']: 
            # CUDNN benchmarking mode will only be useful if sizes are constant
            # but this is not guaranteed for sentence sampling
            torch.backends.cudnn.benchmark = True
        
    # set seeds
    torch.manual_seed(cfg.train.seed)
    random.seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    
    # create the dataset
    if IS_RANK0 and cfg.verbose:
        logger.info(f'Loading data...')
    
    embedding = emb.glove.load_embedding(
        f_in = f'./data/common/{cfg.embedding.name}/w2v.txt'
    )
    dataset = b2e.data.WordData(
        dataset = cfg.data.dataset, 
        embedding = embedding,
        preload_cpu = cfg.data.preload_cpu,
        logger = logger if IS_RANK0 else None,
        sample_n_subjects = cfg.data.sample_n_subjects,
        scalers = cfg.data.scalers,
        seed = cfg.train.seed
    )
    
    # create partitions of dataset
    (idx_train, idx_val, idx_test, 
     indc_train, indc_val, indc_test,
     train_data, val_data, test_data) = b2e.data.split_hashed_train_val_test(
         dataset, 
         share_val = cfg.train.share_valid, 
         share_test = cfg.train.share_test, 
         random_state = cfg.train.seed, 
         logger = logger
    )
    
    # if required, log statistics
    (_, _, _, 
     _, _, _, 
     test_word_quantiles, test_quantiles, test_quantile_n) = b2e.utility.print_word_counts(
         train_data, 
         val_data, 
         test_data, 
         verbose = cfg.show_word_stats and cfg.verbose and IS_RANK0
    )
    
    # create samplers
    train_ddp, val_ddp, test_ddp = b2e.samplers.get_train_val_test(
        train_data, 
        val_data, 
        test_data, 
        cfg
    )
    
    # create loaders
    train_dl, val_dl, test_dl = b2e.data.get_train_val_test_loaders(
        train_data, 
        train_ddp, 
        val_data, 
        val_ddp, 
        test_data, 
        test_ddp, 
        cfg
    )

    # set worker seeds for torch
    if IS_CUDA:
        torch.cuda.manual_seed_all(cfg.train.seed + LOCAL_RANK)
    
    # set dimensions
    n_channels = train_data.base_ds.C
    n_timepoints = train_data.base_ds.T
    n_features = train_data.unq_embs.shape[1]
    n_subjects = np.unique(train_data.subs).shape[0]
    
    # read sensor data
    sensor_coords = torch.from_numpy(
        np.load(cfg.data.coords)
    ).float().cuda(LOCAL_RANK, non_blocking = True)
    
    # grab model
    if IS_RANK0 and cfg.verbose: 
        logger.info(f'Loading model...')
    
    model = b2e.models.load(
        train_data, 
        n_channels, 
        n_timepoints, 
        n_features, 
        n_subjects, 
        sensor_coords, 
        cfg
    )
    
    # setup distributed
    model = DDP(model, device_ids = [LOCAL_RANK], broadcast_buffers = False, find_unused_parameters = False)
    
    # if required, log parameters
    if IS_RANK0 and cfg.verbose and cfg.show_param_stats:
        b2e.utility.print_param_counts(model.module)
    
    # setup optimisation
    optimiser, scheduler = b2e.optimiser.load(model, cfg)
    
    # make sure data are tracked properly
    path_out = path_out = f'./data/{cfg.data.dataset}/models/{cfg.embedding.name}_{cfg.experiment}/'

    if IS_RANK0:
        # make sure output path exists
        Path(path_out).mkdir(parents = True, exist_ok = True)

        # save current state
        np.savez(
            f'{path_out}index.npz',
            cache_key = dataset.cache_key,
            words = dataset.unq_words,
            idx_train = idx_train, idx_val = idx_val, idx_test = idx_test,
            train = indc_train, val = indc_val, test = indc_test
        )
    
    # if desired, run training task
    if cfg.train.enable:
        # log
        if IS_RANK0 and cfg.verbose: 
            logger.info(f'Training...')
        
        # run training
        model, optimiser, scheduler = b2e.tasks.train(
            model, optimiser, scheduler,
            train_dl, train_ddp, val_dl, path_out,
            cfg, logger
        )
    
    # if desired, run tests
    if cfg.test.enable:
        # log
        if IS_RANK0 and cfg.verbose:
            logger.info(f'Testing...')
        
        # run tests
        b2e.tasks.test(
            model, 
            train_dl, val_dl, test_dl, 
            cfg,
            path_out, 
            logger, 
            quantiles = (test_quantiles, test_word_quantiles)
        )
    
    # destroy processes
    dist.destroy_process_group()
    
@hydra.main(config_path = 'conf', config_name = 'config', version_base = None)
def main(cfg: DictConfig):
    """
    """
    
    # set gensim logs
    logging.getLogger('gensim').setLevel(logging.CRITICAL)
    
    # grab distributed info from environment
    LOCAL_RANK = int(os.environ.get('LOCAL_RANK', 0))
    WORLD_SIZE = int(os.environ.get('WORLD_SIZE', 1))
    
    # if desired, print out config
    if cfg.show_args and (LOCAL_RANK == 0) and cfg.verbose:
        print('\n' + '=' * 20)
        print(OmegaConf.to_yaml(cfg, resolve = True))
        print('\n' + '=' * 20)
    
    # run training
    perform_preconfigured_run(LOCAL_RANK, WORLD_SIZE, cfg)

if __name__ == '__main__':
    main()