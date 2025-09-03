"""Collection of utility functions.
"""

import numpy as np
import torch
import argparse, yaml
from pathlib import Path
from collections import OrderedDict

from typing import Union, Dict

def print_param_counts(model: torch.nn.Module):
    """
    """
    
    # obtain all parameter counts
    module_params = OrderedDict()
    for name, module in model.named_modules():
        n = sum(p.numel() for p in module.parameters(recurse = False))
        if n > 0: module_params[name or 'model'] = n
    
    # print data
    print('=' * 20)
    print('Parameter counts')
    total = 0
    for name, count in module_params.items():
        print(f'  {name:30s}: {count:,} params.')
        total += count
    print(f'Total: {total:,} params.')
    print('=' * 20)

def _print_word_counts(name_b: str, set_a: torch.utils.data.Dataset, set_b: torch.utils.data.Dataset, n_quantiles: int = 4, verbose: bool = False):
    """
    """
    
    # get unique items in B
    unq_b = np.unique(set_b.words)
    
    # get full counts in a
    counts_a = np.array([(set_a.words == word_i).sum() for word_i in unq_b])
    counts_mask = counts_a > 0
    
    # compute quantiles
    quantiles = np.zeros((n_quantiles + 1,))
    quantiles_r = np.zeros((n_quantiles + 1, 2))
    order = counts_a[counts_mask].argsort()[::-1]
    qt = np.zeros((unq_b.shape[0],))
    per_qt = np.ceil(counts_mask.sum() / n_quantiles)
    
    for i in range(n_quantiles):
        s = int(i * per_qt)
        e = int((i + 1) * per_qt)
        qt_i = order[s:e]
        qt[np.where(counts_mask)[0][qt_i]] = (i + 1)
        
        quantile = counts_a[counts_mask][qt_i]
        if quantile.shape[0] > 0: 
            quantiles[i + 1] = np.median(quantile)
            quantiles_r[i + 1,0] = quantile.min()
            quantiles_r[i + 1,1] = quantile.max()
    
    qt_n = np.array([(qt == qt_i).sum() for qt_i in range(len(quantiles))])
    
    # print data
    if verbose:
        print(f'Quantiles in {name_b} (N = {unq_b.shape[0]}, T = {set_b.words.shape[0]})')
        for i in range(1, n_quantiles + 1, 1):
            print(f'  Q{i} ({int(quantiles[i])} [{int(quantiles_r[i,0])}-{int(quantiles_r[i,1])}]): {qt_n[i]} words.')
        print(f'  OOV: {qt_n[0]} words.')
    
    return qt, np.unique(qt), qt_n

def print_word_counts(train: torch.utils.data.Dataset, valid: torch.utils.data.Dataset, test: torch.utils.data.Dataset, verbose: bool = False):
    """
    """
    
    if verbose: print('=' * 20)
    train_qt_i, train_qt, train_qt_n = _print_word_counts('train', train, train, verbose = verbose)
    valid_qt_i, valid_qt, valid_qt_n = _print_word_counts('valid', train, valid, verbose = verbose)
    test_qt_i, test_qt, test_qt_n = _print_word_counts('test', train, test, verbose = verbose)
    if verbose: print('=' * 20 + '\n')
    
    return (train_qt_i, train_qt, train_qt_n,
            valid_qt_i, valid_qt, valid_qt_n,
            test_qt_i, test_qt, test_qt_n)
    