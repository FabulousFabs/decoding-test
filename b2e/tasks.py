"""Collection of task functions.
"""

import os, time
from datetime import timedelta

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader

from omegaconf import DictConfig
from loguru import logger

import mne
import matplotlib.pyplot as plt

from typing import Any

def train_epoch(model: nn.Module, optimiser: Any, train: DataLoader, cfg: DictConfig) -> tuple[torch.Tensor]:
    r"""
    """
    
    # set model to train
    model.train()
    
    # setup losses
    loss, loss_static, loss_dynamic, loss_trans = 0.0, 0.0, 0.0, 0.0

    # setup counts
    word_counts = torch.from_numpy(train.dataset.words_cnt) \
                       .float().cuda(cfg.local_rank, non_blocking = True) \
                       .clamp(min = 1.0) \
                       .sqrt()

    # loop over training data
    for batch, (x, y, w, s, h) in enumerate(train):
        if cfg.local_rank == 0:
            print(f'Batch{batch}/{len(train)} (B={x.shape[0]})', end = '\r')
        
        # move data to device
        x = x.cuda(cfg.local_rank, non_blocking = True) # neural data   (B, C, T)
        y = y.cuda(cfg.local_rank, non_blocking = True) # embeddings    (B, F)
        w = w.cuda(cfg.local_rank, non_blocking = True) # word tags     (B,)
        s = s.cuda(cfg.local_rank, non_blocking = True) # subject tags  (B,)
        h = h.cuda(cfg.local_rank, non_blocking = True) # sentence tags (B,)
        weights = 1 / word_counts[w] # (B,)
        
        # forward pass
        (_, _, _, 
         loss_static_i, loss_dynamic_i, loss_trans_i) = model(x, y, w, s, h, weights = weights)
        
        # compute loss
        loss_i = (loss_static_i + loss_dynamic_i + loss_trans_i) / cfg.train.batch_accumulate
        
        # check accumulation
        if (batch + 1) % cfg.train.batch_accumulate == 0:
            # for updates, we want a full backward pass
            loss_i.backward()
            
            # clip, if required
            if cfg.train.batch_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 
                                               max_norm = cfg.train.batch_grad_norm)
            
            # perform updates
            optimiser.step()
            
            # zero out gradients
            optimiser.zero_grad()
        else:
            # if no model updates, accumulate locally
            with model.no_sync():
                loss_i.backward()
        
        # accumulate losses
        loss += loss_i.detach().cpu().item()
        loss_static += loss_static_i.detach().cpu().item()
        loss_dynamic += loss_dynamic_i.detach().cpu().item()
        loss_trans += loss_trans_i.detach().cpu().item()
    
    # scale losses
    loss /= len(train)
    loss_static /= len(train)
    loss_dynamic /= len(train)
    loss_trans /= len(train)
    
    return loss, loss_static, loss_dynamic, loss_trans

def zero_shot(model: nn.Module, data: DataLoader, cfg: DictConfig, metric: str = 'accuracy', top_k: int = 10, top_v: int = 0) -> tuple[torch.Tensor]:
    """
    """
    
    if metric not in ['accuracy', 'mrr']:
        raise ValueError(f'Metric `{metric}` unknown.')
    
    # set model to eval
    model.eval()
    
    # setup test embeddings
    subs = torch.from_numpy(data.dataset.subs).long().cuda(cfg.local_rank)
    all_ids = torch.from_numpy(data.dataset.base_ds.words_int).long().unique().cuda(cfg.local_rank)
    unq_subs = torch.unique(subs)
    embs = torch.from_numpy(data.dataset.base_ds.unq_embs).float().cuda(cfg.local_rank)
    
    # prepare vocabulary
    embs = (embs - data.dataset.base_ds.center_y_.unsqueeze(0).cuda(cfg.local_rank)) / data.dataset.base_ds.scale_y_.unsqueeze(0).cuda(cfg.local_rank)
    
    if data.dataset.base_ds.scalers.clip_emb:
        embs = torch.clamp(embs, min = -5, max = 5)
    
    # if desired, restrict vocabulary by frequency of words
    if top_v > 0:
        # find frequencies of words
        top_v = int(top_v)
        all_freqs = np.array([(data.dataset.base_ds.words_int == word).sum() for word in all_ids.cpu().numpy()])
        
        # restrict vocab to top v items
        order = all_freqs.argsort()[::-1]
        order = torch.from_numpy(order[0:top_v].copy()).long().cuda(cfg.local_rank)
        all_ids = all_ids[order]
        embs = embs[order]
    
    # setup dummies
    dtype = torch.int32 if metric == 'accuracy' else torch.float32
    D_static = torch.zeros((all_ids.shape[0], unq_subs.shape[0]), dtype = dtype, device = embs.device)
    D_dynamic = torch.zeros_like(D_static)
    D_counts = torch.zeros_like(D_static)
        
    # disable gradients
    with torch.no_grad():
        # obtain all translation embeddings
        embs_trans = []
        for sub in unq_subs.tolist():
            sub_vec = torch.full((embs.size(0),), fill_value = sub, dtype = torch.int32, device = embs.device)
            embs_trans.append(model.module.fw_translate(embs, sub_vec))
        embs_trans = torch.stack(embs_trans, dim = 0)
        
        # loop over training data
        for batch, (x, y, w, s, h) in enumerate(data):            
            if cfg.local_rank == 0:
                print(f'Test{batch}/{len(data)} (B={x.shape[0]})', end = '\r')
            
            # move to device
            x = x.cuda(cfg.local_rank, non_blocking = True) # neural data       (B, C, T)
            y = y.cuda(cfg.local_rank, non_blocking = True) # static embeddings (B, F)
            w = w.cuda(cfg.local_rank, non_blocking = True) # word tags         (B,)
            s = s.cuda(cfg.local_rank, non_blocking = True) # subject tags      (B,)
            h = h.cuda(cfg.local_rank, non_blocking = True) # sentence tags     (B,)
            
            # forward pass
            y_static, y_dynamic, _, _, _, _ = model(x, y, w, s, h, gather = False)
            
            # loop over subjects
            for s_i, sub in enumerate(unq_subs.tolist()):
                # create subject mask
                sub_mask = (s == sub)
                
                # skip if empty
                if sub_mask.sum().item() == 0:
                    continue
                
                # compute static matrix
                x_s = F.normalize(y_static[sub_mask], dim = -1)
                y_s = F.normalize(embs, dim = -1)
                m_s = torch.matmul(x_s, y_s.t())
                
                # compute dynamic matrix
                x_d = F.normalize(y_dynamic[sub_mask], dim = -1)
                y_d = F.normalize(embs_trans[sub], dim = -1)
                m_d = torch.matmul(x_d, y_d.t())
                
                if metric == 'accuracy':
                    # compute top-k over static
                    topk_static = torch.topk(m_s, k = top_k, dim = 1).indices
                    hits_static = (all_ids[topk_static] == w[sub_mask].unsqueeze(1)).any(dim = 1)

                    # compute top-k over dynamic
                    topk_dynamic = torch.topk(m_d, k = top_k, dim = 1).indices
                    hits_dynamic = (all_ids[topk_dynamic] == w[sub_mask].unsqueeze(1)).any(dim = 1)
                    
                    # loop over words
                    for i, w_i in enumerate(w.unique()):
                        # setup masks
                        word_mask_i = all_ids == w_i
                        word_mask_j = w[sub_mask] == w_i
                        
                        # make sure this is included in vocabulary
                        if (word_mask_i.sum() == 0) | (word_mask_j.sum() == 0): continue
                        
                        # aggregate within word
                        D_static[word_mask_i,sub] += hits_static[word_mask_j].to(D_static.dtype).sum()
                        D_dynamic[word_mask_i,sub] += hits_dynamic[word_mask_j].to(D_dynamic.dtype).sum()
                        D_counts[word_mask_i,sub] += word_mask_j.to(D_dynamic.dtype).sum()
                elif metric == 'mrr':
                    # grab argsorted
                    r_s = m_s.argsort(dim = -1, descending = True)
                    r_d = m_d.argsort(dim = -1, descending = True)
                    
                    # loop over words
                    for i, w_i in enumerate(w.unique()):
                        # setup masks
                        word_mask_i = all_ids == w_i
                        word_mask_j = w[sub_mask] == w_i
                        
                        # make sure this is included in vocabulary
                        if (word_mask_i.sum() == 0) | (word_mask_j.sum() == 0): continue
                        
                        # grab real idx
                        word_idx = torch.nonzero(word_mask_i).item()
                        
                        # compute ranks
                        if len(r_s.shape) == 1: r_s = r_s.unsqueeze(0)
                        if len(r_d.shape) == 1: r_d = r_d.unsqueeze(0)
                        
                        sta_i = (r_s[word_mask_j] == word_idx).nonzero()[:,1] + 1.0
                        dyn_i = (r_d[word_mask_j] == word_idx).nonzero()[:,1] + 1.0
                        
                        # aggregate within word
                        D_static[word_mask_i,sub] += (1.0 / sta_i).sum().to(D_static.dtype)
                        D_dynamic[word_mask_i,sub] += (1.0 / dyn_i).sum().to(D_dynamic.dtype)
                        D_counts[word_mask_i,sub] += word_mask_j.to(D_dynamic.dtype).sum()
    
    # compute chance
    dist.barrier()
    
    if metric == 'accuracy':
        D_chance = top_k / embs.shape[0]
    elif metric == 'mrr':
        D_chance = (1 / (1 + torch.arange(embs.shape[0]))).sum() / embs.shape[0]
    else:
        D_chance = 0.0
    
    # for accurate data, we need to reduce here
    dist.all_reduce(D_static, op = dist.ReduceOp.SUM)
    dist.all_reduce(D_dynamic, op = dist.ReduceOp.SUM)
    dist.all_reduce(D_counts, op = dist.ReduceOp.SUM)
    
    # ensure all kernels really have finished
    torch.cuda.synchronize()
    dist.barrier()
    
    # compute balanced accuracy
    D_static = D_static / D_counts
    D_dynamic = D_dynamic / D_counts
    
    return D_static, D_dynamic, D_chance

def train(model: nn.Module, optimiser: Any, scheduler: Any,
          train: DataLoader, train_sampler: Any, valid: DataLoader, path_out: str,
          cfg: DictConfig, logger: Any) -> tuple[nn.Module, Any, Any]:
    """
    """
    
    # setup max info
    MAX_EPOCH = -1
    MAX_SCORE = -torch.inf
    MAX_STATIC = None
    MAX_DYNAMIC = None
    MAX_MODEL = model.module.state_dict()
    
    # setup patience
    WAITING = 0
    PATIENCE_EXCEEDED = torch.tensor(0.0).cuda(cfg.local_rank, non_blocking = True)
    
    # setup timing
    time_start = time.time()
    
    # setup statistics tracking
    h_loss, h_loss_static, h_loss_dynamic, h_loss_trans = [], [], [], []
    h_score = []
    h_zs_static, h_zs_dynamic, h_zs_chance = [], [], []
    h_hyper_static, h_hyper_dynamic, h_hyper_trans = [], [], []
    
    # loop over epochs
    for epoch in range(cfg.train.epochs):
        # set epoch
        train_sampler.set_epoch(epoch)
        
        # run training epoch
        loss, loss_static, loss_dynamic, loss_trans = train_epoch(model, optimiser, train, cfg)
        
        # run validation
        zs_static, zs_dynamic, zs_chance = zero_shot(model, valid, cfg, 
                                                     metric = cfg.train.validate.metric,
                                                     top_k = cfg.train.validate.top_k, 
                                                     top_v = cfg.train.validate.top_v)

        # compute score
        scales = torch.tensor(
            [cfg.train.static.scale, cfg.train.dynamic.scale]
        ).float().to(zs_static.device)
        scales = scales / scales.sum()
        
        score = torch.nanmean(scales[0] * zs_static + \
                              scales[1] * zs_dynamic).detach().cpu().item()
        
        is_improvement = score > MAX_SCORE
        
        # log losses
        h_loss.append(loss)
        h_loss_static.append(loss_static)
        h_loss_dynamic.append(loss_dynamic)
        h_loss_trans.append(loss_trans)
        
        # log zero-shots
        h_zs_static.append(zs_static)
        h_zs_dynamic.append(zs_dynamic)
        h_zs_chance.append(zs_chance)
        
        # log scores
        h_score.append(score)
        
        # log hyper parameters
        h_hyper_static.append(model.module.loss_static.hyper)
        h_hyper_dynamic.append(model.module.loss_dynamic.hyper)
        h_hyper_trans.append(model.module.loss_trans.hyper)
        
        # log data
        if cfg.local_rank == 0:
            end_tokens = f' 👑' if is_improvement else f' {WAITING + 1}'
            logger.info(f'[Epoch {epoch:03d}] ' + \
                        f'(T) s={loss_static:.4f} d={loss_dynamic:.4f} t={loss_trans:.4f} ' + \
                        f'(V) s={torch.nanmean(zs_static):.4f} d={torch.nanmean(zs_dynamic):.4f} c={zs_chance:.4f} ' + \
                        f'with lr={scheduler.get_last_lr()[0]:.6f} ' + \
                        f'after {str(timedelta(seconds = int(time.time() - time_start)))}.{end_tokens}')
        
        # check improvement
        if is_improvement:
            # set scores, etc.
            MAX_EPOCH = epoch
            MAX_SCORE = score
            MAX_STATIC = zs_static.detach().cpu().clone()
            MAX_DYNAMIC = zs_dynamic.detach().cpu().clone()
            MAX_MODEL = {name: param.detach().cpu().clone()
                         for name, param in model.module.state_dict().items()}
            
            # reset patience
            WAITING = 0
            
            if (cfg.local_rank == 0) and (cfg.train.checkpoints.enable):
                # save model
                if scheduler is None:
                    torch.save({'valid_chance': zs_chance,
                                'valid_static': zs_static.detach().cpu(), 
                                'valid_dynamic': zs_dynamic.detach().cpu(),
                                'model_state_dict': model.module.state_dict(),
                                'optimiser_state_dict': optimiser.state_dict()}, 
                               f'{path_out}checkpoint_ep{epoch}.pt')
                else:
                    torch.save({'valid_chance': zs_chance,
                                'valid_static': zs_static.detach().cpu(), 
                                'valid_dynamic': zs_dynamic.detach().cpu(),
                                'model_state_dict': model.module.state_dict(),
                                'optimiser_state_dict': optimiser.state_dict(),
                                'scheduler_state_dict': scheduler.state_dict()}, 
                               f'{path_out}checkpoint_ep{epoch}.pt')
        else:
            # if no improvement, handle patience
            WAITING += 1
            
            if WAITING >= cfg.train.patience:
                PATIENCE_EXCEEDED = torch.tensor(1.0).cuda(cfg.local_rank, non_blocking = True)
        
        # look for patience signal
        dist.all_reduce(PATIENCE_EXCEEDED, op = dist.ReduceOp.SUM)
        
        # check if signal was found
        if PATIENCE_EXCEEDED.long().item() > 0:
            # log
            if cfg.local_rank == 0:
                logger.info('Patience exceeded, exiting training...')
            
            # stop early
            break
        
        # finally, step our scheduler
        if (scheduler is not None) and (epoch < cfg.optimizer.lr_scheduler.eta_epochs):
            scheduler.step()
    
    # reload best model
    model.module.load_state_dict(MAX_MODEL)
    
    # save best model
    if cfg.local_rank == 0:
        # save model
        if scheduler is None:
            torch.save({'valid_chance': zs_chance,
                        'valid_static': MAX_STATIC, 
                        'valid_dynamic': MAX_DYNAMIC,
                        'model_state_dict': model.module.state_dict(),
                        'optimiser_state_dict': optimiser.state_dict()}, 
                        f'{path_out}best.pt')
        else:
            torch.save({'valid_chance': zs_chance,
                        'valid_static': MAX_STATIC, 
                        'valid_dynamic': MAX_DYNAMIC,
                        'model_state_dict': model.module.state_dict(),
                        'optimiser_state_dict': optimiser.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict()}, 
                        f'{path_out}best.pt')
    
    # create a report
    if cfg.local_rank == 0:
        report = mne.Report(title=f'{cfg.experiment}: Training', verbose=False)
        
        # ---------- Cfg panel -----------
        from omegaconf import OmegaConf
        import html
        
        yaml_str = OmegaConf.to_yaml(cfg, resolve = True)
        block = f"""
            Configuration details. <br /><br />
            
            <details open>
                <pre style="white-space:pre-wrap; font-family:ui-monospace, SFMono-Regular, Menlo, monospace; 
                  font-size:12px; line-height:1.3; background:#f6f8fa; padding:12px; border-radius:8px; 
                  border:1px solid #ddd; max-height:500px; overflow:auto;">
{html.escape(yaml_str)}
                </pre>
            </details>
        """
        report.add_html(title = 'Configuration', html = block)
        
        # ---------- Loss panel ----------
        fig, ax = plt.subplots(1, 4, figsize=(12, 3), constrained_layout=True)

        losses = [h_loss, h_loss_static, h_loss_dynamic, h_loss_trans]
        names  = ['overall', 'static', 'dynamic', 'trans']

        for i, (vals, name) in enumerate(zip(losses, names)):
            y = np.asarray(vals, dtype=float)
            ax[i].plot(y, color='black', lw=1)
            ax[i].set_title(name)
            ax[i].set_xlabel('epoch'); ax[i].set_ylabel('loss')

        report.add_figure(fig=fig, title='Loss (train)', caption='', image_format='png')
        plt.close(fig)

        # ---------- Zero-shot panel ----------
        # Expect h_zs_*: list over epochs of tensors (n_words, n_subs)
        fig, ax = plt.subplots(1, 4, figsize=(16, 3.5), constrained_layout=True)

        # word frequency bins from TRAIN
        train_cnt = train.dataset.words_cnt  # shape (n_words,)
        oov_mask = (train_cnt == 0)
        in_vocab = np.where(~oov_mask)[0]
        order = np.argsort(train_cnt[in_vocab])[::-1]        # descending freq
        in_vocab_sorted = in_vocab[order]
        bin_size = max(1, len(in_vocab_sorted) // 4)
        Q = [in_vocab_sorted[i*bin_size:(i+1)*bin_size] for i in range(4)]

        # helper to plot an epoch-wise mean ± 95% CI over subjects
        def plot_curve_from_vals(ax_axis, vals, word_index_array, color, label):
            # vals: list length E of tensors (W,S)
            # stack → (E, W, S)
            X = torch.stack(vals, dim=0)  # device could be cuda
            X = torch.nanmean(X[:, word_index_array, :], dim=1)  # (E, S)
            mu = X.mean(dim=-1)                                  # (E,)
            sd = X.std(dim=-1, unbiased=True)                   # (E,)
            se = sd / torch.sqrt(torch.tensor(X.size(-1), dtype=sd.dtype, device=sd.device))
            t  = np.arange(mu.numel())

            mu = mu.detach().cpu().numpy()
            ci = (1.96 * se).detach().cpu().numpy()
            ax_axis.plot(t, mu, color=color, label=label)
            ax_axis.fill_between(t, mu - ci, mu + ci, color=color, alpha=0.25)

        # leftmost small bars: best-epoch summary for static/dynamic
        panels = [
            (h_zs_static, 'static', 'red'),
            (h_zs_dynamic, 'dynamic', 'green'),
        ]

        for i, (vals, name, col) in enumerate(panels):
            best = vals[MAX_EPOCH]                               # (W, S)
            subs = torch.nanmean(best, dim=0)                    # (S,)
            mu = subs.mean().item()
            se = (subs.std(unbiased=True) / np.sqrt(subs.numel())).item()
            ax[0].bar(i, mu, color=col, label=name)
            ax[0].errorbar(i, mu, yerr=1.96*se, color='black', capsize=3)
        ax[0].set_title('Best epoch'); ax[0].legend()

        # time curves per quartile + OOV + all
        if cfg.train.validate.top_v == 0:
            curves = [
                ('Q1 (most freq)', 'red',    Q[0]),
                ('Q2',             'orange', Q[1]),
                ('Q3',             'green',  Q[2]),
                ('Q4 (least freq)', 'blue',  Q[3]),
            ]
            # static over epochs
            for label, color, idx in curves:
                plot_curve_from_vals(ax[1], h_zs_static, idx, color, label)
            # OOV
            oov_idx = np.where(oov_mask)[0]
            if oov_idx.size > 0:
                plot_curve_from_vals(ax[1], h_zs_static, oov_idx, 'purple', 'OOV')
        
            # all words
            plot_curve_from_vals(ax[1], h_zs_static, np.arange(train_cnt.shape[0]), 'black', 'all')
            ax[1].set_title('Static (valid)'); ax[1].legend()

            # dynamic over epochs
            for label, color, idx in curves:
                plot_curve_from_vals(ax[2], h_zs_dynamic, idx, color, label)
            if oov_idx.size > 0:
                plot_curve_from_vals(ax[2], h_zs_dynamic, oov_idx, 'purple', 'OOV')
            plot_curve_from_vals(ax[2], h_zs_dynamic, np.arange(train_cnt.shape[0]), 'black', 'all')
            ax[2].set_title('Dynamic (valid)'); ax[2].legend()
        else:
            plot_curve_from_vals(ax[1], h_zs_static, np.arange(train_cnt.shape[0]), 'black', 'V=250')
            ax[1].set_title('Static (valid)'); ax[1].legend()
            
            plot_curve_from_vals(ax[2], h_zs_dynamic, np.arange(train_cnt.shape[0]), 'black', 'V=250')
            ax[2].set_title('Dynamic (valid)'); ax[2].legend()
        
        # chance
        mu = [torch.tensor(h_zs_chance).mean().item()] * len(h_zs_chance)
        t = np.arange(len(h_zs_chance))
        ax[0].plot([-0.5, 1.5], [mu[0], mu[1]], linestyle = '--', color = 'grey')
        ax[1].plot(t, mu, linestyle = '--', color = 'grey')
        ax[2].plot(t, mu, linestyle = '--', color = 'grey')
        ax[3].plot(t, mu, linestyle = '--', color = 'grey')
        
        # overall scalar score per epoch (already in Python floats)
        ax[3].plot(np.asarray(h_score, dtype=float), color='blue')
        ax[3].axvline(MAX_EPOCH, color='gray', ls='--', lw=1)
        ax[3].set_title('Score (valid)'); ax[3].set_xlabel('epoch')

        report.add_figure(fig=fig, title='Zero-shot (valid)', caption='', image_format='png')
        plt.close(fig)
        
        # ---------- Add hyperparameters ----------
        hyper_s = torch.tensor(h_hyper_static)
        hyper_d = torch.tensor(h_hyper_dynamic)
        
        total = int(hyper_s.shape[1] + hyper_d.shape[1])
        fig, ax = plt.subplots(1, total, figsize = (3 * total, 2.5))
        
        for i in range(hyper_s.shape[1]):
            ax[i].plot(hyper_s[:,i], label = model.module.loss_static.hyper_names[i])
            ax[i].legend()
            ax[i].set_title(f'Static: {model.module.loss_static.hyper_names[i]}')
        
        for i in range(hyper_d.shape[1]):
            ax[hyper_s.shape[1] + i].plot(hyper_d[:,i], label = model.module.loss_dynamic.hyper_names[i])
            ax[hyper_s.shape[1] + i].legend()
            ax[hyper_s.shape[1] + i].set_title(f'Dynamic: {model.module.loss_dynamic.hyper_names[i]}')
        
        report.add_figure(fig = fig, title = 'Hyperparameters', caption = '', image_format = 'png')
        
        # ---------- Save ----------
        report.save(f'{path_out}train.html', overwrite=True, verbose=False)
    
    return model, optimiser, scheduler

def test(model: nn.Module, train_dl: DataLoader, valid_dl: DataLoader, test_dl: DataLoader, cfg: DictConfig, path_out: str, logger: Any, quantiles: tuple[np.ndarray] = None):
    """
    """
    
    # run desired test tasks
    test = {}
    
    for i, task in enumerate(cfg.test.tasks):
        # check task
        if 'zero_shot' in task:
            # grab task
            task = task['zero_shot']
            identity = task['name']
            
            # log
            if cfg.local_rank == 0:
                logger.info(f'Running test: {identity}...')

            # setup data for this task
            dl = train_dl if task['data'] == 'train' else \
                    valid_dl if task['data'] == 'valid' else \
                    test_dl
            
            # perform zero-shot decoding
            zs_static, zs_dynamic, zs_chance = zero_shot(model, dl, cfg, 
                                                         metric = task['metric'],
                                                         top_k = task['top_k'],
                                                         top_v = task['top_v'])
            
            # log
            if cfg.local_rank == 0:
                # check if we can/should report
                report_quantiles = (quantiles is not None) and (task['top_v'] == 0)
                
                # prepare strings
                str_static = '' if report_quantiles else 'quantiles omitted'
                str_dynamic = '' if report_quantiles else 'quantiles omitted'
                
                if report_quantiles:
                    # loop over quantiles
                    test_quantiles, test_word_quantiles = quantiles
                    
                    for j, quantile in enumerate(test_quantiles):
                        # check strings
                        if j > 0:
                            str_static += f', '
                            str_dynamic += f', '
                        
                        # grab quantile information
                        q = 'OOV' if j == 0 else f'Q{int(quantile)}'
                        indc = np.where(np.isclose(test_word_quantiles, quantile))[0]
                        indc = np.unique(test_dl.dataset.words)[indc]
                        indc = torch.from_numpy(indc).long().to(zs_static.device)
                        
                        # add quantile stats
                        str_static += f'{q}={torch.nanmean(zs_static[indc]):.4f}'
                        str_dynamic += f'{q}={torch.nanmean(zs_dynamic[indc]):.4f}'
                
                # do the logging
                logger.info(f'[Test {i:03d}] {identity}: ' + \
                            f'static\tμ={torch.nanmean(zs_static):.4f} ({str_static})')
                logger.info(f'[Test {i:03d}] {identity}: ' + \
                            f'dynamic\tμ={torch.nanmean(zs_dynamic):.4f} ({str_dynamic})')
                logger.info(f'[Test {i:03d}] {identity}: ' + \
                            f'chance\tμ={zs_chance:.4f}')
            
            # save task
            test[identity] = {'quantiles': quantiles,
                              'static': zs_static.detach().cpu(), 
                              'dynamic': zs_dynamic.detach().cpu(),
                              'chance': zs_chance}
        else:
            raise ValueError(f'Task `{task}` unknown.')
    
    # save test results
    if cfg.local_rank == 0:
        torch.save(test, f'{path_out}best_eval.pt')