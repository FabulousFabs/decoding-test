import argparse
import numpy as np
import pandas as pd
import mne
import mne_bids
import os, sys
import warnings
import re
import pickle, gzip
import h5py

from typing import Any, Union, Dict

from tqdm import tqdm


def main():
    '''
    '''

    # setup parser
    parser = argparse.ArgumentParser(description = 'Script to preprocess MEG data for one subject (MEG-MASC data).')
    
    # arguments
    parser.add_argument('--sub', type = str, default = None, help = 'Which subject to preprocess.')
    parser.add_argument('--path', type = str, default = f'./data/meg-masc/', help = 'Path to data set')
    parser.add_argument('--bpl', type = float, default = 0.1, help = 'Bandpass filter (lower)')
    parser.add_argument('--bph', type = float, default = 40.0, help = 'Bandpass filter (upper)')
    parser.add_argument('--fs', type = float, default = 50.0, help = 'Target sampling frequency')
    parser.add_argument('--recon', type = int, default = 0, choices = [0, 1], help = 'Should freesurfer reconstruction be called?')
    parser.add_argument('--recon_n_jobs', type = int, default = 8, help = 'Number of jobs to run (affects only freesurfer).')
    parser.add_argument('--recon_args', type = str, default = '', help = 'Additional arguments to pass to reconstruction.')
    parser.add_argument('--parcellation', type = str, default = 'aparc.a2009s', help = 'Which parcellation atlas to use?')
    
    # parse arguments
    arg = parser.parse_args()
    
    # setup our data lists
    tags_w = []
    onsets_w = []
    offsets_w = []
    tags_p = []
    onsets_p = []
    offsets_p = []
    hashes = []
    list_raw = []
    list_epochs = []
    
    # keep track of the temporal offsets in our main files
    offset = 0.0
    
    # load the data
    for session in range(2):
        for task in range(4):
            # log
            print(f'[sub-{arg.sub}_ses-{session}_task-{task}] Loading...')
            
            # let's check that this session really exists for this subject
            if os.path.exists(f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_task-{task}_meg.con') == False:
                print(f'[sub-{arg.sub}_ses-{session}_task-{task}] Skipped (missing data).')
                continue
            
            # generate meta data
            print(f'[sub-{arg.sub}_ses-{session}_task-{task}] Generating metadata...')
            bids_path = mne_bids.BIDSPath(
                subject = arg.sub,
                session = str(session),
                task = str(task),
                datatype = "meg",
                root = arg.path,
            )
            
            # load raw from bids, for easy event segmentation
            raw = mne_bids.read_raw_bids(bids_path, verbose = False)
            
            meta = list()
            for annot in raw.annotations:
                d = eval(annot.pop("description"))
                for k, v in annot.items():
                    assert k not in d.keys()
                    d[k] = v
                meta.append(d)
            meta = pd.DataFrame(meta)
            
            # tag words from narrative
            meta["is_word"] = False
            words = meta.loc[(meta.kind == 'word') & (meta.condition == 'sentence')].copy()
            assert len(words) > 10
            meta.loc[words.index, "is_word"] = True
            
            # tag phonemes from narrative
            meta["is_phoneme"] = False
            phonemes = meta.loc[(meta.kind == 'phoneme') & (meta.condition == 'sentence')].copy()
            assert len(phonemes) > 10
            meta.loc[phonemes.index, "is_phoneme"] = True
            
            # query for phonemes
            meta = meta.query('is_word==True')
            
            # retrieve tags from meta data
            i_tags_w = np.array(words.word.tolist())
            i_onsets_w = offset + np.array(words.onset.tolist())
            i_offsets_w = i_onsets_w + np.array(words.duration.tolist())
            
            i_tags_p = np.array(phonemes.phoneme.tolist())
            i_onsets_p = offset + np.array(phonemes.onset.tolist())
            i_offsets_p = i_onsets_p + np.array(phonemes.duration.tolist())
            
            tags_w = np.concatenate((tags_w, i_tags_w))
            onsets_w = np.concatenate((onsets_w, i_onsets_w))
            offsets_w = np.concatenate((offsets_w, i_offsets_w))
            
            tags_p = np.concatenate((tags_p, i_tags_p))
            onsets_p = np.concatenate((onsets_p, i_onsets_p))
            offsets_p = np.concatenate((offsets_p, i_offsets_p))
            
            # retrieve sentence hashes
            import hashlib
            i_tags_s = np.array(words.sequence_id.tolist()).astype(int)
            i_sentences = np.unique(i_tags_s)
            i_sentences = np.array([' '.join(words.word[i_tags_s == sentence_i].tolist()) for sentence_i in range(i_sentences.max() + 1)])
            i_hashes = np.array([hashlib.sha256(i_sentence.encode()).hexdigest() for i_sentence in i_sentences])
            i_sentences = i_sentences[i_tags_s]
            i_hashes = i_hashes[i_tags_s]
            hashes = np.concatenate((hashes, i_hashes))
            
            # update the offset
            offset += raw.get_data().shape[-1] / raw.info['sfreq']
            
            # make sure ELP is readable
            if os.path.exists(f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_acq-ELP_headshape.pos'):
                os.rename(f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_acq-ELP_headshape.pos',
                          f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_acq-ELP_headshape.txt')
            
            # make sure HSP is readable
            if os.path.exists(f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_acq-HSP_headshape.pos'):
                os.rename(f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_acq-HSP_headshape.pos',
                          f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_acq-HSP_headshape.txt')
            
            # make sure data are readable
            assert os.path.exists(f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_task-{task}_meg.con'), "`.con` file not found."
            assert os.path.exists(f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_task-{task}_markers.mrk'), "`.mrk` file not found."
            assert os.path.exists(f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_acq-ELP_headshape.txt'), "`ELP` file not found."
            assert os.path.exists(f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_acq-HSP_headshape.txt'), "`HSP` file not found."
            
            # load raw data
            print(f'[sub-{arg.sub}_ses-{session}_task-{task}] Loading...')
            raw = mne.io.read_raw_kit(f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_task-{task}_meg.con',
                                        mrk = f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_task-{task}_markers.mrk',
                                        elp = f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_acq-ELP_headshape.txt',
                                        hsp = f'{arg.path}/sub-{arg.sub}/ses-{session}/meg/sub-{arg.sub}_ses-{session}_acq-HSP_headshape.txt', verbose = False)

            # bandpass filter the data
            print(f'[sub-{arg.sub}_ses-{session}_task-{task}] Filtering... [BP {arg.bpl}-{arg.bph}Hz]')
            raw.load_data().filter(arg.bpl, arg.bph, n_jobs = 1, verbose = False)

            # segment into epochs
            print(f'[sub-{arg.sub}_ses-{session}_task-{task}] Preparing epochs...')
            events = np.c_[
                meta.onset * raw.info["sfreq"], np.ones((len(meta), 2))
            ].astype(int)
            
            current_sfreq = raw.info["sfreq"]
            decim = np.round(current_sfreq / arg.fs).astype(int)
            
            epochs = mne.Epochs(
                raw,
                events,
                tmin = 0.0,
                tmax = 3.0,
                baseline = (0.0, 0.5),
                metadata = meta,
                preload = True,
                event_repeated = 'drop',
                verbose = False,
                decim = decim,
                picks = 'meg'
            )['is_word']
            
            if len(list_epochs) == 0: list_epochs = epochs.get_data()
            else: list_epochs = np.concatenate((list_epochs, epochs.get_data()), axis = 0)
    
    # apply baseline corrections
    #print(f'Baseline corrections...')
    #list_epochs = (list_epochs - list_epochs[...,0:25].mean(axis = -1, keepdims = True))
    
    # write to h5
    out_file = f'{arg.path}/h5/sub-{arg.sub}.h5'
    compression = 'gzip'
    
    print(f'Saving data...')
    with h5py.File(out_file, 'w') as hf:
        # create epochs data set
        hf.create_dataset('epochs', data = list_epochs, compression = compression, chunks = (1, list_epochs.shape[1], list_epochs.shape[2]))
        
        # create tags data set
        dt = h5py.string_dtype(encoding = 'utf-8')
        hf.create_dataset('tags', data = tags_w.astype(dt), compression = compression)
        
        # create hashes data set
        hf.create_dataset('hashes', data = hashes.astype(dt), compression = compression)
    
    print(f'Saving tags...')
    with gzip.open(f'{arg.path}/sub-{arg.sub}/tags.pkl.gz', 'wb') as f:
        pickle.dump((hashes,
                     tags_w, onsets_w, offsets_w,
                     tags_p, onsets_p, offsets_p), f)
    
if __name__ == '__main__':
    main()