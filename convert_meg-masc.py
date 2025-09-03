import gzip, pickle
import numpy as np
import mne
import h5py
from pathlib import Path
from sklearn.preprocessing import RobustScaler

def convert_all_subjects_to_h5(raw_root: str, out_dir: str, compression = 'gzip'):
    '''
    '''
    
    # setup paths
    raw_root = Path(raw_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok = True, parents = True)
    
    # loop over subjects
    for subj_path in sorted(raw_root.glob('sub-*/')):
        # grab subject
        subj = subj_path.name
        print("Loading", subj, end = '\r')
        
        # load metadata
        with gzip.open(subj_path / 'tags.pkl.gz', 'rb') as f:
            hashes, tags, *_ = pickle.load(f)
            tags = np.asarray(tags, dtype = str)
            hashes = np.asarray(hashes, dtype = str)
        
        # load epochs array
        with gzip.open(subj_path / 'epochs.pkl.gz', 'rb') as f:
            epochs = pickle.load(f)
            epochs = np.asarray(epochs, dtype = np.float32)
        
        # scale data
        print("Scaling", subj, end = '\r')
        N, C, T = epochs.shape
        epochs = (epochs - epochs[...,0:25].mean(axis = -1, keepdims = True))
        scaler = RobustScaler()
        epochs = scaler.fit_transform(epochs.swapaxes(1, 2).reshape((N * T, C))).reshape(N, T, C).swapaxes(1, 2)
        epochs = np.clip(epochs, a_min = -5, a_max = 5)
        
        # write to h5
        print("Writing", subj, end = '\r')
        out_file = out_dir / f'{subj}.h5'
        with h5py.File(out_file, 'w') as hf:
            # create epochs data set
            hf.create_dataset('epochs', data = epochs, compression = compression, chunks = (1, epochs.shape[1], epochs.shape[2]))
            
            # create tags data set
            dt = h5py.string_dtype(encoding = 'utf-8')
            hf.create_dataset('tags', data = tags.astype(dt), compression = compression)
            
            # create hashes data set
            hf.create_dataset('hashes', data = hashes.astype(dt), compression = compression)
        
        print("Completed ", subj)
        
    # finally, write sensor coords
    raw = mne.io.read_raw_kit(f'./data/meg-masc/sub-01/ses-0/meg/sub-01_ses-0_task-0_meg.con', verbose = False, preload = False).pick(picks = 'meg')
    pos2d = mne.channels.find_layout(raw.info).pos[:,0:2]
    xy = pos2d - pos2d.min(axis = 0, keepdims = True)
    xy /= xy.max(axis = 0, keepdims = True)
    np.save(f'./data/meg-masc/coords.npy', xy)
    
if __name__ == '__main__':
    convert_all_subjects_to_h5(f'./data/meg-masc/', f'./data/meg-masc/h5/')