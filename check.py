import os
import scipy.io
import numpy as np
from pprint import pprint
seed_split_trials_dir = 'SEED/split_trials/'
seed_data_cv5fold_dir = 'SEED/data_cv5fold/'
seed_original_dir = '../SEED/SEED/Preprocessed_EEG/'

TRIAL_LABELS = np.array([1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 0, 1, -1])



# 查看mat文件内容
def check_mat_structure(dir):
    labels_tmp = scipy.io.loadmat(os.path.join(dir, '1_20131027.mat'))
    print("content:")
    pprint(labels_tmp["djc_eeg1"])

def check_cv5fold_mat_structure():
    data = np.load(os.path.join(seed_data_cv5fold_dir, 'S1', 'S1_session1.npy'), allow_pickle=True)
    label = np.load(os.path.join(seed_data_cv5fold_dir, 'S1', 'S1_session1_label.npy'), allow_pickle=True)
    print("data shape:", data.shape)
    print("label shape:", label.shape)
    for i in range(len(data)):
        data_shape = data[i].shape
        label_shape = label[i].shape
        l_val = label[i][0]

        print(f"  Trial {i+1}: data shape: {data_shape}, label shape: {label_shape}, label value: {l_val}")
        input("Press Enter to continue...")

def check_gpu():
    import torch
    print("PyTorch Version:", torch.__version__)
    print("CUDA Available:", torch.cuda.is_available())
    print("CUDA Version:", torch.version.cuda)
    print("Device Count:", torch.cuda.device_count())

    if torch.cuda.is_available():
        print("Current Device:", torch.cuda.current_device())
        print("Device Name:", torch.cuda.get_device_name(0))
    else:
        print("No GPU detected. Please check your driver or CUDA installation.")

if __name__ == '__main__':
    check_gpu()
    # check_cv5fold_mat_structure()
    # check_mat_structure(seed_original_dir)