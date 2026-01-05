import os
import numpy as np
from scipy.signal import cheby2, filtfilt
import scipy.io

root_path = rf'SEED/'
dst_dir = rf'SEED/split_trials'
os.makedirs(dst_dir, exist_ok=True)

TRIAL_LABELS = np.array([1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 0, 1, -1])

# SEED数据集中15个被试者的人名
short_name = [
    'djc', 'jl', 'jj', 'lqj', 'ly', 'mhw', 'phl', 'sxy', 'wk', 'ww', 'wsf', 'wyw', 'xyl', 'ys', 'zjy'
]

def sort_file_list(path):
    # 获取目录下所有文件
    files = [f for f in os.listdir(path) if f.endswith('.mat') and f != 'label.mat']
    files_sorted = sorted(files, key = lambda x: (int(x.split('_')[0]), int(x.split('_')[1].split('.')[0])))
    name_maps = {}
    idx = 0

    for i in range(15):
        for j in range(3):
            if idx < len(files_sorted):
                name_maps[files_sorted[idx]] = f'S{i+1}_{j+1}.mat'
                idx += 1
    def show():
        print("映射关系:")
        for k, v in name_maps.items():
            print(f"{k} -> {v}")
    # show()
    return name_maps

def change_name(orignal_name):
    name_maps = sort_file_list(root_path)
    if orignal_name in name_maps:
        return name_maps[orignal_name]
    else:
        return None

def main():
    '''
    将SEED数据集按trial拆分并保存
    1. 对每个trial进行带通滤波(4-47Hz)
    2. 对每个trial进行z-score标准化
    3. 保存为单独的.mat文件，包含trial_data和trial_label
    4. 文件命名格式为S{sub_idx}_{session_idx}_{trial_idx}.mat
    '''
    print(f"data source: {root_path}")
    print(f"save target: {dst_dir}")

    label_mat = scipy.io.loadmat(os.path.join(root_path, 'label.mat'))
    labels = label_mat['label'].squeeze()
    print(labels)

    fs = 200
    low = 4
    high = 47

    # 设计带通滤波器,6阶,60dB衰减,采样频率fs,截止频率low-high
    b, a = cheby2(N = 6, rs = 60, Wn =[low, high], btype='bandpass', fs = fs)

    print("start processing data...")
    finished_names = ['10', '11', '12', '13']
    files = [f for f in os.listdir(root_path) if f.endswith('.mat') and f != 'label.mat' and f.split('_')[0] not in finished_names]

    for file in files:
        target_name = change_name(file)

        if target_name is None:
            print(f"cannot find target name for file {file}, skipped.")
            continue

        file_full_path = os.path.join(root_path, file)
        sub_idx = int(target_name.split('_')[0][1:])
        j = int(target_name.split('_')[1].split('.')[0])

        sub_prefix = short_name[sub_idx - 1]

        # 加载整个session的数据
        mat_data = scipy.io.loadmat(file_full_path)

        for k in range(1, 16):
            var_name = "%s_eeg%d" % (sub_prefix, k)
            print("var_name: ", var_name)
            trial_data = mat_data[var_name]

            trial_mean = np.mean(trial_data, axis=1, keepdims=True)
            trial_std = np.std(trial_data, axis=1, keepdims=True)

            trial_std[trial_std == 0] = 1e-6

            trial_data = (trial_data - trial_mean) / trial_std

            trial_data = filtfilt(b, a, trial_data, axis=1)

            trial_label = TRIAL_LABELS[k-1]

            save_file_name = f'S{sub_idx}/S{sub_idx}_{j}_{k}.mat'

            save_file_path = os.path.join(dst_dir, save_file_name)

            scipy.io.savemat(save_file_path, {
                'trial_data': trial_data,
                'trial_label': trial_label
            })
        

        input(f"按回车继续处理下一个session（当前Subject {sub_idx} Session {j} 已完成）...")


    print(f"all processing done. Files saved to {dst_dir}")
        
if __name__ == "__main__":
    main()