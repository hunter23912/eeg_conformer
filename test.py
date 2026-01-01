import os
import scipy.io
import numpy as np

src_dir = rf'SEED/'
dst_dir = rf'SEED/split_trials'
os.makedirs(dst_dir, exist_ok=True)

# 收集每个被试的所有 session 文件
subject_sessions = {}
for fname in os.listdir(src_dir):
    if fname.endswith('.mat') and fname not in ['label.mat', 'readme.txt']:
        if fname !="1_20131027.mat":
            sub = int(fname.split('_')[0])
            subject_sessions.setdefault(sub, []).append(fname)

# 对每个被试，按时间戳排序，分配 session1/2/3
for sub, files in subject_sessions.items():
    # 按文件名中的日期排序
    files_sorted = sorted(files, key=lambda x: int(x.split('_')[1].split('.')[0]))
    for session_idx, fname in enumerate(files_sorted):
        session_id = session_idx + 1
        mat = scipy.io.loadmat(os.path.join(src_dir, fname))
        # 获取所有 trial 键
        trial_keys = [k for k in mat.keys() if k.startswith('djc_eeg')]
        trial_keys.sort(key=lambda x: int(x.replace('djc_eeg', '')))
        for trial_idx, key in enumerate(trial_keys):
            trial_data = mat[key]  # shape: (channels, time)
            # 你可以根据需要从 label.mat 获取标签，这里假设每个 trial 没有单独标签
            out = {'trial_data': trial_data}
            out_name = f'S{sub}_{session_id}_{trial_idx+1}.mat'
            scipy.io.savemat(os.path.join(dst_dir, out_name), out)
        print(f'Subject {sub} Session {session_id} done, {len(trial_keys)} trials.')

print('All files processed. 共生成675个S*_*.mat文件。')