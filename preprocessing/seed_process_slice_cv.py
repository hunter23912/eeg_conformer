# used for SEED dataset 5-fold cross validation

import os
import numpy as np
import scipy.io
root_path = 'SEED/split_trials/'
save_path = 'SEED/data_cv5fold/'

os.makedirs(save_path, exist_ok=True)

# 每个trial对应的标签
TRIAL_LABELS = np.array([1, 0, -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 0, 1, -1])


def old_process():
    '''
    对SEED数据集进行按trial切分保存的旧处理方式
    1. 读取每个被试每个session的trial数据
    2. 将每个trial按200时间点切分为多个小trial
    3. 保存为.npy文件，包含所有trial数据和标签
    '''
    # i, j, k  subject, session, trial
    for i in range(1,15):
        print("Processing Subject %d"%(i+1))
        one_subject = []
        one_subject_label = []
        for j in range(3):
            print("->Processing Session %d"%(j+1))
            one_session = []
            one_session_label = []
            # todo save training data 
            for k in range(15):
                print("--->Processing Trial %d"%(k+1))

                sub = 'S%d/' % (i+1)
                # 读取单个trial数据和标签
                trial_tmp = scipy.io.loadmat(root_path + sub + '%s_%d_%d.mat' % (sub[:-1], j+1, k+1))
                trial_data = trial_tmp['trial_data']
                trial_label = np.squeeze(trial_tmp['trial_label'])

                one_trial_data = []
                one_trial_label = []

                # 将trial数据按200时间点切分
                trial_number = np.int32(trial_data.shape[1]/200) # 组数
                for tmp_num in range(trial_number):
                    one_trial_data.append(trial_data[:,tmp_num*200:(tmp_num+1)*200])
                    one_trial_label.append(trial_label)
                
                # 【关键修改】：将当前 Trial 的所有切片打包成一个数组，作为一个整体存入 Session
                one_session.append(np.array(one_trial_data))
                one_session_label.append(np.array(one_trial_label))


            # 存储该session数据和标签
            os.makedirs(save_path + sub, exist_ok=True) # 创建被试文件夹
            data = np.array(one_session, dtype=object)
            label = np.array(one_session_label, dtype=object)
            np.save(save_path + sub + 'S%d_session%d.npy'%(i+1, j+1), data)
            np.save(save_path + sub + 'S%d_session%d_label.npy'%(i+1, j+1), label)

        input('Finished Subject%d' % (i+1))

if __name__ == '__main__':
    old_process()


            
        
