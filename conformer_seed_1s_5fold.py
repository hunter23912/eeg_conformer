
"""
EEG Conformer

本脚本用于在SEED数据集上进行1秒片段的严格5折交叉验证。
主要流程：
1. 加载预处理好的SEED数据（每个trial已切分为200采样点的片段，保留trial层级）
2. 构建Conformer模型（PatchEmbedding+TransformerEncoder+分类头）
3. 按被试和fold循环，进行训练和测试，记录准确率
"""


import argparse
import os
# 设置使用的GPU编号
gpus = [0]
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ["CUDA_VISIBLE_DEVICES"] = ','.join(map(str, gpus))

import numpy as np
import math
import glob
import random
import itertools
import datetime
import time
import datetime
import sys
import scipy.io

import torchvision.transforms as transforms
from torchvision.utils import save_image, make_grid

from torch.utils.data import DataLoader
from torch.autograd import Variable
from torchsummary import summary
import torch.autograd as autograd
from torchvision.models import vgg19

import torch.nn as nn
import torch.nn.functional as F
import torch
import torch.nn.init as init

from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms
from sklearn.decomposition import PCA

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch import nn
from torch import Tensor
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor
from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange, Reduce

import matplotlib.pyplot as plt
# from torch.utils.tensorboard import SummaryWriter
from torch.backends import cudnn
cudnn.benchmark = False
cudnn.deterministic = True

class PatchEmbedding(nn.Module):
    """
    PatchEmbedding: 用于将原始EEG片段通过卷积变换为嵌入特征。
    这里采用SEED专用的ShallowNet结构。
    输入: (batch, 1, 62, 200)
    输出: (batch, patch数, emb_size)
    """
    def __init__(self, emb_size=40):
        super().__init__()

        # ShallowNet结构，适配SEED数据
        self.shallownet = nn.Sequential(
            nn.Conv2d(1, 40, (1, 25), (1, 1)), # 时间卷积
            nn.Conv2d(40, 40, (62, 1), (1, 1)), # 空间卷积
            nn.BatchNorm2d(40), # 批归一化，40是通道数
            nn.ELU(), # 激活函数
            nn.AvgPool2d((1, 75), (1, 15)), # 平均池化
            nn.Dropout(0.5), # Dropout防过拟合，0.5是概率
        )

        # 投影到emb_size维度,便于Transformer处理
        self.projection = nn.Sequential(
            nn.Conv2d(40, emb_size, (1, 1), stride=(1, 1)), # 1x1卷积投影
            Rearrange('b e (h) (w) -> b (h w) e'), # 重排张量形状
        )

    # 前向传播
    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, 1, 62, 200)
        x = self.shallownet(x)
        x = self.projection(x)
        return x


class MultiHeadAttention(nn.Module):
    """
    多头自注意力模块，支持残差连接。
    输入: (batch, patch数, emb_size)
    输出: (batch, patch数, emb_size)
    """
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        '''
        1.用q,k计算相似度(我关心的特征和你提供的特征的匹配度)，得到注意力权重
        2.用这些权重对v进行加权,实现信息的全局融合
        '''
        self.keys = nn.Linear(emb_size, emb_size) # 当前patch具备什么特征(可以被其他patch检测到的特征)
        self.queries = nn.Linear(emb_size, emb_size) # q当前patch想关注什么特征(表达在全局范围内想要寻找的信息)
        self.values = nn.Linear(emb_size, emb_size) # v当前位置包含的信息内容(是最终被加权汇聚的信息体)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size) # 拼接后多个head是分块排列的,需要线性映射融合

    # 多头注意力的核心实现
    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        # 进行多头拆分，b: batch, n: patch数, h: 头数, d: 每头维度
        queries = rearrange(self.queries(x), "b n (h d) -> b h n d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b n (h d) -> b h n d", h=self.num_heads)
        values = rearrange(self.values(x), "b n (h d) -> b h n d", h=self.num_heads)

        # 将最后一个维度d进行点积，得到注意力权重矩阵,都是四维张量,energy:(b, h, q, k)记录了每个query和key的相似度
        energy = torch.einsum('bhqd, bhkd -> bhqk', queries, keys)  
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)

        # 归一化注意力权重,防止点积结果过大
        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)

        # Dropout
        att = self.att_drop(att)

        # 注意力矩阵和values的矩阵乘积,得到加权后的输出。att:(b, h, n, n), values:(b, h, n, d) qkv维度都是n
        out = torch.einsum('bhal, bhlv -> bhav ', att, values)

        # 合并多头，升维到emb_size
        out = rearrange(out, "b h n d -> b n (h d)")

        # 混合多头输出
        out = self.projection(out)

        return out


class ResidualAdd(nn.Module):
    """
    残差连接包装器。
    """
    def __init__(self, fn):
        super().__init__()
        self.fn = fn 

    # x + fn(x)
    def forward(self, x, **kwargs):
        res = x # 原始输入
        x = self.fn(x, **kwargs) # 这一层得到的信息
        x += res # 残差连接
        return x


class FeedForwardBlock(nn.Sequential):
    """
    前馈全连接模块，两层线性映射，GELU激活，主要是引入非线性并强化attention后的特征表达能力。
    """
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )

# 没有使用到的GELU实现
# class GELU(nn.Module):
    # def forward(self, input: Tensor) -> Tensor:
        # return input*0.5*(1.0+torch.erf(input/math.sqrt(2.0)))
        # 一个常用的GELU近似实现
        # return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * input ** 3)))

class TransformerEncoderBlock(nn.Sequential):
    """
    Transformer编码器Block，一个标准的编码器层: LN->MHA->LN->FFN
    """
    def __init__(self,
                 emb_size,
                 num_heads=5,
                 drop_p=0.5,
                 forward_expansion=4,
                 forward_drop_p=0.5):
        super().__init__(
            # 都用了残差连接，x分别与MHA和FFN的输出相加
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p)
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(
                    emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                nn.Dropout(drop_p)
            )
            ))


class TransformerEncoder(nn.Sequential):
    """
    多层Transformer编码器，层数：depth。
    由多个TransformerEncoderBlock堆叠而成。
    """
    def __init__(self, depth, emb_size):
        super().__init__(*[TransformerEncoderBlock(emb_size) for _ in range(depth)])


class ClassificationHead(nn.Sequential):
    """
    分类头: 针对不同任务的分类器设计。
    包含多种分类头实现，可根据需要选择。
    """
    def __init__(self, emb_size, n_classes):
        super().__init__()

        # 对输入的patch序列进行平均池化，从190维降到1维
        self.cov = nn.Sequential(
            nn.Conv1d(190, 1, 1, 1), # 分别是输入通道数，输出通道数，卷积核大小，步长
            nn.LeakyReLU(0.2), # 激活函数，负斜率为0.2
            nn.Dropout(0.5)
        )

        # 对平均池化，归一化，全连接分类，适合Transformer输出
        self.clshead = nn.Sequential(
            Reduce('b n e -> b e', reduction='mean'),
            nn.LayerNorm(emb_size),
            nn.Linear(emb_size, n_classes)
        )

        # 均值池化后的全连接分类，适合需要更强特征变换和正则化的场景
        self.clshead_fc = nn.Sequential(
            Reduce('b n e -> b e', reduction='mean'),
            nn.LayerNorm(emb_size),
            nn.Linear(emb_size, 32),
            nn.ELU(),
            nn.Dropout(0.5),
            nn.Linear(32, n_classes)
        )

        # 对展平后的特征做分类280->32->3
        self.fc = nn.Sequential(
            nn.Linear(280, 32),
            nn.ELU(),
            nn.Dropout(0.3),
            nn.Linear(32, 3)
        )

    # 
    def forward(self, x):
        x = x.contiguous().view(x.size(0), -1) # -1表示自适应计算展平后的维度，如：（32，40，1，7）->（32，280）
        out = self.fc(x) # 实际使用的分类头
        
        return x, out


# ! Rethink the use of Transformer for EEG signal
class ViT(nn.Sequential):
    """
    主模型: Vision Transformer PatchEmbedding + TransformerEncoder + 分类头
    """
    def __init__(self, emb_size=40, depth=6, n_classes=4, **kwargs):
        super().__init__(

            PatchEmbedding(emb_size), 
            TransformerEncoder(depth, emb_size),
            ClassificationHead(emb_size, n_classes) # 在这个模块中，会自动调用其中重写过的forward方法
        )


class ExGAN():
    """
    实验类：负责数据加载、划分、标准化、模型训练与评估。
    """
    def __init__(self, nsub, fold):
        # super(ExGAN, self).__init__()
        self.batch_size = 200 
        self.n_epochs = 100  #1000
        self.img_height = 22 # 通道数
        self.img_width = 600 # 采样点数
        self.channels = 1 # 将EEG视为单通道图像
        self.c_dim = 4 # 分类类别数
        self.lr = 0.0002 # 学习率
        self.b1 = 0.5 # Adam优化器参数beta1
        self.b2 = 0.999 # Adam优化器参数beta2
        self.alpha = 0.0002 # 权重系数，平衡不同损失函数
        self.dimension = (190, 50) # 特征维度,用于中心损失等特征对齐操作
        self.nSub = nsub # 被试编号

        self.start_epoch = 0 # 训练起始轮次
        self.root = 'SEED/data_cv5fold/'

        self.pretrain = False # 是否加载预训练模型

        # 记录当前被试和fold的训练日志文件
        log_dir = "results/5-fold/real/"
        os.makedirs(log_dir, exist_ok=True)
        self.log_write = open(os.path.join(log_dir, "log_subject%d_fold%d.txt" % (self.nSub, fold+1)), "w")

        # 汇总输入数据的形状（channels, height, width）
        self.img_shape = (self.channels, self.img_height, self.img_width)

        # 定义Tensor类型
        # self.Tensor = torch.cuda.FloatTensor
        # self.LongTensor = torch.cuda.LongTensor
        self.Tensor = torch.cuda.FloatTensor if torch.cuda.is_available() else torch.FloatTensor
        self.LongTensor = torch.cuda.LongTensor if torch.cuda.is_available() else torch.LongTensor

        device = torch.device("cuda" if torch.cuda.is_available() else exit("111"))

        # 定义损失函数
        self.criterion_l1 = torch.nn.L1Loss().to(device) # 平均绝对误差损失
        self.criterion_l2 = torch.nn.MSELoss().to(device) # 均方误差损失
        self.criterion_cls = torch.nn.CrossEntropyLoss().to(device) # 交叉熵损失
        # self.criterion_l1 = torch.nn.L1Loss().cuda()
        # self.criterion_l2 = torch.nn.MSELoss().cuda()
        # self.criterion_cls = torch.nn.CrossEntropyLoss().cuda()

        # 实例化模型ViT(Conformer), 并使用DataParallel进行多GPU并行加速
        self.model = ViT().to(device)
        self.model = nn.DataParallel(self.model)
        self.model = self.model.to(device)

        # --------
        # self.model = ViT().cuda()
        # self.model = nn.DataParallel(self.model, device_ids=[i for i in range(len(gpus))])
        # self.model = self.model.cuda()
        # --------

        # 存储每个类别的特征中心
        self.centers = {}

    # segmentation and reconstruction数据增强（并未使用）
    def interaug(self, timg, label): # timg: (N, 1, 62, 200)
        '''
        将 Batch 内属于同一类别的样本按时间轴切分成 8 段,
        随机抽取不同样本的片段重新拼接成新样本，以扩充训练数据。
        '''

        aug_data = []
        aug_label = []
        for cls4aug in range(3):
            cls_idx = np.where(label == cls4aug)
            tmp_data = timg[cls_idx]
            tmp_label = label[cls_idx]

            tmp_aug_data = np.zeros((int(self.batch_size / 3), 1, 62, 200))
            for ri in range(int(self.batch_size / 3)):
                for rj in range(8):
                    rand_idx = np.random.randint(0, tmp_data.shape[0], 8)
                    tmp_aug_data[ri, :, :, rj * 25:(rj + 1) * 25] = tmp_data[rand_idx[rj], :, :,
                                                                      rj * 25:(rj + 1) * 25]

            aug_data.append(tmp_aug_data)
            aug_label.append(tmp_label[:int(self.batch_size / 3)])
        aug_data = np.concatenate(aug_data)
        aug_label = np.concatenate(aug_label)
        aug_shuffle = np.random.permutation(len(aug_data))
        aug_data = aug_data[aug_shuffle, :, :]
        aug_label = aug_label[aug_shuffle]

        aug_data = torch.from_numpy(aug_data).cuda()
        aug_data = aug_data.float()
        aug_label = torch.from_numpy(aug_label).cuda()
        aug_label = aug_label.long()
        return aug_data, aug_label

    def get_source_data(self, fold):
        """
        加载并划分数据为训练集和测试集，按trial内5折划分。

        逻辑：
        加载15个trial对象数组；
        在每个trial内部计算一个fold的片段数；
        根据fold索引提取测试片段，剩余作为训练片段；
        使用训练集的均值和标准差对训练集和测试集进行标准化。

        返回：标准化后的训练数据、训练标签、测试数据、测试标签
        """
        # 加载预处理好的对象数组 (15个trial)
        self.all_data = np.load(self.root + 'S%d/S%d_session1.npy' % (self.nSub, self.nSub), allow_pickle=True)
        self.all_label = np.load(self.root + 'S%d/S%d_session1_label.npy' % (self.nSub, self.nSub), allow_pickle=True)
        self.train_data = []
        self.train_label = []
        self.test_data = []
        self.test_label = []

        # 遍历15个trial，trial内部做5折划分
        for tri in range(np.shape(self.all_data)[0]):
            tmp_tri = np.array(self.all_data[tri])  # (片段数, 62, 200)
            tmp_tri_label = np.array(self.all_label[tri])

            one_fold_num = np.shape(tmp_tri)[0] // 5  # 每折片段数
            tri_num =  one_fold_num * 5 # 总片段数

            # 生成训练集和测试集索引
            tmp_tri_idx = np.arange(tri_num) # 所有片段索引
            test_idx = np.arange(one_fold_num * fold, one_fold_num * (fold+1)) # 测试集索引
            train_idx = np.delete(tmp_tri_idx, test_idx)

            self.train_data.append(tmp_tri[train_idx])
            self.train_label.append(tmp_tri_label[train_idx])
            self.test_data.append(tmp_tri[test_idx])
            self.test_label.append(tmp_tri_label[test_idx])
        
        # trial维合并，扩展为 (N, 1, 62, 200)，适配模型输入（batch, channel, height, width）
        self.train_data = np.concatenate(self.train_data)
        self.train_data = np.expand_dims(self.train_data, axis=1)
        self.train_label = np.concatenate(self.train_label)
        self.test_data = np.concatenate(self.test_data)
        self.test_data = np.expand_dims(self.test_data, axis=1)
        self.test_label = np.concatenate(self.test_label)

        # 打乱训练集
        shuffle_num = np.random.permutation(len(self.train_data))
        self.train_data = self.train_data[shuffle_num, :, :, :]
        self.train_label = self.train_label[shuffle_num]

        # 训练集标准化，测试集用同样均值方差
        target_mean = np.mean(self.train_data)
        target_std = np.std(self.train_data)
        self.train_data = (self.train_data - target_mean) / target_std
        self.test_data = (self.test_data - target_mean) / target_std

        return self.train_data, self.train_label, self.test_data, self.test_label

    # 并未使用到的学习率更新函数
    def update_lr(self, optimizer, lr):
        '''
        手动更新学习率，optimizer: 优化器对象
        '''
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

    # 另一种数据增强，通常用于BCIIV2a
    def aug(self, img, label):
        aug_data = []
        aug_label = []
        for cls4aug in range(4):
            cls_idx = np.where(label == cls4aug + 1)
            tmp_data = img[cls_idx]
            tmp_label = label[cls_idx]

            tmp_aug_data = np.zeros(tmp_data.shape)
            for ri in range(tmp_data.shape[0]):
                for rj in range(8):
                    rand_idx = np.random.randint(0, tmp_data.shape[0], 8)
                    tmp_aug_data[ri, :, :, rj * 125:(rj + 1) * 125] = tmp_data[rand_idx[rj], :, :, rj * 125:(rj + 1) * 125]

            aug_data.append(tmp_aug_data)
            aug_label.append(tmp_label)
        aug_data = np.concatenate(aug_data)
        aug_label = np.concatenate(aug_label)
        aug_shuffle = np.random.permutation(len(aug_data))
        aug_data = aug_data[aug_shuffle, :, :]
        aug_label = aug_label[aug_shuffle]

        return aug_data, aug_label

    # 中心损失的辅助函数（并未使用）
    def update_centers(self, feature, label):
        '''
        update_centers 的 Docstring
        计算当前batch特征与类中心的偏移量，并更新类中心
        :param feature: 模型提取的特征向量
        :param label: 标签向量
        '''
        deltac = {}
        count = {}
        count[0] = 0
        for i in range(len(label)):
            l = label[i]
            if l in deltac:
                deltac[l] += self.centers[l]-feature[i]
            else:
                deltac[l] = self.centers[l]-feature[i]
            if l in count:
                count[l] += 1
            else:
                count[l] = 1

        for ke in deltac.keys():
            deltac[ke] = deltac[ke]/(count[ke]+1)

        return deltac

    # 核心训练与评估循环
    def train(self, fold):
        '''
        train 的 Docstring
        
        :param fold: 当前折
        '''

        # 获取划分好的训练和测试数据
        img, label, test_data, test_label = self.get_source_data(fold)

        img = torch.from_numpy(img)
        label = torch.from_numpy(label + 1) # 先将标签变成0，1，2，再转为tensor

        # 构建DataLoader和TensorDataset
        dataset = torch.utils.data.TensorDataset(img, label)
        self.dataloader = torch.utils.data.DataLoader(dataset=dataset, batch_size=self.batch_size, shuffle=True)

        test_data = torch.from_numpy(test_data)
        test_label = torch.from_numpy(test_label + 1)
        test_dataset = torch.utils.data.TensorDataset(test_data, test_label)
        self.test_dataloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=self.batch_size, shuffle=True)

        for i in range(self.c_dim):
            self.centers[i] = torch.randn(self.dimension)
            self.centers[i] = self.centers[i].cuda()

        # Optimizers
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, betas=(self.b1, self.b2))

        test_data = Variable(test_data.type(self.Tensor)) # 早期将张量包装成可自动求导的变量，但现在Tensor本身已经支持自动求导等价于Tensor
        test_label = Variable(test_label.type(self.LongTensor))

        bestAcc = 0
        averAcc = 0
        num = 0
        Y_true = 0
        Y_pred = 0

        # Train the cnn model
        total_step = len(self.dataloader)
        curr_lr = self.lr

        for e in range(self.n_epochs):
            in_epoch = time.time()
            self.model.train()
            for i, (img, label) in enumerate(self.dataloader):

                img = Variable(img.cuda().type(self.Tensor))
                # img = self.active_function(img)
                label = Variable(label.cuda().type(self.LongTensor))

                tok, outputs = self.model(img)

                # Central loss
                cen_feature = tok
                cen_label = label
                nplabela = cen_label.cpu().numpy()


                loss = self.criterion_cls(outputs, label)

                self.optimizer.zero_grad() # 梯度清零
                loss.backward()
                self.optimizer.step() # 参数更新

            out_epoch = time.time()

            if (e + 1) % 1 == 0:
                self.model.eval()
                Tok, Cls = self.model(test_data)

                loss_test = self.criterion_cls(Cls, test_label)
                y_pred = torch.max(Cls, 1)[1]
                acc = float((y_pred == test_label).cpu().numpy().astype(int).sum()) / float(test_label.size(0))
                train_pred = torch.max(outputs, 1)[1]
                train_acc = float((train_pred == label).cpu().numpy().astype(int).sum()) / float(label.size(0))
                # print('The epoch is:', e, '  The accuracy is:', acc)
                print('Epoch:', e,
                      '  Train loss: %.4f' % loss.detach().cpu().numpy(),
                      '  Test loss: %.4f' % loss_test.detach().cpu().numpy(),
                      '  Train acc: %.4f' % train_acc,
                      '  Test acc: %.4f' % acc)
                self.log_write.write(str(e) + "    " + str(acc) + "\n")
                num = num + 1
                averAcc = averAcc + acc
                if acc > bestAcc:
                    bestAcc = acc
                    Y_true = test_label
                    Y_pred = y_pred
            
            print("epoch %d duration: " % e + str(out_epoch - in_epoch))

        averAcc = averAcc / num
        print('The average accuracy of fold%d is:' %(fold+1), averAcc)
        print('The best accuracy of fold%d is:' %(fold+1), bestAcc)
        self.log_write.write('The average accuracy of fold%d is: ' %(fold+1) + str(averAcc) + "\n")
        self.log_write.write('The best accuracy fold%d is: ' %(fold+1) + str(bestAcc) + "\n")
        return bestAcc, averAcc, Y_true, Y_pred
        # writer.close()


def main():
    """
    主函数：遍历15个被试，每个被试做5折交叉验证，记录准确率。
    """
    best = 0
    aver = 0
    # result_write = open("/Code/CT/results/seed/5-fold/sub_result.txt", "w")
    result_dir = "results/5-fold/"
    os.makedirs(result_dir, exist_ok=True)
    result_write = open(os.path.join(result_dir, "sub_result.txt"), "w")

    for i in range(15):
        starttime = datetime.datetime.now()
        seed_n = np.random.randint(2021) # 生成一个种子编号

        result_write.write('--------------------------------------------------')
        # 通过编号来控制随机的相同度，保证可复现
        random.seed(seed_n) # 设置random模块的种子
        np.random.seed(seed_n) # 设置numpy模块的种子
        torch.manual_seed(seed_n) # 设置torch模块的种子
        torch.cuda.manual_seed(seed_n) # 设置torch.cuda模块的种子
        torch.cuda.manual_seed_all(seed_n) # 设置所有GPU的种子
        print('Subject %d' % (i+1))
        
        result_write.write('Subject ' + str(i + 1) + ' : ' + 'Seed is: ' + str(seed_n) + "\n")

        ba = 0
        aa = 0
        bestAcc = 0
        averAcc = 0

        # 5折交叉验证
        for fold in range(5):
            exgan = ExGAN(i + 1, fold)
            ba, aa, _, _ = exgan.train(fold)
            result_write.write('Best acc of fold' + str(fold+1) + 'is: ' + str(ba) + "\n")
            result_write.write('Aver acc of fold' + str(fold+1) + 'is: ' + str(aa) + "\n")
            bestAcc += ba
            averAcc += aa

        bestAcc /= 5
        averAcc /= 5
        result_write.write('5-fold Best acc is: ' + str(bestAcc) + "\n")
        result_write.write('5-fold Aver acc is: ' + str(averAcc) + "\n")
        # best, aver 统计所有被试的平均
        best = best + bestAcc
        aver = aver + averAcc
        endtime = datetime.datetime.now()
        print('subject %d duration: '%(i+1) + str(endtime - starttime))

    best = best / 15
    aver = aver / 15

    result_write.write('--------------------------------------------------')
    result_write.write('All subject Best accuracy is: ' + str(best) + "\n")
    result_write.write('All subject Aver accuracy is: ' + str(aver) + "\n")
    result_write.close()


if __name__ == "__main__":
    # 程序入口，打印时间戳
    print(time.asctime(time.localtime(time.time())))
    main()
    print(time.asctime(time.localtime(time.time())))
