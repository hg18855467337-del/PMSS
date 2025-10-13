import os
import shutil
import numpy as np
import torch
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
import torch
from torch import nn
from torch.autograd import Variable
import torch.nn.functional as F
import pdb
import numpy as np
import os, sys
from datetime import datetime
import random
from PIL import Image
import torchvision.transforms as transforms
from utils import *
import matplotlib.pyplot as plt

device = torch.device('cuda', 0)

def plot_performance_comparison(orig_acc, aug_acc):
    """可视化准确率比较"""
    plt.figure(figsize=(8, 6))
    # 准确率比较
    bars = plt.bar(['Original', 'Augmented'], [orig_acc, aug_acc], 
                  color=['blue', 'green'], width=0.6)
    # 设置Y轴范围
    min_acc = min(orig_acc, aug_acc)
    max_acc = max(orig_acc, aug_acc)
    plt.ylim([min_acc - 0.05, max_acc + 0.05])
    # 添加标题和标签
    plt.ylabel('Accuracy', fontsize=12)
    plt.title('Classification Accuracy Comparison', fontsize=14)
    plt.xticks(fontsize=12)
    # 在柱子上添加准确率数值
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                 f'{height:.4f}', 
                 ha='center', va='bottom',
                 fontsize=12, fontweight='bold')
    # 添加性能提升标注
    improvement = aug_acc - orig_acc
    plt.text(0.5, max_acc + 0.01, 
             f'Accuracy Improvement: {improvement:.4f} ({improvement*100:.2f}%)', 
             ha='center', fontsize=12, fontweight='bold',
             bbox=dict(facecolor='yellow', alpha=0.3))
    # 添加网格线提高可读性
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    # 添加图例
    plt.legend(['Original Data', 'Augmented Data'], loc='lower right')
    plt.tight_layout()
    plt.savefig('./results/accuracy_comparison.png', dpi=300)
    plt.show()


class KLLoss(nn.Module):
    def __init__(self):
        super(KLLoss, self).__init__()
    def forward(self, pred, label):
        # pred: 2D matrix (batch_size, num_classes)
        # label: 1D vector indicating class number
        T=3
        predict = F.log_softmax(pred/T,dim=1)
        target_data = F.softmax(label/T,dim=1)
        target_data =target_data+10**(-7)
        target = Variable(target_data.data.to(device),requires_grad=False)
        loss=T*T*((target*(target.log()-predict)).sum(1).sum()/target.size()[0])
        return loss

        
class Logger(object):
    def __init__(self, filename='default.log', stream=sys.stdout):
        self.terminal = stream
        self.log = open(filename, 'a')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.terminal.flush()  # 不启动缓冲,实时输出
        self.log.flush()

    def flush(self):
        pass

def logger():
    curr_datetime = datetime.now()
    curr_datetime = curr_datetime.strftime("%Y%m%d%H%M%S")
    path = './log/' + curr_datetime[:8]
    name = curr_datetime[-6:]
    name = name[:2] + 'h' + name[3:4] + 'min' + name[-2:] + 's'
    if os.path.exists(path):
        print('path exsist')
    else:
        os.makedirs(path)
    filename = path + '/' + name + '.log'
    sys.stdout = Logger(filename, sys.stdout)
    sys.stderr = Logger(filename, sys.stderr)
    return

    
