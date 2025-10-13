import argparse
import torchvision
from torchvision import models
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torch.optim as optim
from torch.utils.data import DataLoader
import random
import numpy as np
import os
from utils import *
import torch.nn.functional as F
import yaml

# 创建配置解析器
config_parser = argparse.ArgumentParser(description='Training Configuration')
config_parser.add_argument('--config', type=str, default='config.yaml',
                           help='Path to configuration file (default: config.yaml)')
config_args, _ = config_parser.parse_known_args()

# 加载配置文件
if os.path.exists(config_args.config):
    with open(config_args.config, 'r') as f:
        config = yaml.safe_load(f)
else:
    config = {}

# 创建主参数解析器并设置默认值为配置文件中的值
parser = argparse.ArgumentParser(description='Quantization finetuning for CIFAR100')
parser.add_argument('--lr', default=config.get('lr', 0.01), type=float)
parser.add_argument('--epoch', default=config.get('epoch', 150), type=int)
parser.add_argument('--decay_epoch', default=config.get('decay_epoch', [50, 100]), nargs="*", type=int)
parser.add_argument('--w_decay', default=config.get('w_decay', 1e-4), type=float)
parser.add_argument('--cu_num', default=config.get('cu_num', '0'), type=str)
parser.add_argument('--seed', default=config.get('seed', 0), type=int)
parser.add_argument('--batch_size', default=config.get('batch_size', 32), type=int)
parser.add_argument('--model', default=config.get('model', 'resnet50'), type=str, 
                    choices=['resnet18', 'resnet50', 'mobilenet_v2', 'vgg16', 'densenet121'],
                    help='Model architecture to use')
parser.add_argument('--device', default=config.get('device', 'gpu'), type=str, 
                    choices=['cpu', 'gpu'], help='Device to use for training (cpu or gpu)')
# 添加pretrain参数
parser.add_argument('--pretrain', default=config.get('pretrain', True), type=lambda x: (str(x).lower() == 'true'),
                    help='Use pretrained weights (true/false)')

args = parser.parse_args()

# 保存当前配置到YAML文件
def save_config(config, path):
    with open(path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

# 创建配置字典
current_config = {
    'lr': args.lr,
    'epoch': args.epoch,
    'decay_epoch': args.decay_epoch,
    'w_decay': args.w_decay,
    'cu_num': args.cu_num,
    'seed': args.seed,
    'batch_size': args.batch_size,
    'model': args.model,
    'device': args.device,
    'pretrain': args.pretrain  # 添加pretrain配置
}

# 确保配置目录存在
os.makedirs('./configs', exist_ok=True)
save_config(current_config, f'./configs/run_config_{args.model}_pretrain{args.pretrain}_seed{args.seed}.yaml')

def set_seed(seed):
    torch.manual_seed(seed) 
    np.random.seed(seed)  
    random.seed(seed) 
    os.environ['PYTHONHASHSEED'] = str(seed)  
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed) 
        torch.cuda.manual_seed_all(seed)  
    torch.backends.cudnn.deterministic = True 
    torch.backends.cudnn.benchmark = False  
set_seed(args.seed)

# 设备配置
if args.device == 'gpu' and torch.cuda.is_available():
    device = torch.device(f'cuda:{args.cu_num}')
else:
    device = torch.device('cpu')
print(f"Using device: {device}")

transform_train = transforms.Compose([
        transforms.Pad(4),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32),
        transforms.ToTensor(),
        transforms.Normalize(mean=[x / 255.0 for x in [129.3, 124.1, 112.4]],
                                     std=[x / 255.0 for x in [68.2, 65.4, 70.4]])])

transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[x / 255.0 for x in [129.3, 124.1, 112.4]],
                                     std=[x / 255.0 for x in [68.2, 65.4, 70.4]])])

trainset = torchvision.datasets.ImageFolder(root='./small_data/train', transform=transform_train)
trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=2)

testset = torchvision.datasets.ImageFolder(root='./small_data/test', transform=transform_test)
testloader = DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=2)

def project(gen_logits):
    gen_logits = gen_logits.unsqueeze(2).repeat_interleave(2, dim=2)
    mean = torch.mean(gen_logits, dim=1)
    mean = mean.repeat_interleave(gen_logits.shape[1], dim=0).reshape(gen_logits.shape[0], gen_logits.shape[1], gen_logits.shape[2])
    gen_logits = gen_logits - mean
    gen_logits = gen_logits.reshape(gen_logits.shape[0], -1)
    norm = torch.linalg.norm(gen_logits, dim=1, keepdim=True)
    gen_logits = gen_logits / (norm)
    return gen_logits

class FC(nn.Module):
    def __init__(self, out):
        super(FC, self).__init__()
        self.bn0 = nn.BatchNorm1d(10)
        self.relu = nn.ReLU(inplace=True)
        self.fc1 = nn.Linear(10,10)
        self.bn1 = nn.BatchNorm1d(10)  
        self.sig = nn.Sigmoid()
        self.dropout = nn.Dropout(p=0.5)
    def _forward_impl(self, x):
        x = self.bn0(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc1(x)
        x = self.sig(x)+1.5
        return x
    def forward(self, x):
        return self._forward_impl(x)   
    
num_classes = 10
epoch_total = args.epoch
decay_epoch = args.decay_epoch
w_decay = args.w_decay
base_lr = args.lr
Fla = torch.nn.Flatten(1,2)

# 修改get_model函数以支持pretrain参数
def get_model(model_name, pretrain=True):
    model_dict = {
        'resnet18': models.resnet18,
        'resnet50': models.resnet50,
        'mobilenet_v2': models.mobilenet_v2,
        'vgg16': models.vgg16,
        'densenet121': models.densenet121
    }
    if model_name not in model_dict:
        raise ValueError(f"Unsupported model: {model_name}")
    
    # 使用pretrain参数控制是否加载预训练权重
    model = model_dict[model_name](pretrained=pretrain)
    
    # 修改分类器以适应10分类任务
    if 'resnet' in model_name:
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'mobilenet_v2':
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'vgg16':
        num_ftrs = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(num_ftrs, num_classes)
    elif model_name == 'densenet121':
        num_ftrs = model.classifier.in_features
        model.classifier = nn.Linear(num_ftrs, num_classes)
    
    # 如果未使用预训练权重，初始化模型权重
    if not pretrain:
        print("Initializing model weights from scratch...")
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    return model

# 使用pretrain参数创建模型
model = get_model(args.model, args.pretrain).to(device)
print(f"Using model: {args.model}")
print(f"Using {'pretrained' if args.pretrain else 'randomly initialized'} weights")

full = FC(num_classes).to(device) 
optimizer_0 = optim.SGD(full.parameters(), lr=base_lr, momentum=0.9, weight_decay=w_decay, nesterov=True)
scheduler_0 = optim.lr_scheduler.MultiStepLR(optimizer_0, milestones=[30,60,90,120], gamma=0.1)

optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=w_decay, nesterov=True)
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=decay_epoch, gamma=0.1)
criterion_CE = nn.CrossEntropyLoss()
criterion_KL = KLLoss().to(device)
    
def train(model, full, epoch):
    print('\n EPOCH: %d' % epoch)
    model.train()
    full.train()
    train_loss = 0
    correct = 0
    total = 0
    global optimizer
    global optimizer_0
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        output = model(inputs)
        with torch.no_grad():
            target_onehot = F.one_hot(targets, num_classes).float()
            target_proj = project(target_onehot)
        ########################################################
        fa = full(output)
        ########################################################
        optimizer.zero_grad()
        output_proj = project(output * fa)
        loss = (1 - F.cosine_similarity(output_proj, target_proj, dim=1)).mean() 
        loss.backward()
        optimizer.step()
        ########################################################
        train_loss += loss.item()
        _, predicted = torch.max(output_proj[:,0::2].data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum().float().item()
        b_idx = batch_idx
    print('Loss: %.3f | Acc sub-1: %.3f%%|' % (train_loss / (b_idx + 1), 100. * correct / total))
    return train_loss / (b_idx + 1), fa

def eval(model, full):
    model.eval()
    full.eval()
    val_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            output = model(inputs)
            target_onehot = F.one_hot(targets, num_classes).float()
            target_proj = project(target_onehot)
            fa = full(output)
            output_proj = project(output * fa)
            _, predicted = torch.max(output_proj[:,0::2].data, 1)
            total += targets.size(0)
            correct += predicted.eq(targets.data).cpu().sum().float().item()
            b_idx = batch_idx
    acc = 100. * correct / total
    print(f'Test Accuracy: {acc:.3f}%')
    return correct / total
    
if __name__ == '__main__':
    print("="*50)
    print("Training Configuration:")
    for k, v in vars(args).items():
        print(f"{k:>15}: {v}")
    print("="*50)
    
    best_acc = 0
    initial_acc = 0.6950
    for epoch in range(0, epoch_total):
        train_loss, fa = train(model, full, epoch)
        scheduler.step()
        scheduler_0.step()
        accuracy = eval(model, full)
        if best_acc < accuracy:
            best_acc = accuracy
            torch.save({
                'model_state_dict': model.state_dict(),
                'full_state_dict': full.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'config': current_config
            }, f'./results/best_{args.model}_pretrain{args.pretrain}.pth')
        print(f'Current best accuracy: {best_acc*100:.2f}%')
    
    # 保存最终模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'full_state_dict': full.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc,
        'config': current_config
    }, f'./results/final_{args.model}_pretrain{args.pretrain}.pth')
    
    plot_performance_comparison(initial_acc, best_acc)