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
from utils import *
import torch.nn.functional as F

parser = argparse.ArgumentParser(description='Quantization finetuning for CIFAR100')
parser.add_argument('--lr', default= '0.01', type=float)
parser.add_argument('--epoch', default='150', type=int)
parser.add_argument('--decay_epoch', default=[50, 100], nargs="*", type=int)
parser.add_argument('--w_decay', default='1e-4', type=float)
parser.add_argument('--cu_num', default='0', type=str)
parser.add_argument('--seed', default='0', type=str)
parser.add_argument('--batch_size', default='32', type=int)

args = parser.parse_args()
def set_seed(seed):
    torch.manual_seed(seed) 
    np.random.seed(seed)  
    random.seed(seed) 
    os.environ['PYTHONHASHSEED'] = str(seed)  
    torch.cuda.manual_seed(seed) 
    torch.cuda.manual_seed_all(seed)  
    torch.backends.cudnn.deterministic = True 
    torch.backends.cudnn.benchmark = False  
set_seed(42)
                        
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

#trainset = torchvision.datasets.CIFAR100(root='./data', train=True, download=True, transform=transform)
trainset = torchvision.datasets.ImageFolder(root='./small_data/train', transform=transform_train)
trainloader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=0)

#testset = torchvision.datasets.CIFAR100(root='./data', train=False, download=True, transform=transform)
testset = torchvision.datasets.ImageFolder(root='./small_data/test', transform=transform_test)
testloader = DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=0)

def project(gen_logits):
    gen_logits = gen_logits.unsqueeze(2).repeat_interleave(2, dim=2)
    mean = torch.mean(gen_logits, dim=1)
    mean = mean.repeat_interleave(gen_logits.shape[1], dim=0).reshape(gen_logits.shape[0], gen_logits.shape[1], gen_logits.shape[2])
    gen_logits = gen_logits - mean
    gen_logits = gen_logits.reshape(gen_logits.shape[0], -1)
    norm = torch.linalg.norm(gen_logits, dim=1, keepdim=True)
    gen_logits = gen_logits / (norm)
    return gen_logits

num_classes = 10
device = torch.device('cuda:0')
epoch_total = args.epoch
decay_epoch = args.decay_epoch
w_decay = args.w_decay
base_lr = args.lr
Fla = torch.nn.Flatten(1,2)

model = models.resnet18(pretrained=True)
num_ftrs_1 = model.fc.in_features
model.fc = nn.Linear(num_ftrs_1, num_classes).to(device)
model.to(device)

optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=w_decay, nesterov=True)
scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=decay_epoch, gamma=0.1)
criterion_CE = nn.CrossEntropyLoss()
criterion_KL = KLLoss().cuda()
    
def train(model,epoch):
    print('\n EPOCH: %d' % epoch)
    model.train()
    train_loss = 0
    correct = 0
    total = 0
    global optimizer
    for batch_idx, (inputs, targets) in enumerate(trainloader):
        inputs, targets = inputs.to(device), targets.to(device)
        output = model(inputs)
        optimizer.zero_grad()
        # output = project(output)
        loss = criterion_CE(output, targets)
        loss.backward()
        optimizer.step()
        ########################################################
        train_loss += loss.item()
        _, predicted = torch.max(output.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum().float().item()
        b_idx = batch_idx
    print('Loss: %.3f | Acc sub-1: %.3f%%|' % (train_loss / (b_idx + 1), 100. * correct / total))
    return train_loss / (b_idx + 1)

def eval(net):
    net.eval()
    val_loss = 0
    correct = 0
    total = 0
    for batch_idx, (inputs, targets) in enumerate(testloader):
        inputs, targets = inputs.to(device), targets.to(device)
        output = model(inputs)
        # output = project(output)
        _, predicted = torch.max(output.data, 1)
        total += targets.size(0)
        correct += predicted.eq(targets.data).cpu().sum().float().item()
        b_idx = batch_idx
    #print(fa)
    print('Acc sub-1: %.3f%% |' , 100. * correct / total)
    return  correct / total
    
if __name__ == '__main__':
    #logger()
    print(args)
    best_acc = 0
    for epoch in range(0, epoch_total):
        ### Train ###
        train_loss = train(model, epoch)
        scheduler.step()
        ### Evaluate FFL  ###
        accuracy  = eval(model)
        if best_acc<accuracy:
            best_acc = accuracy
            # torch.save(model.state_dict(), 'new.pth')
        print('the best model-acc is %.2f %%' % (best_acc*100))

    