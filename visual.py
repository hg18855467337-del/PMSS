import argparse
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import os
import random
from utils import KLLoss  # 确保utils.py中有KLLoss定义

# 设置随机种子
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

# 获取模型函数（与训练代码一致）
def get_model(model_name, num_classes=10):
    model_dict = {
        'resnet18': torchvision.models.resnet18,
        'resnet50': torchvision.models.resnet50,
        'mobilenet_v2': torchvision.models.mobilenet_v2,
        'vgg16': torchvision.models.vgg16,
        'densenet121': torchvision.models.densenet121
    }
    model = model_dict[model_name](pretrained=True)
    
    # 修改分类器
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
    
    return model

# 特征提取器类
class FeatureExtractor(nn.Module):
    def __init__(self, model, model_name):
        super(FeatureExtractor, self).__init__()
        self.model_name = model_name
        
        # 提取中间层特征
        if 'resnet' in model_name:
            self.features = nn.Sequential(*list(model.children())[:-1])
        elif model_name == 'mobilenet_v2':
            self.features = model.features
        elif model_name == 'vgg16':
            self.features = model.features
        elif model_name == 'densenet121':
            self.features = nn.Sequential(model.features, nn.ReLU(inplace=True))
    
    def forward(self, x):
        return self.features(x)

# TSNE可视化函数
def visualize_tsne(features, labels, class_names, title, save_path):
    # 降维处理
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=300)
    features_2d = tsne.fit_transform(features)
    
    # 创建可视化
    plt.figure(figsize=(10, 8))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], 
                          c=labels, cmap='tab10', alpha=0.6, s=10)
    
    # 添加图例
    plt.legend(handles=scatter.legend_elements()[0], 
               labels=class_names,
               title="Classes",
               loc="best")
    
    plt.title(title)
    plt.xlabel("t-SNE Dimension 1")
    plt.ylabel("t-SNE Dimension 2")
    plt.grid(True)
    plt.tight_layout()
    
    # 保存图像
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"t-SNE visualization saved to {save_path}")

# 主函数
def main():
    parser = argparse.ArgumentParser(description='Feature Visualization')
    parser.add_argument('--model', default='resnet18', type=str, 
                        choices=['resnet18', 'resnet50', 'mobilenet_v2', 'vgg16', 'densenet121'],
                        help='Model architecture')
    parser.add_argument('--model_path', default='./results/best_resnet18.pth', type=str, 
                        help='Path to trained model weights')
    parser.add_argument('--device', default='cuda:0', type=str, 
                        help='Device to use (cpu or cuda:X)')
    parser.add_argument('--batch_size', default=128, type=int, 
                        help='Batch size for feature extraction')
    parser.add_argument('--seed', default=42, type=int, 
                        help='Random seed')
    parser.add_argument('--output_dir', default='./visualizations', type=str, 
                        help='Output directory for visualizations')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(args.seed)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 设置设备
    device = torch.device(args.device if torch.cuda.is_available() and 'cuda' in args.device else 'cpu')
    print(f"Using device: {device}")
    
    # 数据预处理
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[x / 255.0 for x in [129.3, 124.1, 112.4]],
                             std=[x / 255.0 for x in [68.2, 65.4, 70.4]])
    ])
    
    # 加载测试集
    testset = torchvision.datasets.ImageFolder(root='./small_data/test', transform=transform_test)
    testloader = DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    class_names = testset.classes
    
    # 加载模型
    model = get_model(args.model).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    
    # 初始化特征提取器
    feature_extractor = FeatureExtractor(model, args.model).to(device)
    feature_extractor.eval()
    
    # 收集特征和标签
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in testloader:
            images = images.to(device)
            
            # 提取特征
            features = feature_extractor(images)
            
            # 处理不同模型的输出形状
            if 'resnet' in args.model:
                features = features.squeeze()
            elif args.model == 'mobilenet_v2':
                features = torch.mean(features, [2, 3])
            elif args.model == 'vgg16':
                features = features.view(features.size(0), -1)
            elif args.model == 'densenet121':
                features = torch.mean(features, [2, 3])
            
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())
    
    # 合并所有批次的数据
    all_features = np.concatenate(all_features)
    all_labels = np.concatenate(all_labels)
    
    print(f"Extracted features: {all_features.shape}, Labels: {all_labels.shape}")
    
    # 生成可视化
    title = f"t-SNE Visualization - {args.model} Features"
    save_path = os.path.join(args.output_dir, f"tsne_{args.model}.png")
    visualize_tsne(all_features, all_labels, class_names, title, save_path)

if __name__ == '__main__':
    main()