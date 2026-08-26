import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import KFold
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ========== 关键修改1：导入与 train_LRNet-10-2 完全相同的 resnet50 ==========
from resnet import resnet50   # 确保 resnet.py 与当前文件在同一目录或可访问

"""
CTR-GCN + ResNet50 (DS Fusion Version)
"""

# --- 1. CTR-GCN 模型架构 (保持不变) ---

class CTR_Unit(nn.Module):
    def __init__(self, in_channels, out_channels, adj, alpha=1.0):
        super(CTR_Unit, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.register_buffer('A', adj)
        
        if in_channels != out_channels:
            self.skip_conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.skip_conv = nn.Identity()

        self.conv1 = nn.Conv2d(in_channels, out_channels, 1)
        self.conv2 = nn.Conv2d(in_channels, out_channels, 1)
        
        self.t_conv = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, (3, 1), padding=(1, 0)),
            nn.BatchNorm2d(out_channels)
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        N, C, T, V = x.size()
        x_projected = self.skip_conv(x)
        a1 = self.conv1(x).mean(dim=2)
        a2 = self.conv2(x).mean(dim=2)
        A_dynamic = torch.tanh(a1.unsqueeze(-1) - a2.unsqueeze(-2)) 
        A_all = A_dynamic + self.A.unsqueeze(0).unsqueeze(0)
        z = torch.einsum('nctv, ncvw->nctw', x_projected, A_all)
        out = self.t_conv(z)
        out += x_projected
        return self.relu(out)

class CTR_GCN(nn.Module):
    def __init__(self, num_joints=13, in_channels=2, num_classes=5):
        super(CTR_GCN, self).__init__()
        adj = torch.ones(num_joints, num_joints) / num_joints
        self.register_buffer('adj', adj)
        self.l1 = CTR_Unit(in_channels, 64, adj)
        self.l2 = CTR_Unit(64, 128, adj)
        self.l3 = CTR_Unit(128, 256, adj)
        self.fc = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        N, T, F_dim = x.size()
        V, C = 13, 2
        x = x.view(N, T, V, C).permute(0, 3, 1, 2).contiguous()
        x = self.l1(x)
        x = self.l2(x)
        x = self.l3(x)
        x = F.adaptive_avg_pool2d(x, (1, 1)) 
        x = x.view(N, -1)
        return self.fc(x)

class CTRGCN_ResNet_Combine(nn.Module):
    def __init__(self, num_classes=5):
        super(CTRGCN_ResNet_Combine, self).__init__()
        self.classes = num_classes
        self.sk_branch = CTR_GCN(num_joints=13, in_channels=2)
        self.sk_classifier = nn.Linear(256, num_classes) 
        # ========== 关键修改2：使用与 train_LRNet-10-2 完全相同的 resnet50 ==========
        self.img_branch = resnet50(num_classes=num_classes)   # 直接返回修改好 fc 层的模型
        # 不再需要额外修改 fc，因为 resnet50(num_classes=5) 已包含该操作
        
    def DS_Combin_two(self, alpha1, alpha2):
        alpha = {0: alpha1, 1: alpha2}
        b, S, E, u = {}, {}, {}, {}
        for v in range(2):
            S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
            E[v] = alpha[v] - 1
            b[v] = E[v] / (S[v].expand(E[v].shape))
            u[v] = self.classes / S[v]
        bb = torch.bmm(b[0].view(-1, self.classes, 1), b[1].view(-1, 1, self.classes))
        uv1_expand = u[1].expand(b[0].shape)
        bu = torch.mul(b[0], uv1_expand)
        uv_expand = u[0].expand(b[0].shape)
        ub = torch.mul(b[1], uv_expand)
        C = torch.sum(bb, dim=(1, 2)) - torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)
        b_a = (torch.mul(b[0], b[1]) + bu + ub) / ((1 - C).view(-1, 1).expand(b[0].shape))
        u_a = torch.mul(u[0], u[1]) / ((1 - C).view(-1, 1).expand(u[0].shape))
        S_a = self.classes / u_a
        alpha_a = torch.mul(b_a, S_a.expand(b_a.shape)) + 1
        return alpha_a

    def forward(self, sk, img):
        out_sk = self.sk_classifier(self.sk_branch(sk))
        out_img = self.img_branch(img)
        diric_sk = out_sk + 1
        diric_img = out_img + 1
        alpha_a = self.DS_Combin_two(diric_sk, diric_img)
        return alpha_a - 1

# --- 2. 数据处理类与函数 (与 train_LRNet-10-2 完全一致) ---

class DualDataset(Dataset):
    def __init__(self, skeleton_list, image_paths, labels, transform=None):
        self.skeleton_data = skeleton_list
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    def __len__(self):
        return len(self.skeleton_data)
    def __getitem__(self, idx):
        skeleton_features = torch.tensor(self.skeleton_data[idx], dtype=torch.float32)
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform: image = self.transform(image)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return skeleton_features, image, label

def get_max_rows(csv_roots):
    categories = ['common', 'tool', 'describe', 'instruct', 'others']
    max_rows = 0
    for csv_root in csv_roots:
        for category in categories:
            cat_dir = os.path.join(csv_root, category)
            if not os.path.exists(cat_dir): continue
            for f in os.listdir(cat_dir):
                if f.endswith('.csv'):
                    df = pd.read_csv(os.path.join(cat_dir, f))
                    max_rows = max(max_rows, df.shape[0])
    return max_rows

def get_full_data(csv_roots, image_roots, max_rows):
    categories = ['common', 'tool', 'describe', 'instruct', 'others']
    all_skeletons = []
    all_image_paths = []
    all_labels = []
    category_counts = {cat: 0 for cat in categories}

    for csv_root, img_root in zip(csv_roots, image_roots):
        for category in categories:
            cat_csv_dir = os.path.join(csv_root, category)
            cat_img_dir = os.path.join(img_root, category)
            if not os.path.exists(cat_csv_dir) or not os.path.exists(cat_img_dir):
                continue

            # 获取 CSV 和图像文件字典
            csv_files = [f for f in os.listdir(cat_csv_dir) if f.endswith('.csv')]
            csv_dict = {os.path.splitext(f)[0]: os.path.join(cat_csv_dir, f) for f in csv_files}
            
            img_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
            img_files = [f for f in os.listdir(cat_img_dir) if f.lower().endswith(img_extensions)]
            img_dict = {os.path.splitext(f)[0]: os.path.join(cat_img_dir, f) for f in img_files}

            common_bases = set(csv_dict.keys()) & set(img_dict.keys())
            for base in sorted(common_bases):
                csv_path = csv_dict[base]
                img_path = img_dict[base]

                # ========== 关键修改3：完全复制 train_LRNet-10-2 中的数据处理（包括无效的 ffill） ==========
                df = pd.read_csv(csv_path)
                # 前向填充 （注意：原代码中这一行没有赋值，实际无效，但保持完全一致）
                df.ffill().fillna(0)

                features = df.iloc[:, 2:].values
                
                # 检查并处理 Inf
                features = np.where(np.isinf(features), 0, features)
                if np.isnan(features).any():
                    print(f"警告：文件 {csv_path} 在填充后仍有 NaN，将强制设为 0")
                    features = np.nan_to_num(features)
                
                # 归一化
                max_vals = np.max(features, axis=0)
                max_vals = np.nan_to_num(max_vals)
                max_vals[max_vals == 0] = 1e-6
                norm_features = features / max_vals
                
                # Padding 到统一长度
                num_rows = norm_features.shape[0]
                if num_rows < max_rows:
                    padding = np.zeros((max_rows - num_rows, norm_features.shape[1]))
                    features_padded = np.vstack([norm_features, padding])
                else:
                    features_padded = norm_features[:max_rows, :]
                
                all_skeletons.append(features_padded)
                all_image_paths.append(img_path)
                all_labels.append(categories.index(category))
                category_counts[category] += 1

    return all_skeletons, all_image_paths, all_labels, category_counts

# --- 3. 验证函数 (与 train_LRNet-10-2 完全一致) ---

def validate(model, loader, device, criterion):
    model.eval()
    val_loss = 0.0
    all_labels, all_predictions = [], []
    with torch.no_grad():
        for sk, img, labels in loader:
            sk, img, labels = sk.to(device), img.to(device), labels.to(device)
            outputs = model(sk, img)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
    avg_loss = val_loss / len(loader)
    acc = 100 * accuracy_score(all_labels, all_predictions)
    f1 = f1_score(all_labels, all_predictions, average='weighted')
    pre = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
    rec = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
    return avg_loss, acc, f1, pre, rec, all_labels, all_predictions

# --- 4. 主训练逻辑 (与 train_LRNet-10-2 完全一致的数据源选择) ---

def main():
    plt.rcParams['ytick.labelsize'] = 15
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ========== 关键修改4：数据源路径与 train_LRNet-10-2 实际使用的完全一致 ==========
    # 注意：train_LRNet-10-2 中只使用了第二个数据源（123-2-0411-2），这里同样只使用该数据源

    csv_roots = [r"E:\fyx\MTPN\datasets\skeleton", r"E:\fyx\MTPN\add_datasets\skeleton"]
    img_roots = [r"E:\fyx\MTPN\datasets\image", r"E:\fyx\MTPN\add_datasets\image"]

    categories = ['common', 'tool', 'describe', 'instruct', 'others']

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    max_rows = get_max_rows(csv_roots)
    skeletons, img_paths, labels, category_counts = get_full_data(csv_roots, img_roots, max_rows)
    skeletons, img_paths, labels = np.array(skeletons), np.array(img_paths), np.array(labels)

    print("\n=== 数据集样本统计 ===")
    for cat in categories: print(f"{cat}: {category_counts[cat]} 对有效文件")
    print(f"总计: {len(skeletons)} 个样本\n=====================\n")

    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    history_acc, history_pre, history_rec, history_f1 = [], [], [], []
    total_cm = np.zeros((len(categories), len(categories)))

    for fold, (train_ids, val_ids) in enumerate(kfold.split(skeletons)):
        print(f'\n--- CTR-GCN FOLD {fold + 1} / 10 ---')
        train_loader = DataLoader(DualDataset(skeletons[train_ids], img_paths[train_ids], labels[train_ids], train_transform), batch_size=32, shuffle=True)
        val_loader = DataLoader(DualDataset(skeletons[val_ids], img_paths[val_ids], labels[val_ids], val_transform), batch_size=32, shuffle=False)

        model = CTRGCN_ResNet_Combine(num_classes=5).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0001)

        best_fold_acc = 0.0
        best_fold_metrics = (0, 0, 0)
        best_true_labels, best_pred_labels = [], []
        epochs = 50

        for epoch in range(epochs):
            model.train()
            for sk_in, img_in, lbl in train_loader:
                sk_in, img_in, lbl = sk_in.to(device), img_in.to(device), lbl.to(device)
                optimizer.zero_grad()
                outputs = model(sk_in, img_in)
                loss = criterion(outputs, lbl)
                loss.backward()
                optimizer.step()

            v_loss, v_acc, v_f1, v_pre, v_rec, v_true, v_pred = validate(model, val_loader, device, criterion)
            print(f"Epoch {epoch+1}/{epochs} - Val Loss: {v_loss:.4f}, Acc: {v_acc:.2f}%, F1: {v_f1:.4f}")
            
            if v_acc > best_fold_acc:
                best_fold_acc, best_fold_metrics = v_acc, (v_pre, v_rec, v_f1)
                best_true_labels, best_pred_labels = v_true, v_pred
                save_path = f"C:/Users/Administrator/Desktop/model/ctrgcn/best_ctrgcn_res_fold_{fold+1}.pth"
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(model.state_dict(), save_path)

        history_acc.append(best_fold_acc)
        history_pre.append(best_fold_metrics[0])
        history_rec.append(best_fold_metrics[1])
        history_f1.append(best_fold_metrics[2])

        # 混淆矩阵
        cm_raw = confusion_matrix(best_true_labels, best_pred_labels, labels=range(len(categories)))
        total_cm += cm_raw
        cm_normalized = np.nan_to_num(cm_raw.astype('float') / cm_raw.sum(axis=1)[:, np.newaxis])

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', xticklabels=categories, yticklabels=categories, annot_kws={'size': 18})
        plt.title(f'CTR-GCN Fold {fold+1}', fontsize=16)
        plt.ylabel('True Label', fontsize=15)
        plt.xlabel('Predicted Label', fontsize=15)
        plt.savefig(f"C:/Users/Administrator/Desktop/ctrgcn_{fold+1}.jpg")
        plt.close()

    # 最终汇总
    final_avg_cm = np.nan_to_num(total_cm.astype('float') / total_cm.sum(axis=1)[:, np.newaxis])
    plt.figure(figsize=(8, 6))
    sns.heatmap(final_avg_cm, annot=True, fmt='.2f', cmap='Blues', xticklabels=categories, yticklabels=categories, annot_kws={'size': 18})
    plt.title('Overall CTR-GCN Average Confusion Matrix', fontsize=16)
    plt.savefig(f"C:/Users/Administrator/Desktop/Overall_CTRGCN_CM.jpg")
    plt.show()

    print("\n" + "="*50)
    print("Final 10-Fold Results (CTR-GCN):")
    print(f"ACC (%) (Mean ± Std):  {np.mean(history_acc):.2f}% ± {np.std(history_acc):.2f}")
    print(f"Precision: {np.mean(history_pre):.4f} | Recall: {np.mean(history_rec):.4f} | F1: {np.mean(history_f1):.4f}")
    print("="*50)

if __name__ == "__main__":
    main()