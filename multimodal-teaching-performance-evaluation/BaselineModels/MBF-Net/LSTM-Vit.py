import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import KFold
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

"""
LSTM + Vision Transformer (ViT) (DS Fusion Version)
训练逻辑完全对齐 train_LRNet-10-2.py（LSTM 架构 + 数据处理）
"""

# ==================== 1. 模型架构定义 ====================

class SkeletonLSTM(nn.Module):
    """与 train_LRNet-10-2 中的 BodyLSTM 架构完全一致"""
    def __init__(self, input_size=26, hidden_size=128, num_layers=3, dropout=0.5, num_classes=5):
        super(SkeletonLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)          # (batch, seq_len, hidden)
        pooled = lstm_out.mean(dim=1)       # (batch, hidden)
        logits = self.fc(pooled)            # (batch, num_classes)
        return logits


class DualLSTMViTModel(nn.Module):
    def __init__(self, num_classes=5):
        super(DualLSTMViTModel, self).__init__()
        self.classes = num_classes
        # LSTM 分支（直接输出 logits）
        self.sk_model = SkeletonLSTM(input_size=26, hidden_size=128, num_layers=3, dropout=0.5, num_classes=num_classes)
        # ViT 分支
        self.img_model = models.vit_b_16(weights=None)
        img_feature_dim = self.img_model.heads.head.in_features
        self.img_model.heads = nn.Linear(img_feature_dim, num_classes)

    def DS_Combin_two(self, alpha1, alpha2):
        """Dempster-Shafer 融合，输入为 Dirichlet 参数 alpha（>0）"""
        alpha = {0: alpha1, 1: alpha2}
        b, S, u = {}, {}, {}
        for v in range(2):
            S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
            b[v] = (alpha[v] - 1) / (S[v].expand(alpha[v].shape))
            u[v] = self.classes / S[v]
        bb = torch.bmm(b[0].view(-1, self.classes, 1), b[1].view(-1, 1, self.classes))
        bu = torch.mul(b[0], u[1].expand(b[0].shape))
        ub = torch.mul(b[1], u[0].expand(b[0].shape))
        C = torch.sum(bb, dim=(1, 2)) - torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)
        b_a = (torch.mul(b[0], b[1]) + bu + ub) / ((1 - C).view(-1, 1).expand(b[0].shape))
        u_a = torch.mul(u[0], u[1]) / ((1 - C).view(-1, 1).expand(u[0].shape))
        alpha_a = torch.mul(b_a, (self.classes / u_a).expand(b_a.shape)) + 1
        return alpha_a

    def forward(self, sk, img):
        sk_logits = self.sk_model(sk)          # (batch, num_classes)
        img_logits = self.img_model(img)       # (batch, num_classes)
        diric_sk = sk_logits + 1
        diric_img = img_logits + 1
        return self.DS_Combin_two(diric_sk, diric_img) - 1   # 返回融合后的 logits


# ==================== 2. 数据处理逻辑（完全对齐 train_LRNet-10-2） ====================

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
        if self.transform:
            image = self.transform(image)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return skeleton_features, image, label


def get_max_rows(csv_roots):
    """
    从多个 skeleton CSV 根目录中找出所有 CSV 文件的最大行数。
    """
    categories = ['common', 'tool', 'describe', 'instruct', 'others']
    max_rows = 0
    for csv_root in csv_roots:
        for category in categories:
            cat_dir = os.path.join(csv_root, category)
            if not os.path.exists(cat_dir):
                continue
            for f in os.listdir(cat_dir):
                if f.endswith('.csv'):
                    df = pd.read_csv(os.path.join(cat_dir, f))
                    max_rows = max(max_rows, df.shape[0])
    return max_rows


def get_full_data(csv_roots, image_roots, max_rows):
    """
    从多个 skeleton 根目录和对应的图像根目录中加载所有样本，
    并统一 padding 到 max_rows。完全对齐 train_LRNet-10-2 的处理细节。
    """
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

            csv_files = [f for f in os.listdir(cat_csv_dir) if f.endswith('.csv')]
            csv_dict = {os.path.splitext(f)[0]: os.path.join(cat_csv_dir, f) for f in csv_files}

            img_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
            img_files = [f for f in os.listdir(cat_img_dir) if f.lower().endswith(img_extensions)]
            img_dict = {os.path.splitext(f)[0]: os.path.join(cat_img_dir, f) for f in img_files}

            common_bases = set(csv_dict.keys()) & set(img_dict.keys())
            for base in sorted(common_bases):
                csv_path = csv_dict[base]
                img_path = img_dict[base]

                # ---------- 1. 读取 CSV 并处理缺失值 ----------
                df = pd.read_csv(csv_path)
                # 前向填充 + 剩余 NaN 填 0
                df = df.ffill().fillna(0)

                # 提取坐标列（从第3列开始，索引2）
                features = df.iloc[:, 2:].values

                # ---------- 2. 检查并处理 Inf ----------
                features = np.where(np.isinf(features), 0, features)
                if np.isnan(features).any():
                    features = np.nan_to_num(features)

                # ---------- 3. 归一化（安全处理零列） ----------
                max_vals = np.max(features, axis=0)
                max_vals = np.nan_to_num(max_vals)
                max_vals[max_vals == 0] = 1e-6
                norm_features = features / max_vals

                # ---------- 4. Padding 到统一长度 ----------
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


# ==================== 3. 验证函数 ====================

def validate(model, loader, device, criterion):
    model.eval()
    val_loss = 0.0
    all_labels = []
    all_predictions = []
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


# ==================== 4. 主训练逻辑 ====================

def main():
    plt.rcParams['ytick.labelsize'] = 15
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ========== 数据源路径（可自行修改） ==========
    skeledata_dir1 = r"E:\fyx\MTPN\datasets\skeleton"  # 注意：原路径名仍叫 train，但实际内部无 train/val 子目录
    image_root1 = r"E:\fyx\MTPN\datasets\image"
    # 第二个数据源
    skeledata_dir2 = r"E:\fyx\MTPN\add_datasets\skeleton"
    image_root2 = r"E:\fyx\MTPN\add_datasets\image"

    csv_roots = [skeledata_dir1, skeledata_dir2]
    img_roots = [image_root1, image_root2]

    categories = ['common', 'tool', 'describe', 'instruct', 'others']

    # 训练/验证数据增强（完全对齐 train_LRNet-10-2）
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

    # 加载并处理所有数据
    max_rows = get_max_rows(csv_roots)
    skeletons, img_paths, labels, category_counts = get_full_data(csv_roots, img_roots, max_rows)
    skeletons, img_paths, labels = np.array(skeletons), np.array(img_paths), np.array(labels)

    print("\n=== 数据集样本统计 ===")
    for cat in categories:
        print(f"{cat}: {category_counts[cat]} 对有效文件")
    print(f"总计: {len(skeletons)} 个样本")
    print("=====================\n")

    # 10 折交叉验证
    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    history_acc, history_pre, history_rec, history_f1 = [], [], [], []
    total_cm = np.zeros((len(categories), len(categories)))

    for fold, (train_ids, val_ids) in enumerate(kfold.split(skeletons)):
        print(f'\n--- ViT-LSTM Fold {fold + 1} / 10 ---')

        # 训练集使用 train_transform，验证集使用 val_transform
        train_dataset = DualDataset(skeletons[train_ids], img_paths[train_ids], labels[train_ids], transform=train_transform)
        val_dataset = DualDataset(skeletons[val_ids], img_paths[val_ids], labels[val_ids], transform=val_transform)

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        model = DualLSTMViTModel(num_classes=5).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0001)   # 对齐优化器

        best_fold_acc = 0.0
        best_fold_metrics = (0, 0, 0)
        best_true_labels, best_pred_labels = [], []
        epochs = 50

        for epoch in range(epochs):
            model.train()
            for sk, img, lbl in train_loader:
                sk, img, lbl = sk.to(device), img.to(device), lbl.to(device)
                optimizer.zero_grad()
                outputs = model(sk, img)
                loss = criterion(outputs, lbl)
                loss.backward()
                optimizer.step()

            v_loss, v_acc, v_f1, v_pre, v_rec, v_true, v_pred = validate(model, val_loader, device, criterion)
            print(f"Epoch {epoch+1}/{epochs} - Val Loss: {v_loss:.4f}, Acc: {v_acc:.2f}%, F1: {v_f1:.4f}, Prec: {v_pre:.4f}, Rec: {v_rec:.4f}")

            if v_acc > best_fold_acc:
                best_fold_acc = v_acc
                best_fold_metrics = (v_pre, v_rec, v_f1)
                best_true_labels, best_pred_labels = v_true, v_pred
                save_path = f"C:/Users/Administrator/Desktop/model/vit_lstm/best_fold_{fold+1}.pth"
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(model.state_dict(), save_path)

        print(f"Fold {fold+1}: Best Accuracy: {best_fold_acc:.2f}%")
        history_acc.append(best_fold_acc)
        history_pre.append(best_fold_metrics[0])
        history_rec.append(best_fold_metrics[1])
        history_f1.append(best_fold_metrics[2])

        # 混淆矩阵
        cm_raw = confusion_matrix(best_true_labels, best_pred_labels, labels=range(len(categories)))
        total_cm += cm_raw
        cm_normalized = cm_raw.astype('float') / cm_raw.sum(axis=1)[:, np.newaxis]
        cm_normalized = np.nan_to_num(cm_normalized)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                    xticklabels=categories, yticklabels=categories, annot_kws={'size': 18})
        plt.title(f'Normalized Confusion Matrix - Fold {fold+1}', fontsize=16)
        plt.ylabel('True Label', fontsize=15)
        plt.xlabel('Predicted Label', fontsize=15)
        plt.savefig(f"C:/Users/Administrator/Desktop/vl_{fold+1}.jpg")
        plt.close()

    # 总体平均混淆矩阵
    final_avg_cm = total_cm.astype('float') / total_cm.sum(axis=1)[:, np.newaxis]
    final_avg_cm = np.nan_to_num(final_avg_cm)

    plt.figure(figsize=(8, 6))
    sns.heatmap(final_avg_cm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=categories, yticklabels=categories, annot_kws={'size': 18})
    plt.title('Overall ViT-LSTM Average Confusion Matrix (10 Folds)', fontsize=16)
    plt.ylabel('True Label', fontsize=15)
    plt.xlabel('Predicted Label', fontsize=15)
    plt.savefig("C:/Users/Administrator/Desktop/Overall_ViTLSTM_CM.jpg")
    plt.show()

    print("\n" + "="*50)
    print("Final 10-Fold Cross-Validation Results:")
    print(f"ACC (%) (Mean ± Std):  {np.mean(history_acc):.2f}% ± {np.std(history_acc):.2f}")
    print(f"Precision (Mean ± Std): {np.mean(history_pre):.4f} ± {np.std(history_pre):.4f}")
    print(f"Recall (Mean ± Std):    {np.mean(history_rec):.4f} ± {np.std(history_rec):.4f}")
    print(f"F1-Score (Mean ± Std):  {np.mean(history_f1):.4f} ± {np.std(history_f1):.4f}")
    print("="*50)


if __name__ == "__main__":
    main()