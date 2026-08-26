import os
import torch
import torch.nn as nn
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

# 导入你的模型定义
from LRnet import LRnet
from LRnet_DScombine import LRnet_DScombine
from resnet import resnet50
from lstmbody import BodyLSTM

# --- 1. 数据集类（不变）---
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

# --- 2. 修改后的数据加载辅助函数（增加类别计数）---
def get_max_rows(csv_roots):
    """
    从多个 skeleton CSV 根目录中找出所有 CSV 文件的最大行数。
    csv_roots: list of str, 每个元素是一个 skeleton CSV 的根目录（直接包含类别子文件夹）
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
                # 前向填充
                df.ffill().fillna(0)

                # 提取坐标列（从第3列开始，索引2）
                features = df.iloc[:, 2:].values
                
                # ---------- 2. 检查并处理 Inf ----------
                # 将 Inf 替换为 0 或一个大的数值（这里替换为 0）
                features = np.where(np.isinf(features), 0, features)
                # 再次确保无 NaN（fillna 已经处理，但以防万一）
                if np.isnan(features).any():
                    print(f"警告：文件 {csv_path} 在填充后仍有 NaN，将强制设为 0")
                    features = np.nan_to_num(features)
                
                # ---------- 3. 归一化（安全处理零列和 NaN 最大值） ----------
                max_vals = np.max(features, axis=0)
                # 如果某列最大值仍然是 NaN（理论上不会，但防御）
                max_vals = np.nan_to_num(max_vals)
                # 处理全零列，避免除零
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

# --- 3. 验证函数（不变）---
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

# --- 4. 主训练逻辑（支持多数据源，无 train/val 目录）---
def main():
    plt.rcParams['ytick.labelsize'] = 15
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ========== 定义多个数据源（每个根目录下直接是五个类别文件夹） ==========
    # 第一个数据源
    skeledata_dir1 = r"E:\fyx\MTPN\datasets2\skeleton"  # 注意：原路径名仍叫 train，但实际内部无 train/val 子目录
    image_root1 = r"E:\fyx\MTPN\datasets2\image"
    # 第二个数据源
    skeledata_dir2 = r"E:\fyx\MTPN\123-2-0411-2\skeleton"
    image_root2 = r"E:\fyx\MTPN\123-2-0411-2\image"

    csv_roots = [skeledata_dir1, skeledata_dir2]
    img_roots = [image_root1, image_root2]

    # csv_roots = [skeledata_dir1]
    # img_roots = [image_root1]

    # csv_roots = [skeledata_dir2]
    # img_roots = [image_root2]

    # 预训练权重路径
    lstm_weight_path = r"E:\fyx\MTPN\pretrained_models/best_model_lstm.pth"
    resnet_weight_path = r"E:\fyx\MTPN\pretrained_models/resNet50_body_recognition.pth"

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

    # 计算所有数据源中 skeleton 的最大行数
    max_rows = get_max_rows(csv_roots)
    # 加载并合并所有数据，同时获取每个类别的样本计数
    skeletons, img_paths, labels, category_counts = get_full_data(csv_roots, img_roots, max_rows)
    skeletons, img_paths, labels = np.array(skeletons), np.array(img_paths), np.array(labels)

    # 打印每个类别检测到的有效文件对数
    print("\n=== 数据集样本统计 ===")
    for cat in categories:
        print(f"{cat}: {category_counts[cat]} 对有效文件")
    print(f"总计: {len(skeletons)} 个样本")
    print("=====================\n")

    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    history_acc, history_pre, history_rec, history_f1 = [], [], [], []

    total_cm = np.zeros((len(categories), len(categories)))

    for fold, (train_ids, val_ids) in enumerate(kfold.split(skeletons)):
        print(f'\n--- FOLD {fold + 1} / 10 ---')
        train_sub_ds = DualDataset(skeletons[train_ids], img_paths[train_ids], labels[train_ids], transform=train_transform)
        val_sub_ds = DualDataset(skeletons[val_ids], img_paths[val_ids], labels[val_ids], transform=val_transform)
        train_loader = DataLoader(train_sub_ds, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_sub_ds, batch_size=32, shuffle=False)

        # 模型初始化
        lstm_model = BodyLSTM(input_size=26, hidden_size=128, num_layers=3, dropout=0.5, num_classes=5)
        lstm_model.load_state_dict(torch.load(lstm_weight_path, map_location='cpu'))
        resnet_model = resnet50(num_classes=5)
        resnet_model.load_state_dict(torch.load(resnet_weight_path, map_location='cpu'))
        model = LRnet_DScombine(lstm_model, resnet_model, num_classes=5).to(device)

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
            
            print(f"Epoch {epoch+1}/{epochs} - Val Loss: {v_loss:.4f}, Acc: {v_acc:.2f}%, F1: {v_f1:.4f}, Prec: {v_pre:.4f}, Rec: {v_rec:.4f}")
            
            if v_acc > best_fold_acc:
                best_fold_acc = v_acc
                best_fold_metrics = (v_pre, v_rec, v_f1)
                best_true_labels, best_pred_labels = v_true, v_pred
                save_path = f"C:/Users/Administrator/Desktop/model/LRNet-0203/LRNet_best_model_fold_{fold+1}.pth"
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                torch.save(model.state_dict(), save_path)

        print(f"Fold {fold+1}: Best Accuracy: {best_fold_acc:.2f}%")
        history_acc.append(best_fold_acc)
        history_pre.append(best_fold_metrics[0])
        history_rec.append(best_fold_metrics[1])
        history_f1.append(best_fold_metrics[2])

        # 混淆矩阵处理
        cm_raw = confusion_matrix(best_true_labels, best_pred_labels, labels=range(len(categories)))
        total_cm += cm_raw

        cm_normalized = cm_raw.astype('float') / cm_raw.sum(axis=1)[:, np.newaxis]
        cm_normalized = np.nan_to_num(cm_normalized)

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', xticklabels=categories, yticklabels=categories, annot_kws={'size': 18})
        plt.title(f'Normalized Confusion Matrix - Fold {fold+1}', fontsize=16)
        plt.ylabel('True Label', fontsize=15)
        plt.xlabel('Predicted Label', fontsize=15)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.savefig(f"C:/Users/Administrator/Desktop/{fold+1}.jpg")
        plt.close()

    # 最终汇总
    final_avg_cm = total_cm.astype('float') / total_cm.sum(axis=1)[:, np.newaxis]
    final_avg_cm = np.nan_to_num(final_avg_cm)

    plt.figure(figsize=(8, 6))
    sns.heatmap(final_avg_cm, annot=True, fmt='.2f', cmap='Blues', xticklabels=categories, yticklabels=categories, annot_kws={'size': 18})
    plt.title('Overall Average Normalized Confusion Matrix (10 Folds)', fontsize=16)
    plt.ylabel('True Label', fontsize=15)
    plt.xlabel('Predicted Label', fontsize=15)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.savefig(f"C:/Users/Administrator/Desktop/Overall Average Normalized Confusion Matrix (10 Folds).jpg")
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