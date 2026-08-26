import os
import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import f1_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import KFold
from multimodel import DSEmotionNet
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns

# ================= 数据处理部分（支持多数据源，无 train/valid/test 划分） =================

# 预期特征维度
EXPECTED_FACE_FEAT_DIM = 709   # face 特征列数 (5:714)
EXPECTED_AUDIO_FEAT_DIM = 88   # audio 特征列数 (从第2列开始，共89列时得88)

def process_files(sample_list, max_rows):
    """
    根据给定的样本列表和最大行数，对 face 和 audio 特征进行 padding。
    返回处理后的 (face_features, audio_features, label) 列表。
    会跳过特征维度不符合预期的样本，并打印异常文件路径。
    """
    data = []
    for face_df, audio_df, label, face_path, audio_path in sample_list:
        # 检查 face 列数是否足够（至少需要714列才能取 5:714）
        if face_df.shape[1] < 714:
            print(f"警告：跳过样本 {face_path}，face 列数不足 ({face_df.shape[1]} < 714)")
            continue
        # 检查 audio 列数是否足够（至少需要2列才能取 [1:]）
        if audio_df.shape[1] < 2:
            print(f"警告：跳过样本 {audio_path}，audio 列数不足 ({audio_df.shape[1]} < 2)")
            continue
        
        face_padding_rows = max_rows - face_df.shape[0]
        audio_padding_rows = max_rows - audio_df.shape[0]

        if face_padding_rows > 0:
            face_padding = np.zeros((face_padding_rows, face_df.shape[1]))
            face_df_padded = pd.concat([face_df, pd.DataFrame(face_padding, columns=face_df.columns)], ignore_index=True)
        else:
            face_df_padded = face_df

        if audio_padding_rows > 0:
            audio_padding = np.zeros((audio_padding_rows, audio_df.shape[1]))
            audio_df_padded = pd.concat([audio_df, pd.DataFrame(audio_padding, columns=audio_df.columns)], ignore_index=True)
        else:
            audio_df_padded = audio_df

        # 提取特征
        face_features = face_df_padded.iloc[:, 5:714].values
        audio_features = audio_df_padded.iloc[:, 1:].values
        
        # 再次检查特征维度
        if face_features.shape[1] != EXPECTED_FACE_FEAT_DIM:
            print(f"警告：跳过样本 {face_path}，face 特征维度异常 {face_features.shape[1]} (预期 {EXPECTED_FACE_FEAT_DIM})")
            continue
        if audio_features.shape[1] != EXPECTED_AUDIO_FEAT_DIM:
            print(f"警告：跳过样本 {audio_path}，audio 特征维度异常 {audio_features.shape[1]} (预期 {EXPECTED_AUDIO_FEAT_DIM})")
            continue
        
        data.append((face_features, audio_features, label))
    
    return data

def load_all_samples(data_roots):
    """
    从多个数据源根目录中加载所有 face 和 audio 样本（不区分 train/valid/test）。
    每个数据源根目录下应有：
        face/Positive/, face/Not_positive/  以及 audio/Positive/, audio/Not_positive/
    返回样本列表，每个元素为 (face_df, audio_df, label, face_path, audio_path)
    """
    categories = ['Positive', 'Not_positive']
    all_samples = []
    
    for root in data_roots:
        print(f"正在加载数据源: {root}")
        for category in categories:
            face_dir = os.path.join(root, 'face', category)
            audio_dir = os.path.join(root, 'audio', category)
            
            if not os.path.exists(face_dir) or not os.path.exists(audio_dir):
                print(f"警告：路径不存在，跳过 {face_dir} 或 {audio_dir}")
                continue
            
            face_csv_files = [f for f in os.listdir(face_dir) if f.endswith('.csv')]
            audio_csv_set = set(os.listdir(audio_dir))
            
            for face_file in face_csv_files:
                if face_file not in audio_csv_set:
                    print(f"警告：{face_file} 在 audio 目录中不存在，跳过")
                    continue
                
                face_path = os.path.join(face_dir, face_file)
                audio_path = os.path.join(audio_dir, face_file)
                
                face_df = pd.read_csv(face_path)
                audio_df = pd.read_csv(audio_path)
                label = 1 if category == 'Positive' else 0
                
                all_samples.append((face_df, audio_df, label, face_path, audio_path))
    
    if not all_samples:
        raise ValueError("未从任何数据源中读取到有效样本，请检查路径和文件结构。")
    
    print(f"共加载 {len(all_samples)} 个原始样本")
    return all_samples

def prepare_data_for_cv(data_roots):
    """
    从多个数据源加载所有样本，计算全局最大序列长度，并进行 padding。
    返回可直接用于 Dataset 的特征列表（face_feat, audio_feat, label）
    """
    all_samples = load_all_samples(data_roots)
    
    # 计算全局最大行数（取 face 和 audio 中的较大者）
    max_rows = 0
    for face_df, audio_df, _, _, _ in all_samples:
        num_rows = max(face_df.shape[0], audio_df.shape[0])
        if num_rows > max_rows:
            max_rows = num_rows
    print(f"全局最大序列长度: {max_rows}")
    
    # Padding 处理（内部已包含维度过滤和异常打印）
    processed_data = process_files(all_samples, max_rows)
    print(f"经过维度过滤后，有效样本数: {len(processed_data)}")
    return processed_data


class MultiModalEmotionDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        face_features, audio_features, label = self.data[idx]
        return torch.tensor(face_features, dtype=torch.float32), torch.tensor(audio_features, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


# ================= 训练与验证函数（修改验证函数，返回更多指标） =================

def validate(model, val_loader, device, criterion):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for face_inputs, audio_inputs, labels in val_loader:
            face_inputs, audio_inputs, labels = face_inputs.to(device), audio_inputs.to(device), labels.to(device)
            outputs = model(face_inputs, audio_inputs)
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    val_loss /= len(val_loader)
    val_accuracy = 100 * correct / total
    # 计算加权平均的 Precision, Recall, F1
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_predictions, average='weighted', zero_division=0
    )
    return val_loss, val_accuracy, f1, precision, recall, all_labels, all_predictions


def train_one_fold(model, train_loader, val_loader, device, save_path, fold_idx, epochs=10):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    
    min_val_loss = float('inf')
    best_val_acc = 0.0
    best_f1 = 0.0
    best_precision = 0.0
    best_recall = 0.0
    best_true_labels = []
    best_pred_labels = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for face_inputs, audio_inputs, labels in train_loader:
            face_inputs, audio_inputs, labels = face_inputs.to(device), audio_inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(face_inputs, audio_inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_accuracy = 100 * correct / total
        
        # 验证并获取各项指标
        val_loss, val_accuracy, val_f1, val_precision, val_recall, true_labels, pred_labels = validate(
            model, val_loader, device, criterion
        )

        # 打印每个 epoch 的指标
        print(f'Epoch {epoch+1}/{epochs} - Train Acc: {train_accuracy:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.2f}% | F1: {val_f1:.4f} | Precision: {val_precision:.4f} | Recall: {val_recall:.4f}')

        # 保存验证损失最低的模型（可根据需要改为保存 F1 最高的模型）
        if val_loss < min_val_loss:
            min_val_loss = val_loss
            best_val_acc = val_accuracy
            best_f1 = val_f1
            best_precision = val_precision
            best_recall = val_recall
            best_true_labels = true_labels
            best_pred_labels = pred_labels
            
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model.state_dict(), save_path)

    print(f'Fold {fold_idx} Finished. Best Validation -> Acc: {best_val_acc:.2f}%, F1: {best_f1:.4f}, Precision: {best_precision:.4f}, Recall: {best_recall:.4f}')
    return best_val_acc, best_f1, best_precision, best_recall, best_true_labels, best_pred_labels


# ================= 主程序：支持多数据源的 10 折交叉验证（无独立测试集） =================

if __name__ == "__main__":
    # ---------- 定义多个数据源路径 ----------
    # 每个数据源根目录下应有 face/Positive/, face/Not_positive/, audio/Positive/, audio/Not_positive/
    data_root1 = r"E:\fyx\MTPN\datasets"     # 第一个数据源
    data_root2 = r"E:\fyx\MTPN\add_datasets"  # 第二个数据源
    # 可以继续添加更多路径
    data_roots = [data_root1, data_root2]      # 多个数据源列表

    
    weight_dir = r'C:\Users\Administrator\Desktop'          # 模型保存目录
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载并合并所有数据源的数据（无 train/valid/test 划分）
    processed_data = prepare_data_for_cv(data_roots)
    full_dataset = MultiModalEmotionDataset(processed_data)
    
    k_folds = 10
    kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    
    categories = ['Not_positive', 'Positive']  # 类别标签：0=Not_positive, 1=Positive
    
    fold_results = []  # 存储每一折的最佳指标（字典）
    fold_true_labels_list = []  # 存储每一折的真实标签
    fold_pred_labels_list = []  # 存储每一折的预测标签

    print(f'--------------------------------')
    print(f'Starting {k_folds}-Fold Cross-Validation')
    print(f'Total samples: {len(full_dataset)}')
    print(f'--------------------------------')

    for fold, (train_ids, val_ids) in enumerate(kfold.split(full_dataset)):
        current_fold = fold + 1
        print(f'\n--- FOLD {current_fold}/{k_folds} ---')
        
        train_subsampler = Subset(full_dataset, train_ids)
        val_subsampler = Subset(full_dataset, val_ids)
        
        trainloader = DataLoader(train_subsampler, batch_size=32, shuffle=True)
        valloader = DataLoader(val_subsampler, batch_size=32, shuffle=False)
        
        # 每一折重新初始化模型
        model = DSEmotionNet(face_input_size=709, audio_input_size=88, 
                             hidden_size=128, num_layers=3, dropout=0.3, num_classes=2)
        
        fold_save_path = os.path.join(weight_dir, f'best_model_fold_{current_fold}.pth')
        
        best_acc, best_f1, best_prec, best_rec, true_labels, pred_labels = train_one_fold(
            model, trainloader, valloader, device,
            save_path=fold_save_path,
            fold_idx=current_fold,
            epochs=50
        )
        
        fold_results.append({
            'acc': best_acc,
            'f1': best_f1,
            'precision': best_prec,
            'recall': best_rec
        })
        fold_true_labels_list.append(true_labels)
        fold_pred_labels_list.append(pred_labels)
        
        # 绘制每一折的混淆矩阵
        cm_raw = confusion_matrix(true_labels, pred_labels, labels=range(len(categories)))
        cm_normalized = cm_raw.astype('float') / cm_raw.sum(axis=1)[:, np.newaxis]
        cm_normalized = np.nan_to_num(cm_normalized)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues', 
                    xticklabels=categories, yticklabels=categories, annot_kws={'size': 18})
        plt.title(f'Normalized Confusion Matrix - Fold {current_fold}', fontsize=16)
        plt.ylabel('True Label', fontsize=15)
        plt.xlabel('Predicted Label', fontsize=15)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.savefig(f"C:/Users/Administrator/Desktop/LMNet_fold_{current_fold}.jpg")
        plt.close()

    print(f'\n================================')
    print(f'CROSS VALIDATION COMPLETE')
    print(f'================================')
    for i, res in enumerate(fold_results):
        print(f'Fold {i+1}: Acc={res["acc"]:.2f}%, F1={res["f1"]:.4f}, Precision={res["precision"]:.4f}, Recall={res["recall"]:.4f}')

    acc_list = [r['acc'] for r in fold_results]
    f1_list = [r['f1'] for r in fold_results]
    prec_list = [r['precision'] for r in fold_results]
    rec_list = [r['recall'] for r in fold_results]

    print(f'\nAverage Accuracy: {np.mean(acc_list):.2f}% (±{np.std(acc_list):.2f})')
    print(f'Average F1 Score: {np.mean(f1_list):.4f} (±{np.std(f1_list):.4f})')
    print(f'Average Precision: {np.mean(prec_list):.4f} (±{np.std(prec_list):.4f})')
    print(f'Average Recall: {np.mean(rec_list):.4f} (±{np.std(rec_list):.4f})')
    
    # 计算并绘制总体平均混淆矩阵
    all_true_labels = []
    all_pred_labels = []
    for true_list, pred_list in zip(fold_true_labels_list, fold_pred_labels_list):
        all_true_labels.extend(true_list)
        all_pred_labels.extend(pred_list)
    
    total_cm = confusion_matrix(all_true_labels, all_pred_labels, labels=range(len(categories)))
    final_avg_cm = total_cm.astype('float') / total_cm.sum(axis=1)[:, np.newaxis]
    final_avg_cm = np.nan_to_num(final_avg_cm)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(final_avg_cm, annot=True, fmt='.2f', cmap='Blues', 
                xticklabels=categories, yticklabels=categories, annot_kws={'size': 18})
    plt.title('Overall Average Normalized Confusion Matrix (10 Folds)', fontsize=16)
    plt.ylabel('True Label', fontsize=15)
    plt.xlabel('Predicted Label', fontsize=15)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.savefig(f"C:/Users/Administrator/Desktop/LMNet_Overall_Confusion_Matrix.jpg")
    plt.show()