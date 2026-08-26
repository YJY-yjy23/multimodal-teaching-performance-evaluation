import os
import pandas as pd
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import KFold
import torch.optim as optim
import math

# ================= 数据处理部分（与 train_LMNet.py 完全一致） =================

EXPECTED_FACE_FEAT_DIM = 709   # face 特征列数
EXPECTED_AUDIO_FEAT_DIM = 88   # audio 特征列数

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

# ================= 修改后的验证函数（增加 Precision / Recall） =================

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
            outputs = model(face_inputs, audio_inputs)  # 输出 logits
            loss = criterion(outputs, labels)
            val_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    val_loss /= len(val_loader)
    val_accuracy = 100 * correct / total
    val_f1 = f1_score(all_labels, all_predictions, average='weighted')
    val_pre = precision_score(all_labels, all_predictions, average='weighted', zero_division=0)
    val_rec = recall_score(all_labels, all_predictions, average='weighted', zero_division=0)
    val_mae = np.mean(np.abs(np.array(all_predictions) - np.array(all_labels)))
    # 相关性计算（避免单类时出错）
    if len(np.unique(all_predictions)) > 1 and len(np.unique(all_labels)) > 1:
        val_corr = np.corrcoef(all_predictions, all_labels)[0, 1]
    else:
        val_corr = 0.0

    return val_loss, val_accuracy, val_f1, val_pre, val_rec, val_mae, val_corr

# ================= 修改后的训练函数（返回最佳指标字典） =================

def train_one_fold(model, train_loader, val_loader, device, save_path, fold_idx, epochs=50):
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    
    best_val_acc = 0.0
    best_metrics = {}  # 存储最佳准确率对应的各项指标

    for epoch in range(epochs):
        model.train()
        for face_inputs, audio_inputs, labels in train_loader:
            face_inputs, audio_inputs, labels = face_inputs.to(device), audio_inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(face_inputs, audio_inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # 验证（获取7个返回值）
        val_loss, val_acc, val_f1, val_pre, val_rec, _, _ = validate(model, val_loader, device, criterion)

        # 打印格式与 train_LRNet-10-2.py 完全一致
        print(f"Epoch {epoch+1}/{epochs} - Val Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%, F1: {val_f1:.4f}, Prec: {val_pre:.4f}, Rec: {val_rec:.4f}")

        # 保存最佳模型（基于验证准确率）
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_metrics = {
                'val_loss': val_loss,
                'val_acc': val_acc,
                'val_f1': val_f1,
                'val_pre': val_pre,
                'val_rec': val_rec
            }
            save_dir = os.path.dirname(save_path)
            os.makedirs(save_dir, exist_ok=True)
            torch.save(model.state_dict(), save_path)

    print(f'Fold {fold_idx} Finished. Best Validation Accuracy: {best_val_acc:.2f}%')
    return best_metrics

# ================= 模型架构（完全不变，来自原文件） =================

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class ConformerConvModule(nn.Module):
    def __init__(self, d_model, kernel_size=31, dropout=0.1):
        super(ConformerConvModule, self).__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.pointwise_conv1 = nn.Conv1d(d_model, d_model * 2, kernel_size=1, stride=1, padding=0, bias=True)
        self.glu = nn.GLU(dim=1)
        self.depthwise_conv = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, stride=1,
                                        padding=(kernel_size - 1) // 2, groups=d_model, bias=True)
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.activation = Swish()
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1, stride=1, padding=0, bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x_ln = self.layer_norm(x)
        x_in = x_ln.transpose(1, 2)
        x_conv1 = self.pointwise_conv1(x_in)
        x_glu = self.glu(x_conv1)
        x_depth = self.depthwise_conv(x_glu)
        x_bn = self.batch_norm(x_depth)
        x_act = self.activation(x_bn)
        x_conv2 = self.pointwise_conv2(x_act)
        x_out = self.dropout(x_conv2)
        return x_out.transpose(1, 2) + x

class ConformerBlock(nn.Module):
    def __init__(self, d_model, n_head, ff_dim, kernel_size, dropout=0.1):
        super(ConformerBlock, self).__init__()
        self.ff1 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ff_dim),
            Swish(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout, batch_first=True)
        self.conv_module = ConformerConvModule(d_model, kernel_size, dropout)
        self.ff2 = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, ff_dim),
            Swish(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout)
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        x_norm = self.attn_norm(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        x = self.conv_module(x)
        x = x + 0.5 * self.ff2(x)
        return self.final_norm(x)

class AudioConformerNet(nn.Module):
    def __init__(self, input_dim=88, d_model=128, n_head=4, num_layers=2, kernel_size=15):
        super(AudioConformerNet, self).__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        self.layers = nn.ModuleList([
            ConformerBlock(d_model, n_head, d_model * 4, kernel_size) for _ in range(num_layers)
        ])
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        x = x.transpose(1, 2)
        x = self.pool(x).squeeze(-1)
        return x

class CTRGCN_Adapter(nn.Module):
    def __init__(self, in_channels, out_channels, rel_reduction=8):
        super(CTRGCN_Adapter, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv_q = nn.Conv1d(in_channels, in_channels // rel_reduction, kernel_size=1)
        self.conv_k = nn.Conv1d(in_channels, in_channels // rel_reduction, kernel_size=1)
        self.conv_v = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.tcn = nn.Sequential(
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=9, padding=4),
            nn.BatchNorm1d(out_channels),
            nn.Dropout(0.1)
        )
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = x.transpose(1, 2)
        N, C, T = x.size()
        q = self.conv_q(x).mean(2)
        k = self.conv_k(x).mean(2)
        channel_attn = self.tanh(q + k).unsqueeze(2)
        val = self.conv_v(x)
        out = self.tcn(val)
        if C == self.out_channels:
            out = out + x
        return out.transpose(1, 2)

class VisualCTRGCNNet(nn.Module):
    def __init__(self, input_dim=709, hidden_dim=128, num_layers=2):
        super(VisualCTRGCNNet, self).__init__()
        self.pre_proj = nn.Linear(input_dim, hidden_dim)
        self.layers = nn.ModuleList([
            CTRGCN_Adapter(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        x = self.pre_proj(x)
        for layer in self.layers:
            x = layer(x)
        x = x.transpose(1, 2)
        x = self.pool(x).squeeze(-1)
        return x

class SOTA_AblationModel(nn.Module):
    def __init__(self, face_input_size=709, audio_input_size=88, hidden_size=128, num_classes=2):
        super(SOTA_AblationModel, self).__init__()
        self.face_branch = VisualCTRGCNNet(input_dim=face_input_size, hidden_dim=hidden_size)
        self.audio_branch = AudioConformerNet(input_dim=audio_input_size, d_model=hidden_size)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, face_input, audio_input):
        face_feat = self.face_branch(face_input)
        audio_feat = self.audio_branch(audio_input)
        combined = torch.cat((face_feat, audio_feat), dim=1)
        output = self.classifier(combined)
        return output

# ================= 主程序：多数据源 10 折交叉验证 =================

if __name__ == "__main__":
    # ---------- 定义多个数据源路径（请根据实际情况修改） ----------
    data_root1 = r"C:\Users\ASUS\Desktop\datasets\datasets"     # 第一个数据源
    data_root2 = r"C:\Users\ASUS\Desktop\datasets\add_datasets"  # 第二个数据源
    data_roots = [data_root1, data_root2]      # 多个数据源列表
    
    weight_dir = r'C:\Users\ASUS\Desktop'          # 模型保存目录
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载并合并所有数据源的数据（无 train/valid/test 划分）
    processed_data = prepare_data_for_cv(data_roots)
    full_dataset = MultiModalEmotionDataset(processed_data)
    
    k_folds = 10
    kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    
    fold_metrics = []  # 存储每一折的最佳指标字典

    print(f'--------------------------------')
    print(f'Starting {k_folds}-Fold Cross-Validation (CTR-GCN + Conformer)')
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
        model = SOTA_AblationModel(face_input_size=709, audio_input_size=88,
                                   hidden_size=128, num_classes=2)
        
        fold_save_path = os.path.join(weight_dir, f'ctrgcn_conformer_fold_{current_fold}.pth')
        
        best_metrics = train_one_fold(model, trainloader, valloader, device,
                                      save_path=fold_save_path,
                                      fold_idx=current_fold,
                                      epochs=50)
        fold_metrics.append(best_metrics)

    # 计算每个指标的平均值和标准差
    loss_list = [m['val_loss'] for m in fold_metrics]
    acc_list = [m['val_acc'] for m in fold_metrics]
    f1_list = [m['val_f1'] for m in fold_metrics]
    pre_list = [m['val_pre'] for m in fold_metrics]
    rec_list = [m['val_rec'] for m in fold_metrics]
    
    mean_loss = np.mean(loss_list)
    std_loss = np.std(loss_list)
    mean_acc = np.mean(acc_list)
    std_acc = np.std(acc_list)
    mean_f1 = np.mean(f1_list)
    std_f1 = np.std(f1_list)
    mean_pre = np.mean(pre_list)
    std_pre = np.std(pre_list)
    mean_rec = np.mean(rec_list)
    std_rec = np.std(rec_list)
    
    print(f'\n================================')
    print(f'CROSS VALIDATION COMPLETE')
    print(f'================================')
    for i, m in enumerate(fold_metrics):
        print(f"Fold {i+1}: Loss={m['val_loss']:.4f}, Acc={m['val_acc']:.2f}%, F1={m['val_f1']:.4f}, Prec={m['val_pre']:.4f}, Rec={m['val_rec']:.4f}")
    
    print(f'\nFinal Results (10-Fold CV):')
    print(f"  Val Loss: {mean_loss:.4f} ± {std_loss:.4f}")
    print(f"  Acc:      {mean_acc:.2f}% ± {std_acc:.2f}")
    print(f"  F1:       {mean_f1:.4f} ± {std_f1:.4f}")
    print(f"  Prec:     {mean_pre:.4f} ± {std_pre:.4f}")
    print(f"  Rec:      {mean_rec:.4f} ± {std_rec:.4f}")