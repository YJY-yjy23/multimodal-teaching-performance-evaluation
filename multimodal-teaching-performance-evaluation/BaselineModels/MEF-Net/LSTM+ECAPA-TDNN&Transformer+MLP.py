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

# ================= 数据处理部分 =================

EXPECTED_FACE_FEAT_DIM = 709
EXPECTED_AUDIO_FEAT_DIM = 88

def process_files(sample_list, max_rows):
    data = []
    for face_df, audio_df, label, face_path, audio_path in sample_list:
        if face_df.shape[1] < 714:
            print(f"警告：跳过样本 {face_path}，face 列数不足 ({face_df.shape[1]} < 714)")
            continue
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

        face_features = face_df_padded.iloc[:, 5:714].values
        audio_features = audio_df_padded.iloc[:, 1:].values
        
        if face_features.shape[1] != EXPECTED_FACE_FEAT_DIM:
            print(f"警告：跳过样本 {face_path}，face 特征维度异常 {face_features.shape[1]} (预期 {EXPECTED_FACE_FEAT_DIM})")
            continue
        if audio_features.shape[1] != EXPECTED_AUDIO_FEAT_DIM:
            print(f"警告：跳过样本 {audio_path}，audio 特征维度异常 {audio_features.shape[1]} (预期 {EXPECTED_AUDIO_FEAT_DIM})")
            continue
        
        data.append((face_features, audio_features, label))
    
    return data

def load_all_samples(data_roots):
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
    all_samples = load_all_samples(data_roots)
    
    max_rows = 0
    for face_df, audio_df, _, _, _ in all_samples:
        num_rows = max(face_df.shape[0], audio_df.shape[0])
        if num_rows > max_rows:
            max_rows = num_rows
    print(f"全局最大序列长度: {max_rows}")
    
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

# ================= 验证函数 =================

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
            loss = criterion(torch.log(outputs + 1e-8), labels)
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
    if len(np.unique(all_predictions)) > 1 and len(np.unique(all_labels)) > 1:
        val_corr = np.corrcoef(all_predictions, all_labels)[0, 1]
    else:
        val_corr = 0.0

    return val_loss, val_accuracy, val_f1, val_pre, val_rec, val_mae, val_corr

# ================= 修改后的训练函数（返回最佳指标） =================

def train_one_fold(model, train_loader, val_loader, device, save_path, fold_idx, epochs=50):
    model.to(device)
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    
    best_val_acc = 0.0
    best_metrics = {}  # 存储最佳准确率对应的各项指标

    for epoch in range(epochs):
        model.train()
        for face_inputs, audio_inputs, labels in train_loader:
            face_inputs, audio_inputs, labels = face_inputs.to(device), audio_inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(face_inputs, audio_inputs)
            loss = criterion(torch.log(outputs + 1e-8), labels)
            loss.backward()
            optimizer.step()

        # 验证
        val_loss, val_acc, val_f1, val_pre, val_rec, _, _ = validate(model, val_loader, device, criterion)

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

# ================= 模型架构（不变） =================

class DS_Fusion_Layer(nn.Module):
    def __init__(self, num_classes=2):
        super(DS_Fusion_Layer, self).__init__()

    def forward(self, p1, p2):
        epsilon = 1e-7
        k = p1[:, 0] * p2[:, 1] + p1[:, 1] * p2[:, 0]
        scale = 1.0 / (1.0 - k + epsilon)
        scale = scale.unsqueeze(1)
        combined_prob = p1 * p2 * scale
        combined_prob = combined_prob / (torch.sum(combined_prob, dim=1, keepdim=True) + epsilon)
        return combined_prob

class FaceLSTMBranch_Ref(nn.Module):
    def __init__(self, input_dim=709, hidden_dim=32, num_layers=2, dropout=0.3, num_classes=2): 
        super(FaceLSTMBranch_Ref, self).__init__()
        self.norm = nn.BatchNorm1d(input_dim)
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        batch_size, seq_len, num_features = x.size()
        x = x.view(-1, num_features) 
        normed = self.norm(x)
        normed = normed.view(batch_size, seq_len, num_features) 
        lstm_out, _ = self.lstm(normed)
        dropped = self.drop(lstm_out)
        feat = torch.mean(dropped, dim=1)
        return self.classifier(feat)

class AudioECAPABranch_Ref(nn.Module):
    def __init__(self, input_dim=88, channels=32, num_classes=2): 
        super(AudioECAPABranch_Ref, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv1d(input_dim, channels, 5, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.layer2 = nn.Sequential(
            nn.Conv1d(channels, channels, 3, dilation=2, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.layer1(x)
        x = self.layer2(x) + x
        x = torch.mean(x, dim=2)
        return self.classifier(x)

class Model_C_LSTM_ECAPA_DS(nn.Module):
    def __init__(self, face_dim=709, audio_dim=88):
        super(Model_C_LSTM_ECAPA_DS, self).__init__()
        self.face_net = FaceLSTMBranch_Ref(input_dim=face_dim, hidden_dim=32, num_layers=2, dropout=0.3)
        self.audio_net = AudioECAPABranch_Ref(input_dim=audio_dim, channels=32)
        self.ds_fusion = DS_Fusion_Layer()

    def forward(self, face_in, audio_in):
        face_prob = F.softmax(self.face_net(face_in), dim=1)
        audio_prob = F.softmax(self.audio_net(audio_in), dim=1)
        return self.ds_fusion(face_prob, audio_prob)

class FaceTransformerBranch_Original(nn.Module):
    def __init__(self, input_dim=709, hidden_dim=64, num_classes=2):
        super(FaceTransformerBranch_Original, self).__init__()
        self.embedding = nn.Linear(input_dim, hidden_dim)
        self.input_bn = nn.BatchNorm1d(hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=2, dim_feedforward=128, dropout=0.5, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.embedding(x).transpose(1, 2)
        x = self.input_bn(x).transpose(1, 2)
        x = self.transformer(x)
        x = self.pool(x.transpose(1, 2)).squeeze(-1)
        return self.classifier(x)

class AudioMLPBranch_Original(nn.Module):
    def __init__(self, input_dim=88, hidden_dim=64, num_classes=2):
        super(AudioMLPBranch_Original, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.mlp(x)
        x = self.pool(x.transpose(1, 2)).squeeze(-1)
        return self.classifier(x)

class Model_D_Trans_MLP_DS(nn.Module):
    def __init__(self, face_dim=709, audio_dim=88):
        super(Model_D_Trans_MLP_DS, self).__init__()
        self.face_net = FaceTransformerBranch_Original(input_dim=face_dim, hidden_dim=64)
        self.audio_net = AudioMLPBranch_Original(input_dim=audio_dim, hidden_dim=64)
        self.ds_fusion = DS_Fusion_Layer()

    def forward(self, face_in, audio_in):
        face_prob = F.softmax(self.face_net(face_in), dim=1)
        audio_prob = F.softmax(self.audio_net(audio_in), dim=1)
        return self.ds_fusion(face_prob, audio_prob)

# ================= 主程序：多数据源 10 折交叉验证 =================

if __name__ == "__main__":
    data_root1 = r"C:\Users\ASUS\Desktop\datasets\datasets"
    data_root2 = r"C:\Users\ASUS\Desktop\datasets\add_datasets"
    data_roots = [data_root1, data_root2]
    
    weight_dir = r'C:\Users\ASUS\Desktop'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    processed_data = prepare_data_for_cv(data_roots)
    full_dataset = MultiModalEmotionDataset(processed_data)
    
    k_folds = 10
    kfold = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    
    # 存储每个模型的指标列表
    results = {
        "Model_C_LSTM_ECAPA_DS": [],
        "Model_D_Trans_MLP_DS": []
    }

    for model_name, model_class in zip(["Model_C_LSTM_ECAPA_DS", "Model_D_Trans_MLP_DS"],
                                       [Model_C_LSTM_ECAPA_DS, Model_D_Trans_MLP_DS]):
        print(f"\n{'='*60}")
        print(f"Starting 10-Fold CV for {model_name}")
        print(f"{'='*60}")
        fold_metrics = []  # 每个元素是一个字典，包含最佳epoch的各项指标
        
        for fold, (train_ids, val_ids) in enumerate(kfold.split(full_dataset)):
            current_fold = fold + 1
            print(f'\n--- FOLD {current_fold}/{k_folds} ---')
            
            train_subsampler = Subset(full_dataset, train_ids)
            val_subsampler = Subset(full_dataset, val_ids)
            
            trainloader = DataLoader(train_subsampler, batch_size=32, shuffle=True)
            valloader = DataLoader(val_subsampler, batch_size=32, shuffle=False)
            
            model = model_class(face_dim=709, audio_dim=88)
            fold_save_path = os.path.join(weight_dir, f'{model_name}_fold_{current_fold}.pth')
            
            best_metrics = train_one_fold(model, trainloader, valloader, device,
                                          save_path=fold_save_path,
                                          fold_idx=current_fold,
                                          epochs=50)
            fold_metrics.append(best_metrics)
        
        # 计算平均值和标准差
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
        
        results[model_name] = {
            'loss': (mean_loss, std_loss),
            'acc': (mean_acc, std_acc),
            'f1': (mean_f1, std_f1),
            'pre': (mean_pre, std_pre),
            'rec': (mean_rec, std_rec),
            'fold_metrics': fold_metrics
        }
        
        # 打印每个fold的详细结果（可选）
        print(f'\n{model_name} Cross-Validation Results:')
        for i, m in enumerate(fold_metrics):
            print(f"Fold {i+1}: Loss={m['val_loss']:.4f}, Acc={m['val_acc']:.2f}%, F1={m['val_f1']:.4f}, Prec={m['val_pre']:.4f}, Rec={m['val_rec']:.4f}")
        print(f"Average: Loss={mean_loss:.4f}±{std_loss:.4f}, Acc={mean_acc:.2f}%±{std_acc:.2f}, F1={mean_f1:.4f}±{std_f1:.4f}, Prec={mean_pre:.4f}±{std_pre:.4f}, Rec={mean_rec:.4f}±{std_rec:.4f}")
    
    # 最终输出对比（包含所有指标）
    print("\n" + "="*80)
    print(f"{'FINAL COMPARISON (10-Fold CV)':^80}")
    print("="*80)
    for name, metrics in results.items():
        loss_mean, loss_std = metrics['loss']
        acc_mean, acc_std = metrics['acc']
        f1_mean, f1_std = metrics['f1']
        pre_mean, pre_std = metrics['pre']
        rec_mean, rec_std = metrics['rec']
        print(f"{name}:")
        print(f"  Val Loss: {loss_mean:.4f} ± {loss_std:.4f}")
        print(f"  Acc:      {acc_mean:.2f}% ± {acc_std:.2f}")
        print(f"  F1:       {f1_mean:.4f} ± {f1_std:.4f}")
        print(f"  Prec:     {pre_mean:.4f} ± {pre_std:.4f}")
        print(f"  Rec:      {rec_mean:.4f} ± {rec_std:.4f}")
        print("-" * 40)
    print("="*80)