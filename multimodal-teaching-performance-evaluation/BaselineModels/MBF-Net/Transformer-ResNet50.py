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

# 导入本地的 resnet 定义
from resnet import resnet50 

"""
Transformer + ResNet50 (DS Fusion Version)
训练逻辑完全对齐 train_LRNet-10-2.py
"""

# --- 1. 模型架构定义 (保持不变) ---

class SkeletonTransformer(nn.Module):
    def __init__(self, input_dim=26, embed_dim=256, num_heads=8, num_layers=3, dropout=0.1):
        super(SkeletonTransformer, self).__init__()
        self.input_proj = nn.Linear(input_dim, embed_dim)
        self.pos_drop = nn.Dropout(p=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4, 
            dropout=dropout, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        N, T, D = x.size()
        x = self.input_proj(x)
        # 固定位置编码简易处理
        pos_embed = torch.zeros(1, T, x.size(-1)).to(x.device)
        x = x + pos_embed
        x = self.pos_drop(x)
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        return self.fc(x)

class Transformer_ResNet_Combine(nn.Module):
    def __init__(self, num_classes=5, resnet_weight_path=None):
        super(Transformer_ResNet_Combine, self).__init__()
        self.classes = num_classes
        self.sk_branch = SkeletonTransformer(input_dim=26, embed_dim=256)
        self.sk_classifier = nn.Linear(256, num_classes) 
        self.img_branch = resnet50(num_classes=num_classes)
        if resnet_weight_path and os.path.exists(resnet_weight_path):
            self.img_branch.load_state_dict(torch.load(resnet_weight_path, map_location='cpu'))

    def DS_Combin_two(self, alpha1, alpha2):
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
        out_sk = self.sk_classifier(self.sk_branch(sk))
        out_img = self.img_branch(img)
        diric_sk, diric_img = out_sk + 1, out_img + 1
        return self.DS_Combin_two(diric_sk, diric_img) - 1

# --- 2. 数据处理逻辑 (同步 train_LRNet-10-2.py) ---

class DualDataset(Dataset):
    def __init__(self, skeleton_list, image_paths, labels, transform=None):
        self.skeleton_data, self.image_paths, self.labels, self.transform = skeleton_list, image_paths, labels, transform
    def __len__(self): return len(self.skeleton_data)
    def __getitem__(self, idx):
        sk = torch.tensor(self.skeleton_data[idx], dtype=torch.float32)
        img = self.transform(Image.open(self.image_paths[idx]).convert('RGB')) if self.transform else Image.open(self.image_paths[idx]).convert('RGB')
        lbl = torch.tensor(self.labels[idx], dtype=torch.long)
        return sk, img, lbl

def get_max_rows(csv_roots):
    categories, max_rows = ['common', 'tool', 'describe', 'instruct', 'others'], 0
    for root in csv_roots:
        for cat in categories:
            path = os.path.join(root, cat)
            if not os.path.exists(path): continue
            for f in os.listdir(path):
                if f.endswith('.csv'): max_rows = max(max_rows, pd.read_csv(os.path.join(path, f)).shape[0])
    return max_rows

def get_full_data(csv_roots, image_roots, max_rows):
    categories = ['common', 'tool', 'describe', 'instruct', 'others']
    all_skeletons, all_image_paths, all_labels = [], [], []
    counts = {cat: 0 for cat in categories}
    for csv_root, img_root in zip(csv_roots, image_roots):
        for cat in categories:
            c_dir, i_dir = os.path.join(csv_root, cat), os.path.join(img_root, cat)
            if not (os.path.exists(c_dir) and os.path.exists(i_dir)): continue
            csv_dict = {os.path.splitext(f)[0]: os.path.join(c_dir, f) for f in os.listdir(c_dir) if f.endswith('.csv')}
            img_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
            img_dict = {os.path.splitext(f)[0]: os.path.join(i_dir, f) for f in os.listdir(i_dir) if f.lower().endswith(img_ext)}
            for base in sorted(set(csv_dict.keys()) & set(img_dict.keys())):
                df = pd.read_csv(csv_dict[base]).ffill().fillna(0)
                feat = np.nan_to_num(np.where(np.isinf(df.iloc[:, 2:].values), 0, df.iloc[:, 2:].values))
                mx = np.nan_to_num(np.max(feat, axis=0)); mx[mx == 0] = 1e-6
                norm = feat / mx
                rows = norm.shape[0]
                padded = np.vstack([norm, np.zeros((max_rows - rows, norm.shape[1]))]) if rows < max_rows else norm[:max_rows, :]
                all_skeletons.append(padded); all_image_paths.append(img_dict[base]); all_labels.append(categories.index(cat))
                counts[cat] += 1
    return all_skeletons, all_image_paths, all_labels, counts

def validate(model, loader, device, criterion):
    model.eval()
    loss, t_lbls, p_lbls = 0, [], []
    with torch.no_grad():
        for sk, img, lbl in loader:
            sk, img, lbl = sk.to(device), img.to(device), lbl.to(device)
            out = model(sk, img)
            loss += criterion(out, lbl).item()
            _, pred = torch.max(out, 1)
            t_lbls.extend(lbl.cpu().numpy()); p_lbls.extend(pred.cpu().numpy())
    return loss/len(loader), 100*accuracy_score(t_lbls, p_lbls), f1_score(t_lbls, p_lbls, average='weighted'), precision_score(t_lbls, p_lbls, average='weighted', zero_division=0), recall_score(t_lbls, p_lbls, average='weighted', zero_division=0), t_lbls, p_lbls

# --- 3. 主训练逻辑 (同步 train_LRNet-10-2.py) ---

def main():
    plt.rcParams['ytick.labelsize'] = 15
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    csv_roots, img_roots = [r"E:\fyx\MTPN\123-2-0411-2\skeleton"], [r"E:\fyx\MTPN\123-2-0411-2\image"]
    resnet_weight_path = r"E:\fyx\MTPN\pretrained_models/resNet50_body_recognition.pth"
    categories = ['common', 'tool', 'describe', 'instruct', 'others']
    
    transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    max_rows = get_max_rows(csv_roots)
    skeletons, img_paths, labels, counts = get_full_data(csv_roots, img_roots, max_rows)
    skeletons, img_paths, labels = np.array(skeletons), np.array(img_paths), np.array(labels)

    print("\n=== 数据集统计 ==="); [print(f"{k}: {v}") for k,v in counts.items()]; print(f"总计: {len(skeletons)}\n")

    kfold, h_acc, h_pre, h_rec, h_f1 = KFold(n_splits=10, shuffle=True, random_state=42), [], [], [], []
    total_cm = np.zeros((5, 5))

    for fold, (t_idx, v_idx) in enumerate(kfold.split(skeletons)):
        print(f'\n--- Transformer-Res Fold {fold+1} ---')
        t_ldr = DataLoader(DualDataset(skeletons[t_idx], img_paths[t_idx], labels[t_idx], transform), batch_size=32, shuffle=True)
        v_ldr = DataLoader(DualDataset(skeletons[v_idx], img_paths[v_idx], labels[v_idx], transform), batch_size=32, shuffle=False)
        
        model = Transformer_ResNet_Combine(num_classes=5, resnet_weight_path=resnet_weight_path).to(device)
        optimizer, criterion = optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
        
        b_acc, b_metrics, b_t, b_p = 0, (0,0,0), [], []
        for epoch in range(50):
            model.train()
            for sk, img, lbl in t_ldr:
                sk, img, lbl = sk.to(device), img.to(device), lbl.to(device)
                optimizer.zero_grad(); criterion(model(sk, img), lbl).backward(); optimizer.step()
            
            v_l, v_a, v_f, v_p, v_r, vt, vp = validate(model, v_ldr, device, criterion)
            print(f"Epoch {epoch+1} - Acc: {v_a:.2f}%")
            if v_a > b_acc:
                b_acc, b_metrics, b_t, b_p = v_a, (v_p, v_r, v_f), vt, vp
                save_p = f"C:/Users/Administrator/Desktop/model/trans_resnet/best_fold_{fold+1}.pth"
                os.makedirs(os.path.dirname(save_p), exist_ok=True); torch.save(model.state_dict(), save_p)

        h_acc.append(b_acc); h_pre.append(b_metrics[0]); h_rec.append(b_metrics[1]); h_f1.append(b_metrics[2])
        cm = confusion_matrix(b_t, b_p, labels=range(5))
        total_cm += cm
        plt.figure(figsize=(8, 6)); sns.heatmap(np.nan_to_num(cm.astype('float')/cm.sum(axis=1)[:,None]), annot=True, fmt='.2f', cmap='Blues', xticklabels=categories, yticklabels=categories, annot_kws={'size':18})
        plt.title(f'Trans-ResNet Fold {fold+1}'); plt.savefig(f"C:/Users/Administrator/Desktop/tr_{fold+1}.jpg"); plt.close()

    avg_cm = np.nan_to_num(total_cm.astype('float')/total_cm.sum(axis=1)[:,None])
    plt.figure(figsize=(8, 6)); sns.heatmap(avg_cm, annot=True, fmt='.2f', cmap='Blues', xticklabels=categories, yticklabels=categories, annot_kws={'size':18})
    plt.title('Overall Trans-ResNet Average CM'); plt.savefig(f"C:/Users/Administrator/Desktop/Overall_TransRes_CM.jpg"); plt.show()

    print("\n" + "="*50 + f"\nFinal Results:\nACC: {np.mean(h_acc):.2f}% ± {np.std(h_acc):.2f}\nPre: {np.mean(h_pre):.4f}\nRec: {np.mean(h_rec):.4f}\nF1: {np.mean(h_f1):.4f}\n" + "="*50)

if __name__ == "__main__": main()