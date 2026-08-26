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
import math

"""
TimeSformer + Skeleton Transformer (DS Fusion Version)
骨骼分支架构已完全对齐 Transformer-ResNet50.py
"""

# --- 1. 模型架构定义 ---

# 完全对齐 Transformer-ResNet50.py 的 SkeletonTransformer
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
        # 固定位置编码简易处理（对齐 ResNet50 版本）
        pos_embed = torch.zeros(1, T, x.size(-1)).to(x.device)
        x = x + pos_embed
        x = self.pos_drop(x)
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        return self.fc(x)

# TimeSformer 图像分支组件 (保持不变)
class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn_space = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        self.attn_time = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.norm3 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop)
        )

    def forward(self, x, T=1, S=197):
        B, TS, C = x.shape
        res = x
        x = self.norm2(x)
        x = x.view(B, T, S, C).transpose(1, 2).reshape(B * S, T, C)
        x = self.attn_time(x)
        x = x.view(B, S, T, C).transpose(1, 2).reshape(B, T * S, C)
        x = res + x
        res = x
        x = self.norm1(x)
        x = x.view(B * T, S, C)
        x = self.attn_space(x)
        x = x.view(B, T * S, C)
        x = res + x
        x = x + self.mlp(self.norm3(x))
        return x

class TimeSformer_ImageBranch(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, depth=8, num_heads=12):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.blocks = nn.ModuleList([Block(dim=embed_dim, num_heads=num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        for block in self.blocks:
            x = block(x, T=1, S=x.size(1))
        x = self.norm(x)
        return x[:, 0]

# 融合模型
class TimeSformer_DualModal(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.classes = num_classes
        # 骨骼分支：完全对齐 Transformer-ResNet50.py
        self.sk_branch = SkeletonTransformer(input_dim=26, embed_dim=256, num_layers=3)
        self.sk_classifier = nn.Linear(256, num_classes)
        
        # 图像分支：TimeSformer
        self.img_branch = TimeSformer_ImageBranch(depth=8)
        self.img_classifier = nn.Linear(768, num_classes)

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
        out_img = self.img_classifier(self.img_branch(img))
        diric_sk, diric_img = out_sk + 1, out_img + 1
        return self.DS_Combin_two(diric_sk, diric_img) - 1

# --- 2. 数据处理与训练逻辑 (同步 train_LRNet-10-2.py) ---
# (此部分保持原 TimeSformer 脚本中的逻辑，确保路径和数据流正确)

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

def main():
    plt.rcParams['ytick.labelsize'] = 15
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 请根据实际环境调整路径
    csv_roots = [r"E:\fyx\MTPN\datasets\skeleton", r"E:\fyx\MTPN\add_datasets\skeleton"]
    img_roots = [r"E:\fyx\MTPN\datasets\image", r"E:\fyx\MTPN\add_datasets\image"]
    categories = ['common', 'tool', 'describe', 'instruct', 'others']
    
    transform = transforms.Compose([
        transforms.Resize(224), transforms.CenterCrop(224), 
        transforms.ToTensor(), 
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    max_rows = get_max_rows(csv_roots)
    skeletons, img_paths, labels, counts = get_full_data(csv_roots, img_roots, max_rows)
    skeletons, img_paths, labels = np.array(skeletons), np.array(img_paths), np.array(labels)

    print("\n=== 数据集统计 ==="); [print(f"{k}: {v}") for k,v in counts.items()]; print(f"总计: {len(skeletons)}\n")

    kfold, h_acc, h_pre, h_rec, h_f1 = KFold(n_splits=10, shuffle=True, random_state=42), [], [], [], []
    total_cm = np.zeros((5, 5))

    for fold, (t_idx, v_idx) in enumerate(kfold.split(skeletons)):
        print(f'\n--- TimeSformer-Dual Fold {fold+1} ---')
        t_ldr = DataLoader(DualDataset(skeletons[t_idx], img_paths[t_idx], labels[t_idx], transform), batch_size=16, shuffle=True)
        v_ldr = DataLoader(DualDataset(skeletons[v_idx], img_paths[v_idx], labels[v_idx], transform), batch_size=16, shuffle=False)
        
        model = TimeSformer_DualModal(num_classes=5).to(device)
        #optimizer, criterion = optim.Adam(model.parameters(), lr=0.00005)

        # 定义损失函数 (交叉熵)
        criterion = nn.CrossEntropyLoss() 

        # 定义优化器
        optimizer = optim.Adam(model.parameters(), lr=0.00005)
        
        b_acc, b_metrics, b_t, b_p = 0, (0,0,0), [], []
        for epoch in range(1):
            model.train()
            for sk, img, lbl in t_ldr:
                sk, img, lbl = sk.to(device), img.to(device), lbl.to(device)
                optimizer.zero_grad(); criterion(model(sk, img), lbl).backward(); optimizer.step()
            
            v_l, v_a, v_f, v_p, v_r, vt, vp = validate(model, v_ldr, device, criterion)
            print(f"Epoch {epoch+1} - Acc: {v_a:.2f}%")
            if v_a > b_acc:
                b_acc, b_metrics, b_t, b_p = v_a, (v_p, v_r, v_f), vt, vp
                save_p = f"C:/Users/Administrator/Desktop/model/TimeSformer/best_fold_{fold+1}.pth"
                os.makedirs(os.path.dirname(save_p), exist_ok=True); torch.save(model.state_dict(), save_p)

        h_acc.append(b_acc); h_pre.append(b_metrics[0]); h_rec.append(b_metrics[1]); h_f1.append(b_metrics[2])
        cm = confusion_matrix(b_t, b_p, labels=range(5))
        total_cm += cm
        plt.figure(figsize=(8, 6)); sns.heatmap(np.nan_to_num(cm.astype('float')/cm.sum(axis=1)[:,None]), annot=True, fmt='.2f', cmap='Blues', xticklabels=categories, yticklabels=categories, annot_kws={'size':18})
        plt.title(f'TimeSformer Fold {fold+1}'); plt.savefig(f"C:/Users/Administrator/Desktop/timesformer_{fold+1}.jpg"); plt.close()

    avg_cm = np.nan_to_num(total_cm.astype('float')/total_cm.sum(axis=1)[:,None])
    plt.figure(figsize=(8, 6)); sns.heatmap(avg_cm, annot=True, fmt='.2f', cmap='Blues', xticklabels=categories, yticklabels=categories, annot_kws={'size':18})
    plt.title('Overall TimeSformer Average CM'); plt.savefig(f"C:/Users/Administrator/Desktop/Overall_TimeSformer_CM.jpg"); plt.show()

    print("\n" + "="*50 + f"\nFinal Results:\nACC: {np.mean(h_acc):.2f}% ± {np.std(h_acc):.2f}\nPre: {np.mean(h_pre):.4f}\nRec: {np.mean(h_rec):.4f}\nF1: {np.mean(h_f1):.4f}\n" + "="*50)

if __name__ == "__main__": main()