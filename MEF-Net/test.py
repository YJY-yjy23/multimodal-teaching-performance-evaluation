import os
import pandas as pd
import numpy as np
import torch
from model.multimodel import DSEmotionNet


def load_and_pad_data(face_csv_path, audio_csv_path, max_rows=147):
    # 加载 face 和 audio 数据
    face_df = pd.read_csv(face_csv_path)
    audio_df = pd.read_csv(audio_csv_path)

    # 填充 face 数据
    face_padding_rows = max_rows - face_df.shape[0]
    if face_padding_rows > 0:
        face_padding = np.zeros((face_padding_rows, face_df.shape[1]))
        face_df = pd.concat([face_df, pd.DataFrame(face_padding, columns=face_df.columns)], ignore_index=True)

    # 填充 audio 数据
    audio_padding_rows = max_rows - audio_df.shape[0]
    if audio_padding_rows > 0:
        audio_padding = np.zeros((audio_padding_rows, audio_df.shape[1]))
        audio_df = pd.concat([audio_df, pd.DataFrame(audio_padding, columns=audio_df.columns)], ignore_index=True)

    # 提取特征
    face_features = face_df.iloc[:, 5:714].values  # 假设是从第6列开始的 face 特征
    audio_features = audio_df.iloc[:, 1:].values  # 假设是从第二列开始的 audio 特征

    return face_features, audio_features


def infer_and_count(model, face_data_path, audio_data_path, max_rows=147):
    # 获取文件名列表
    face_files = sorted([f for f in os.listdir(face_data_path) if f.endswith('.csv')])
    audio_files = sorted([f for f in os.listdir(audio_data_path) if f.endswith('.csv')])

    # 确保文件名匹配
    assert face_files == audio_files, "Mismatch in face and audio files."

    # 初始化分类计数
    count_positive = 0
    count_not_positive = 0

    # 模型推理
    model.eval()

    # 遍历每个文件进行推理
    with torch.no_grad():
        for face_file in face_files:
            # 加载并填充数据
            face_csv_path = os.path.join(face_data_path, face_file)
            audio_csv_path = os.path.join(audio_data_path, face_file)
            face_features, audio_features = load_and_pad_data(face_csv_path, audio_csv_path, max_rows)

            # 转换为 tensor 并送入模型
            face_tensor = torch.tensor(face_features, dtype=torch.float32).unsqueeze(0)  # 扩展 batch 维度
            audio_tensor = torch.tensor(audio_features, dtype=torch.float32).unsqueeze(0)

            # 模型预测
            outputs = model(face_tensor, audio_tensor)
            _, predicted = torch.max(outputs, 1)

            # 统计分类结果
            if predicted.item() == 1:
                count_positive += 1
            else:
                count_not_positive += 1

    # 确保 result 文件夹存在
    result_dir = '../result'
    os.makedirs(result_dir, exist_ok=True)

    # 保存计数结果到文件
    result_file = os.path.join(result_dir, '1012.txt')
    with open(result_file, 'w') as f:
        f.write(f'Positive: {count_positive}\n')
        f.write(f'Not_Positive: {count_not_positive}\n')

    print(f'Positive: {count_positive}, Not_Positive: {count_not_positive}')


# 加载已训练的模型
def load_model(model_path):
    # 根据你的模型结构加载模型
    model = DSEmotionNet(face_input_size=709, audio_input_size=88, hidden_size=128, num_layers=3, dropout=0.3,
                         num_classes=2)
    model.load_state_dict(torch.load(model_path))
    return model


# 主程序
if __name__ == "__main__":
    # 输入数据路径
    face_data_path = 'E:/clf/clf/biye/qiepianhouchuli/1012/facecsv'
    audio_data_path = 'E:/clf/clf/biye/qiepianhouchuli/1012/wavcsv'

    # 模型路径
    model_path = '../best_pt/best_model_multimodal_ds.pth'

    # 加载模型
    model = load_model(model_path)

    # 使用模型进行识别和计数
    infer_and_count(model, face_data_path, audio_data_path, max_rows=147)