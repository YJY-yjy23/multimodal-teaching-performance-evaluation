import torch
import torch.nn as nn
import torch.optim as optim



class LRnet(nn.Module):
    def __init__(self, lstm_model, resnet_model, num_classes=5):
        super(LRnet, self).__init__()
        self.lstm_model = lstm_model
        self.resnet_model = resnet_model
        self.fc = nn.Linear(num_classes, num_classes)  # 最后的分类层

    def forward(self, skeleton_data, image_data):
        # 通过LSTM处理骨骼数据
        lstm_output = self.lstm_model(skeleton_data)

        # 通过ResNet处理图片数据
        resnet_output = self.resnet_model(image_data)

        # 将两个输出相加
        fused_output = lstm_output + resnet_output

        return fused_output

