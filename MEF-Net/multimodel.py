import os
import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.autograd import Variable
import torch.nn.functional as F

class AudioSubNet(nn.Module):
    def __init__(self, in_size, hidden_size, dropout):
        super(AudioSubNet, self).__init__()
        self.norm = nn.BatchNorm1d(in_size)
        self.drop = nn.Dropout(p=dropout)
        self.linear_1 = nn.Linear(in_size, hidden_size)
        self.linear_2 = nn.Linear(hidden_size, hidden_size)
        self.linear_3 = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        batch_size, seq_len, num_features = x.size()
        x = x.view(-1, num_features)  # 变为 (batch_size * seq_len, num_features)
        normed = self.norm(x)
        dropped = self.drop(normed)
        y_1 = F.relu(self.linear_1(dropped))
        y_2 = F.relu(self.linear_2(y_1)) + y_1
        y_3 = F.relu(self.linear_3(y_2)) + y_2
        y_3 = y_3.view(batch_size, seq_len, -1)  # 变回 (batch_size, seq_len, hidden_size)
        return y_3

class FaceSubNet(nn.Module):
    def __init__(self, in_size, hidden_size, num_layers, dropout):
        super(FaceSubNet, self).__init__()
        self.norm = nn.BatchNorm1d(in_size)
        self.lstm = nn.LSTM(input_size=in_size, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(p=dropout)

    def forward(self, x):
        batch_size, seq_len, num_features = x.size()
        x = x.view(-1, num_features)  # (batch_size * seq_len, num_features)
        normed = self.norm(x)
        normed = normed.view(batch_size, seq_len, num_features)  # (batch_size, seq_len, num_features)
        lstm_out, _ = self.lstm(normed)
        dropped = self.drop(lstm_out)

        return dropped

class TFNEmotionNet(nn.Module):
    def __init__(self, face_input_size, audio_input_size, hidden_size_1, hidden_size_2, num_layers, dropout, num_classes):
        super(TFNEmotionNet, self).__init__()
        self.face_subnet = FaceSubNet(face_input_size, hidden_size_1, dropout)
        self.audio_subnet = AudioSubNet(audio_input_size, hidden_size_1, num_layers, dropout)
        self.classifier = nn.Linear(hidden_size_2, num_classes)
        # self.classifier = nn.Linear(hidden_size, num_classes)
        # self.post_fusion_layer_1 = nn.Linear(hidden_size * 2, hidden_size)
        self.post_fusion_layer_1 = nn.Linear((hidden_size_1 + 1) * (hidden_size_1 + 1),hidden_size_2)
        self.post_fusion_layer_2 = nn.Linear(hidden_size_2, hidden_size_2)
        self.attention = Attention(hidden_size_1)

    def forward(self, face_x, audio_x):
        face_features = self.face_subnet(face_x)
        audio_features = self.audio_subnet(audio_x)
        face_features = self.attention(face_features)
        audio_features = self.attention(audio_features)
        # face_features = torch.mean(face_features, dim=1)
        # audio_features = torch.mean(audio_features, dim=1)
        batch_size = audio_features.data.shape[0]
        if audio_features.is_cuda:
            DTYPE = torch.cuda.FloatTensor
        else:
            DTYPE = torch.FloatTensor
        audio_features = torch.cat((Variable(torch.ones(batch_size, 1).type(DTYPE), requires_grad=False), audio_features), dim=1)
        face_features = torch.cat((Variable(torch.ones(batch_size, 1).type(DTYPE), requires_grad=False), face_features), dim=1)
        combined_features = torch.bmm(audio_features.unsqueeze(2), face_features.unsqueeze(1))
        combined_features = combined_features.view(batch_size, -1)
        post_fusion_1 = F.relu(self.post_fusion_layer_1(combined_features))
        post_fusion_2 = F.relu(self.post_fusion_layer_2(post_fusion_1))
        logits =self.classifier(post_fusion_2)
        return logits

class CATEmotionNet(nn.Module):
    def __init__(self, face_input_size, audio_input_size, hidden_size, num_layers, dropout, num_classes):
        super(CATEmotionNet, self).__init__()
        self.face_subnet = FaceSubNet(face_input_size, hidden_size, dropout)
        self.audio_subnet = AudioSubNet(audio_input_size, hidden_size, num_layers, dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.post_fusion_layer_1 = nn.Linear(hidden_size * 2, hidden_size)
        self.post_fusion_layer_2 = nn.Linear(hidden_size, hidden_size)
        self.attention = Attention(hidden_size)

    def forward(self, face_x, audio_x):
        face_features = self.face_subnet(face_x)
        audio_features = self.audio_subnet(audio_x)
        # face_features = self.attention(face_features)
        # audio_features = self.attention(audio_features)
        face_features = torch.mean(face_features, dim=1)
        audio_features = torch.mean(audio_features, dim=1)
        combined_features = torch.cat((face_features, audio_features), dim=1)
        post_fusion_1 = F.relu(self.post_fusion_layer_1(combined_features))
        post_fusion_2 = F.relu(self.post_fusion_layer_2(post_fusion_1))
        logits =self.classifier(post_fusion_2)
        return logits

class ADDEmotionNet(nn.Module):
    def __init__(self, face_input_size, audio_input_size, hidden_size, num_layers, dropout, num_classes):
        super(ADDEmotionNet, self).__init__()
        self.face_subnet = FaceSubNet(face_input_size, hidden_size, dropout)
        self.audio_subnet = AudioSubNet(audio_input_size, hidden_size, num_layers, dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)
        self.post_fusion_layer_1 = nn.Linear(hidden_size, hidden_size)
        self.post_fusion_layer_2 = nn.Linear(hidden_size, hidden_size)
        self.attention = Attention(hidden_size)

    def forward(self, face_x, audio_x):
        face_features = self.face_subnet(face_x)
        audio_features = self.audio_subnet(audio_x)
        face_features = self.attention(face_features)
        audio_features = self.attention(audio_features)
        # face_features = torch.mean(face_features, dim=1)
        # audio_features = torch.mean(audio_features, dim=1)
        combined_features = face_features *0.519 + audio_features * 0.481
        post_fusion_1 = F.relu(self.post_fusion_layer_1(combined_features))
        post_fusion_2 = F.relu(self.post_fusion_layer_2(post_fusion_1))
        logits =torch.sigmoid(self.classifier(post_fusion_2))
        return logits

class LATEEmotionNet(nn.Module):
    def __init__(self, face_input_size, audio_input_size, hidden_size, num_layers, dropout, num_classes):
        super(LATEEmotionNet, self).__init__()
        self.face_subnet = FaceSubNet(face_input_size, hidden_size, dropout)
        self.audio_subnet = AudioSubNet(audio_input_size, hidden_size, num_layers, dropout)
        self.classifier_1 = nn.Linear(hidden_size, num_classes)
        self.classifier_2 = nn.Linear(hidden_size, num_classes)
        self.post_fusion_layer_1 = nn.Linear(hidden_size, hidden_size)
        self.post_fusion_layer_2 = nn.Linear(hidden_size, hidden_size)
        self.attention = Attention(hidden_size)

    def forward(self, face_x, audio_x):
        face_features = self.face_subnet(face_x)
        audio_features = self.audio_subnet(audio_x)
        face_features = self.attention(face_features)
        audio_features = self.attention(audio_features)
        # face_features = torch.mean(face_features, dim=1)
        # audio_features = torch.mean(audio_features, dim=1)
        logits_face = self.classifier_1(face_features)
        logits_audio = self.classifier_2(audio_features)
        logits =torch.sigmoid(logits_face * 0.519 + logits_audio * 0.481)
        return logits

class DSEmotionNet(nn.Module):
    def __init__(self, face_input_size, audio_input_size, hidden_size, num_layers, dropout, num_classes):
        super(DSEmotionNet, self).__init__()
        self.face_subnet = FaceSubNet(face_input_size, hidden_size, num_layers, dropout)
        self.audio_subnet = AudioSubNet(audio_input_size, hidden_size,  dropout)
        self.classifier_1 = nn.Linear(hidden_size, num_classes)
        self.classifier_2 = nn.Linear(hidden_size, num_classes)
        self.attention = Attention(hidden_size)
        self.classes = num_classes

    def forward(self, face_x, audio_x):
        face_features = self.face_subnet(face_x)
        audio_features = self.audio_subnet(audio_x)
        # face_features = self.attention(face_features)
        # audio_features = self.attention(audio_features)
        face_features = torch.mean(face_features, dim=1)
        audio_features = torch.mean(audio_features, dim=1)
        logits_face =F.softplus(self.classifier_1(face_features))
        logits_audio = F.softplus(self.classifier_2(audio_features))
        diric_face = logits_face + 1
        diric_audio = logits_audio + 1
        alpha_a = self.DS_Combin_two(diric_face, diric_audio)
        # mean = torch.sum(alpha_a,dim=1,keepdim=True)/self.classes
        # logits = alpha_a - mean
        # logits = alpha_a / torch.sum(alpha_a, dim=1, keepdim=True)
        logits = alpha_a - 1
        return logits


    def DS_Combin_two(self,alpha1, alpha2):
        """
        :param alpha1: Dirichlet distribution parameters of view 1
        :param alpha2: Dirichlet distribution parameters of view 2
        :return: Combined Dirichlet distribution parameters
        """
        alpha = dict()
        alpha[0], alpha[1] = alpha1, alpha2
        b, S, E, u = dict(), dict(), dict(), dict()
        for v in range(2):
            S[v] = torch.sum(alpha[v], dim=1, keepdim=True)
            E[v] = alpha[v] - 1
            b[v] = E[v] / (S[v].expand(E[v].shape))
            u[v] = self.classes / S[v]

        # b^0 @ b^(0+1)
        bb = torch.bmm(b[0].view(-1, self.classes, 1), b[1].view(-1, 1, self.classes))
        # b^0 * u^1
        uv1_expand = u[1].expand(b[0].shape)
        bu = torch.mul(b[0], uv1_expand)
        # b^1 * u^0
        uv_expand = u[0].expand(b[0].shape)
        ub = torch.mul(b[1], uv_expand)
        # calculate C
        bb_sum = torch.sum(bb, dim=(1, 2), out=None)
        bb_diag = torch.diagonal(bb, dim1=-2, dim2=-1).sum(-1)
        # bb_diag1 = torch.diag(torch.mm(b[v], torch.transpose(b[v+1], 0, 1)))
        C = bb_sum - bb_diag

        # calculate b^a
        b_a = (torch.mul(b[0], b[1]) + bu + ub) / ((1 - C).view(-1, 1).expand(b[0].shape))
        # calculate u^a
        u_a = torch.mul(u[0], u[1]) / ((1 - C).view(-1, 1).expand(u[0].shape))

        # calculate new S
        S_a = self.classes / u_a
        # calculate new e_k
        e_a = torch.mul(b_a, S_a.expand(b_a.shape))
        alpha_a = e_a + 1
        return alpha_a


class Attention(nn.Module):
    def __init__(self, hidden_size):
        super(Attention, self).__init__()
        self.attention = nn.MultiheadAttention(hidden_size, num_heads=8)

    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)
        return attn_output.mean(dim=1)

