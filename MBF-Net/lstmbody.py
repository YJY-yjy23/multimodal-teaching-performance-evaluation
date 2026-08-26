import torch
import torch.nn as nn
import torch.nn.functional as F

class SubNet(nn.Module):
    def __init__(self, in_size, hidden_size, num_layers, dropout):
        super(SubNet, self).__init__()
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

class BodyLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, dropout, num_classes):
        super(BodyLSTM, self).__init__()
        self.subnet = SubNet(input_size, hidden_size, num_layers, dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        features = self.subnet(x)
        features = torch.mean(features, dim=1)  # 对seq_len维度取平均
        logits = self.classifier(features)
        return logits


