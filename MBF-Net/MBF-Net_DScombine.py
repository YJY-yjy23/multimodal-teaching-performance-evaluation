import torch
import torch.nn as nn
import torch.optim as optim



class LRnet_DScombine(nn.Module):
    def __init__(self, lstm_model, resnet_model, num_classes=5):
        super(LRnet_DScombine, self).__init__()
        self.lstm_model = lstm_model
        self.resnet_model = resnet_model
        self.fc = nn.Linear(num_classes, num_classes)  # 最后的分类层
        self.classes = num_classes

    def forward(self, skeleton_data, image_data):
        # 通过LSTM处理骨骼数据
        lstm_output = self.lstm_model(skeleton_data)

        # 通过ResNet处理图片数据
        resnet_output = self.resnet_model(image_data)
        diric_face = lstm_output + 1
        diric_audio = resnet_output + 1
        alpha_a = self.DS_Combin_two(diric_face, diric_audio)
        # 将两个输出相加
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

