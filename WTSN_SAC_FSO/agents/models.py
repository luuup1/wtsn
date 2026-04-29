# agents/models.py
import torch
import torch.nn as nn
import torch.nn.functional as F

# 将这段代码替换 agents/models.py 中的 ActorNetwork
import math
from torch.distributions import Normal

class ActorNetwork(nn.Module):
    def __init__(self, state_dim, num_flows):
        super(ActorNetwork, self).__init__()
        self.action_dim = num_flows * 2 
        
        # 共享特征层
        self.fc1 = nn.Linear(state_dim, 192)
        
        # SAC 专属：输出均值 (mean) 和 对数标准差 (log_std)
        self.mean_layer = nn.Linear(192, self.action_dim)
        self.log_std_layer = nn.Linear(192, self.action_dim)
        
    def forward(self, state):
        x = F.relu(self.fc1(state))
        
        mean = self.mean_layer(x)
        # 限制 log_std 的范围，防止梯度爆炸或极小值
        log_std = self.log_std_layer(x).clamp(-20, 2)
        std = log_std.exp()
        
        # 构造高斯分布并采样 (重参数化技巧 rsample)
        normal = Normal(mean, std)
        x_t = normal.rsample()  
        
        # 用 Tanh 将输出压缩到 [-1, 1]，然后通过公式 y = (x+1)/2 映射到 [0, 1]
        y_t = torch.tanh(x_t)
        action_flat = (y_t + 1.0) / 2.0 
        
        # 计算对数概率 log_prob (用于后续计算熵)
        log_prob = normal.log_prob(x_t)
        # 修正 Tanh 和平移缩放带来的概率密度变化
        log_prob -= torch.log(1 - y_t.pow(2) + 1e-6)
        log_prob -= math.log(0.5) 
        log_prob = log_prob.sum(dim=1, keepdim=True)
        
        # Reshape 为 Mapper 容易处理的矩阵
        batch_size = state.shape[0] if state.dim() > 1 else 1
        action_matrix = action_flat.view(batch_size, -1, 2)
        
        return action_matrix, log_prob

    def get_action(self, state):
        # 推理阶段直接调用，不需要梯度
        action_matrix, _ = self.forward(state)
        return action_matrix

class CriticNetwork(nn.Module):
    def __init__(self, state_dim, num_flows):
        super(CriticNetwork, self).__init__()
        self.action_dim = num_flows * 2
        
        # 双 Q 网络 (Twin Q-Networks)，常用于 SAC 缓解过估计
        # Q1 Architecture
        self.q1_fc1 = nn.Linear(state_dim + self.action_dim, 192)
        self.q1_out = nn.Linear(192, 1)
        
        # Q2 Architecture
        self.q2_fc1 = nn.Linear(state_dim + self.action_dim, 192)
        self.q2_out = nn.Linear(192, 1)
        
    def forward(self, state, action):
        # SAC 的 Critic 需要把 State 和 Action 拼接起来一起评估
        # action 可能是 [batch, num_flows, 2]，需要展平
        batch_size = state.shape[0] if state.dim() > 1 else 1
        action_flat = action.view(batch_size, -1)
        
        sa = torch.cat([state, action_flat], dim=1)
        
        q1 = F.relu(self.q1_fc1(sa))
        q1 = self.q1_out(q1)
        
        q2 = F.relu(self.q2_fc1(sa))
        q2 = self.q2_out(q2)
        
        return q1, q2