# envs/wtsn_env.py
import numpy as np
import math
from envs.flow_data import TABLE_3_FLOWS, CONFIG

class WTSNEnv:
    def __init__(self):
        self.flows = TABLE_3_FLOWS
        self.config = CONFIG
        self.num_flows = len(self.flows)
        # 奖励函数参数 (公式29) - 需在后续训练中微调
        self.delta = 1.0
        self.zeta = -5.0  # 惩罚项系数，让D_max越小，奖励呈指数升高
        self.mu = 5.0
        
    def step(self, action_matrix):
        """
        接收离散化后的动作，计算系统状态和奖励
        action_matrix: shape (num_flows, 2)，每行是一个流的 [link_idx, slot_offset]
        """
        # 初始化槽位占用矩阵 D_jk (3条链路, 6个时隙)，全0
        D_jk = np.zeros((self.config["num_links"], self.config["num_slots"]))
        
        is_valid = True
        
        # 遍历每个流，根据其周期将其安排进槽位
        for i, flow in enumerate(self.flows):
            link_idx = int(action_matrix[i][0])
            offset = int(action_matrix[i][1])
            
            period = flow["T"]
            delay = flow["d"][link_idx]
            
            # 约束检查 1: 截止时间约束 (d_j^i < T^i)
            if delay >= period:
                is_valid = False
                break
                
            # 约束检查 2: 动作越界保护 (偏移量必须小于周期)
            if offset >= period:
                offset = offset % period
            
            # 关键：等时性约束落实。
            # 如果超周期是 6ms，流周期是 2ms，偏移是 1，则它占用时隙 1, 3, 5
            current_slot = offset
            while current_slot < self.config["num_slots"]:
                D_jk[link_idx][current_slot] += delay
                
                # 约束检查 3: 可调度性约束 (容量不超 W)
                if D_jk[link_idx][current_slot] > self.config["W"]:
                    is_valid = False
                    break
                
                current_slot += period
                
            if not is_valid:
                break
                
        if not is_valid:
            # 动作不合法，给予巨大惩罚，且 D_max 设为无意义的高值
            return D_jk, -10.0, True, {"D_max": 99.9, "valid": False}
        else:
            # 动作合法，计算最大时隙占用 D_max 并给出奖励
            D_max = np.max(D_jk)
            # 奖励函数实现: r_t = delta * exp(zeta * D_max + mu)
            reward = self.delta * math.exp(self.zeta * D_max + self.mu)
            return D_jk, reward, False, {"D_max": D_max, "valid": True}
        
    # 请将这两个方法添加到 envs/wtsn_env.py 的 WTSNEnv 类中

    def reset(self):
        """
        回合重置：清空所有槽位占用，返回初始状态
        """
        self.current_D_jk = np.zeros((self.config["num_links"], self.config["num_slots"]))
        return self._get_state()

    def _get_state(self):
        """
        将物理参数转化为神经网络可以读取的 1D State Tensor
        """
        # 1. 提取所有流的周期 [T^i] (长度 10)
        periods = np.array([flow["T"] for flow in self.flows], dtype=np.float32)
        
        # 2. 提取当前槽位占用矩阵并展平 (长度 3 * 6 = 18)
        # 算法工程技巧：将 D_jk 除以阈值 W 进行归一化，更有利于神经网络收敛
        d_jk_flat = (self.current_D_jk / self.config["W"]).flatten()
        
        # 3. 拼接为 28 维状态向量
        state = np.concatenate([periods, d_jk_flat])
        return state