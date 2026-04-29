# agents/action_mapper.py
import torch

class ActionMapper:
    def __init__(self, num_links):
        self.num_links = num_links

    def map_action(self, continuous_action, flows_data):
        """
        将 Actor 网络输出的连续变量 [0, 1] 映射为离散的 (链路索引, 时隙偏移)
        continuous_action: shape (batch_size, num_flows, 2)
                           最后一维的 0 代表链路选择参数，1 代表时隙选择参数
        flows_data: 包含每个流周期信息的列表
        
        返回: mapped_action: shape (batch_size, num_flows, 2)，内容为整数类型的索引
        """
        batch_size = continuous_action.shape[0]
        num_flows = continuous_action.shape[1]
        
        # 创建一个空张量用于存放映射后的离散动作
        mapped_action = torch.zeros((batch_size, num_flows, 2), dtype=torch.int32)
        
        # 1. 提取链路参数并映射 (对应论文中的 u^i)
        # 将 [0, 1] 映射到 [0, num_links - 1]
        link_probs = continuous_action[:, :, 0]
        # 使用 floor 并且截断到上限，防止 1.0 时越界
        link_indices = torch.floor(link_probs * self.num_links).int()
        link_indices = torch.clamp(link_indices, min=0, max=self.num_links - 1)
        mapped_action[:, :, 0] = link_indices
        
        # 2. 提取时隙参数并映射 (对应论文中的 q^i)
        # 每个流的周期 T^i 不同，需要在循环中处理
        slot_probs = continuous_action[:, :, 1]
        for i in range(num_flows):
            period = flows_data[i]["T"]
            # 将 [0, 1] 映射到 [0, period - 1]
            slot_idx = torch.floor(slot_probs[:, i] * period).int()
            slot_idx = torch.clamp(slot_idx, min=0, max=period - 1)
            mapped_action[:, i, 1] = slot_idx
            
        return mapped_action