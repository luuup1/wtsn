import numpy as np

def generate_large_scale_flows(num_flows, seed=42):
    """
    生成支持动态缩放的大规模随机流（用于测试算法的高维组合求解能力）
    """
    np.random.seed(seed)
    flows = []
    periods = [1, 2, 3, 6]
    
    # 归一化缩放逻辑.以 10 流为基准。流数量增加多少倍，单包体积就缩小多少倍，保证总负载恒定
    scale_factor = 10 / num_flows 
    
    for i in range(num_flows):
        T = np.random.choice(periods)
        
        # 在基准时延 (0.15~0.25ms) 的基础上，乘以缩放因子
        delay_24g = np.random.uniform(0.15, 0.25) * scale_factor 
        
        # 5G 和 6G 频段速率更快，时延等比例缩小
        delay_5g = delay_24g * 0.65
        delay_6g = delay_24g * 0.55
        
        flows.append({"id": i, "T": int(T), "d": [delay_24g, delay_5g, delay_6g]})
        
    return flows

# 切换到 200 流的大规模数据集！
TABLE_3_FLOWS = generate_large_scale_flows(100)

CONFIG = {
    "hyper_period": 6,   
    "slot_unit": 1,      
    "num_slots": 6,      
    "num_links": 3,      
    "W": 0.8             
}