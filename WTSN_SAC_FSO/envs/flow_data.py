import numpy as np

def generate_large_scale_flows(num_flows=100):
    """
    还原论文中的 Random Set 数据集，随机生成多周期、小尺寸的大规模流
    """
    np.random.seed(42) # 固定随机种子
    flows = []
    periods = [1, 2, 3, 6] # 对应原论文中 T=6 的约数周期
    
    for i in range(num_flows):
        T = np.random.choice(periods)
        
        # 模拟工业现场高并发下的小体积控制包，2.4GHz 链路时延约 0.02-0.05 ms
        delay_24g = np.random.uniform(0.02, 0.05)
        # 5GHz 和 6GHz 频段传输速率更快，时延更低
        delay_5g = delay_24g * 0.65 + np.random.uniform(-0.002, 0.002)
        delay_6g = delay_24g * 0.55 + np.random.uniform(-0.002, 0.002)
        
        flows.append({
            "id": i,
            "T": int(T),
            "d": [delay_24g, delay_5g, delay_6g]
        })
    return flows

# 切换到 100 流的大规模数据集！
TABLE_3_FLOWS = generate_large_scale_flows(100)

CONFIG = {
    "hyper_period": 6,   
    "slot_unit": 1,      
    "num_slots": 6,      
    "num_links": 3,      
    "W": 0.8             # 依然保持严苛的 0.8ms 约束不变
}