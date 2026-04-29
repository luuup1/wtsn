import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# 1. 物理隔离：直接硬编码论文 Table 3 的原始 10 流数据，防止被环境里的 100 流数据污染
TABLE_3_FLOWS = [
    {"id": 0, "T": 1, "d": [0.255, 0.159, 0.147]},
    {"id": 1, "T": 2, "d": [0.375, 0.231, 0.213]},
    {"id": 2, "T": 3, "d": [0.175, 0.143, 0.139]},
    {"id": 3, "T": 6, "d": [0.255, 0.159, 0.147]},
    {"id": 4, "T": 2, "d": [0.255, 0.207, 0.201]},
    {"id": 5, "T": 3, "d": [0.315, 0.219, 0.207]},
    {"id": 6, "T": 1, "d": [0.415, 0.287, 0.271]},
    {"id": 7, "T": 6, "d": [0.255, 0.207, 0.201]},
    {"id": 8, "T": 1, "d": [0.175, 0.143, 0.139]},
    {"id": 9, "T": 2, "d": [0.375, 0.231, 0.213]},
]

def draw_gantt_chart_fixed():
    print("=== 开始绘制 WTSN 多链路调度甘特图 (修复版) ===")
    
    # 论文 6.2 节给出的全局最优解 (0.487 ms)
    optimal_actions = [
        [2, 0], [1, 0], [1, 0], [2, 0], [2, 1], 
        [1, 1], [0, 0], [2, 4], [2, 0], [1, 1]
    ]
    
    # 初始化画布，将长宽比拉长，模仿原论文 Fig 7
    fig, ax = plt.subplots(figsize=(14, 4))
    
    # 提取好看的马卡龙色系（10种不同颜色）
    colors = plt.cm.Set3(np.linspace(0, 1, 10))
    
    # 绘制坐标轴
    ax.set_xlim(0, 6)
    ax.set_ylim(-0.5, 2.5)
    ax.set_yticks([0, 1, 2])
    # 注意：Y轴顺序倒过来，上面是Link 1，下面是Link 3 (对应数组索引0,1,2)
    ax.set_yticklabels(['link $L_3$ (6GHz)', 'link $L_2$ (5GHz)', 'link $L_1$ (2.4GHz)'])
    
    # 画时隙分割线
    # 画柔和的灰色虚线作为时隙分割线，模仿论文风格
    for i in range(7):
        ax.axvline(x=i, color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
        
    # 恢复底部的 X 轴线，让它看起来像个正常的时间轴
    ax.spines['bottom'].set_visible(True)
    ax.set_xlabel('Time (ms)', fontsize=12)
    ax.set_xticks(range(7)) # 设置 X 轴刻度 0 到 6
    
    # 核心修复点：追踪每个链路、每个时隙当前的已被占用的时间偏移
    # 形状 (3, 6) 代表 3 条链路，6 个时隙
    slot_usage = np.zeros((3, 6))
    
    legend_added = [False] * 10
    
    # 遍历最优动作，安排排班
    for flow_idx, action in enumerate(optimal_actions):
        link_idx = int(action[0])
        offset = int(action[1])
        
        flow = TABLE_3_FLOWS[flow_idx]
        period = flow["T"]
        delay = flow["d"][link_idx]
        
        current_slot = offset
        while current_slot < 6:
            # 起始 X 坐标 = 当前时隙基准 (如 1.0) + 该时隙已被别人占用的时间
            start_x = current_slot + slot_usage[link_idx][current_slot]
            
            plot_y = 2 - link_idx
            
            rect = patches.Rectangle(
                (start_x, plot_y - 0.2),  # 左下角坐标
                delay,                    # 宽度 (传输时延)
                0.4,                      # 高度
                facecolor=colors[flow_idx],
                edgecolor='black',
                linewidth=1,
                label=f'flow {flow_idx+1}' if not legend_added[flow_idx] else ""
            )
            ax.add_patch(rect)
            
            # 在块中心写上流的编号
            ax.text(start_x + delay/2, plot_y, str(flow_idx+1), 
                    ha='center', va='center', color='black', fontweight='bold', fontsize=9)
            
            legend_added[flow_idx] = True
            
            # 更新该时隙的占用时间！这样下一个分配到同时隙的流就会往后排
            slot_usage[link_idx][current_slot] += delay
            
            current_slot += period

    # ---------------- 替换坐标轴美化部分的代码 ----------------
    # 去掉所有默认的外边框，因为我们要自己画局部的轴
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    
    # 隐藏默认的全局刻度和底部数字
    ax.tick_params(axis='both', which='both', length=0, labelbottom=False)

    # 完美复刻论文 Fig.7：为每条链路单独画一条带有 0~6 刻度的时间轴
    for link_idx in range(3):
        plot_y = 2 - link_idx
        base_y = plot_y - 0.25 # 时间轴的高度正好在色块下方
        
        # 1. 画一条贯穿的黑线 (模拟时间轴箭头)
        ax.plot([0, 6.2], [base_y, base_y], color='black', linewidth=1.5)
        
        # 2. 画每条线上的 0~6 刻度短线和数字
        for x_tick in range(7):
            ax.plot([x_tick, x_tick], [base_y, base_y - 0.05], color='black', linewidth=1.5)
            # 在刻度下方标上数字
            ax.text(x_tick, base_y - 0.15, str(x_tick), ha='center', va='center', fontsize=10)
            
        # 3. 在每条时间轴的末尾加上 ms 单位
        ax.text(6.3, base_y, "ms", ha='left', va='center', fontsize=11, fontweight='bold')

    # 将图例放在底部，横向排列
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=10, frameon=True)
    # --------------------------------------------------------
    
    plt.tight_layout()
    plt.savefig("WTSN_Gantt_Chart_Fixed.png", dpi=300, bbox_inches='tight')
    print("\n[*] 甘特图已保存为 WTSN_Gantt_Chart_Fixed.png！")
    
    # 打印最终 D_max 验证
    print(f"[*] 计算得出的理论最大槽位占用 (D_max): {np.max(slot_usage):.3f} ms")
    
    plt.show()

if __name__ == "__main__":
    draw_gantt_chart_fixed()