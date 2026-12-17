# Bài 2. Quản lý hàng tồn kho hàng tuần bằng MDP (Value Iteration & Policy Iteration)
# Yêu cầu:
# 1. Mô hình hóa bài toán tồn kho hàng tuần dưới dạng MDP (có giới hạn sức chứa kho).
# 2. Sử dụng Value Iteration hoặc Policy Iteration để tìm chính sách đặt hàng tối ưu mỗi tuần.
# 3. Viết mã Python mô phỏng hoạt động kho hàng theo chính sách tìm được.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. Cấu hình kho hàng tuần
max_capacity = 4
states = list(range(max_capacity + 1))   # Tồn kho đầu tuần: 0..4
actions = list(range(max_capacity + 1))  # Lượng đặt thêm: 0..4 (ràng buộc s + a <= 4)
gamma = 0.9
demand_values = [0, 1, 2, 3]
demand_prob = [0.1, 0.3, 0.4, 0.2]       # Phân phối nhu cầu hàng tuần

ORDER_COST = 1.5
HOLDING_COST = 0.5
SELLING_PRICE = 3.0


def valid_actions(s):
    return [a for a in actions if s + a <= max_capacity]


def get_reward_inventory(s, a):
    """Lợi nhuận kỳ vọng trong tuần khi tồn đầu tuần là s và đặt thêm a."""
    expected_reward = -ORDER_COST * a - HOLDING_COST * s
    for demand, prob in zip(demand_values, demand_prob):
        sold = min(s + a, demand)
        expected_reward += prob * (sold * SELLING_PRICE)
    return expected_reward


def transition_inventory(s, a):
    """Xác suất tồn kho đầu tuần kế tiếp P(s' | s, a)."""
    next_probs = np.zeros(len(states))
    for demand, prob in zip(demand_values, demand_prob):
        new_stock = max(0, (s + a) - demand)
        next_probs[new_stock] += prob
    return next_probs


# 2. Giải MDP bằng Value Iteration
def value_iteration_inventory(theta=1e-6):
    V = np.zeros(len(states))
    policy = np.zeros(len(states), dtype=int)

    while True:
        delta = 0.0
        for s in states:
            v_old = V[s]
            best_val = -float("inf")
            best_a = 0
            for a in valid_actions(s):
                prob = transition_inventory(s, a)
                val = get_reward_inventory(s, a) + gamma * float(np.sum(prob * V))
                if val > best_val:
                    best_val = val
                    best_a = a
            V[s] = best_val
            policy[s] = best_a
            delta = max(delta, abs(v_old - V[s]))
        if delta < theta:
            break
    return V, policy


# 3. Mô phỏng vận hành kho hàng qua 12 tuần liên tiếp
def simulate_weeks(policy, n_weeks=12, start_stock=0, seed=42):
    rng = np.random.default_rng(seed)
    s = start_stock
    records = []
    for week in range(1, n_weeks + 1):
        a = int(policy[s])
        demand = int(rng.choice(demand_values, p=demand_prob))
        available = s + a
        sold = min(available, demand)
        next_s = max(0, available - demand)
        profit = sold * SELLING_PRICE - ORDER_COST * a - HOLDING_COST * s
        records.append(
            {
                "Tuan": week,
                "TonDau": s,
                "DatThem": a,
                "NhuCau": demand,
                "BanDuoc": sold,
                "TonCuoi": next_s,
                "LoiNhuan": round(profit, 2),
            }
        )
        s = next_s
    return pd.DataFrame(records)


if __name__ == "__main__":
    V_inv, policy_inv = value_iteration_inventory()

    print("BÀI 2: QUẢN LÝ HÀNG TỒN KHO HÀNG TUẦN (VALUE ITERATION)")
    print("Bảng giá trị tối ưu và chính sách đặt hàng:")
    for s in states:
        print(f"  Tồn kho đầu tuần {s} đơn vị -> V*({s}) = {V_inv[s]:6.2f} | Đặt thêm: {policy_inv[s]} đơn vị")

    df_sim = simulate_weeks(policy_inv, n_weeks=12, start_stock=0, seed=42)
    print("\nMô phỏng vận hành kho hàng trong 12 tuần:")
    print(df_sim.to_string(index=False))
    print(f"Tổng lợi nhuận 12 tuần: {df_sim['LoiNhuan'].sum():.2f} (Trung bình {df_sim['LoiNhuan'].mean():.2f}/tuần)")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar(states, V_inv, color="#42a5f5", edgecolor="k", label="V*(s)")
    axes[0].plot(states, policy_inv, color="#d32f2f", marker="o", linewidth=2, label="Lượng đặt π*(s)")
    axes[0].set_xticks(states)
    axes[0].set_xlabel("Tồn kho đầu tuần (đơn vị)")
    axes[0].set_ylabel("Giá trị")
    axes[0].set_title("Hàm giá trị V*(s) và lượng đặt hàng tối ưu")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(df_sim["Tuan"], df_sim["TonDau"], marker="s", label="Tồn đầu tuần")
    axes[1].plot(df_sim["Tuan"], df_sim["DatThem"], marker="^", label="Đặt thêm")
    axes[1].plot(df_sim["Tuan"], df_sim["LoiNhuan"], marker="o", linewidth=2, label="Lợi nhuận tuần")
    axes[1].set_xticks(df_sim["Tuan"])
    axes[1].set_xlabel("Tuần")
    axes[1].set_ylabel("Đơn vị / Lợi nhuận")
    axes[1].set_title("Diễn biến mô phỏng kho hàng trong 12 tuần")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()
