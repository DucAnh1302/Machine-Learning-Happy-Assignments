# Bài 2. Lập kế hoạch sản xuất tối ưu trong 3 tháng tới bằng MDP và Policy Iteration
# Yêu cầu:
# 1. Mô hình hóa bài toán lập kế hoạch sản xuất hàng tháng theo MDP (tồn kho, lượng sản xuất, nhu cầu thị trường).
# 2. Sử dụng thuật toán Policy Iteration để tìm chính sách sản xuất tối ưu.
# 3. Đánh giá chính sách tối ưu cho kế hoạch 3 tháng tới và trực quan hóa kết quả.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

max_inventory = 5
states = list(range(max_inventory + 1))   # Tồn kho đầu tháng: 0..5
actions = list(range(max_inventory + 1))  # Lượng sản xuất trong tháng: 0..5
gamma = 0.95

# Nhu cầu thị trường mỗi tháng: Thấp (1), Trung bình (3), Cao (5)
demand_scenarios = [
    {"name": "Thấp", "demand": 1, "prob": 0.3},
    {"name": "Trung bình", "demand": 3, "prob": 0.5},
    {"name": "Cao", "demand": 5, "prob": 0.2},
]

PRODUCTION_COST = 2.0
HOLDING_COST = 0.5
SELLING_PRICE = 5.0


def valid_actions(s):
    return [a for a in actions if s + a <= max_inventory]


def get_transition_and_reward(s, a):
    """Trả về lợi nhuận kỳ vọng tháng hiện tại và phân phối xác suất tồn kho cuối tháng."""
    if s + a > max_inventory:
        return -9999.0, {s: 1.0}

    expected_reward = 0.0
    next_state_probs = {}

    for sc in demand_scenarios:
        demand = sc["demand"]
        prob = sc["prob"]
        available = s + a
        sold = min(available, demand)
        ending_inv = max(0, available - demand)

        profit = sold * SELLING_PRICE - a * PRODUCTION_COST - ending_inv * HOLDING_COST
        expected_reward += prob * profit
        next_state_probs[ending_inv] = next_state_probs.get(ending_inv, 0.0) + prob

    return expected_reward, next_state_probs


def policy_evaluation(policy, V, gamma=0.95, theta=1e-6):
    """Đánh giá hàm giá trị V^π(s) cho chính sách hiện tại."""
    while True:
        delta = 0.0
        for s in states:
            old_v = V[s]
            reward, next_probs = get_transition_and_reward(s, policy[s])
            V[s] = reward + gamma * sum(prob * V[next_s] for next_s, prob in next_probs.items())
            delta = max(delta, abs(old_v - V[s]))
        if delta < theta:
            break
    return V


def policy_iteration(gamma=0.95):
    """Lặp đánh giá và cải thiện chính sách cho tới khi policy_stable = True."""
    policy = {s: 0 for s in states}
    V = {s: 0.0 for s in states}
    step_count = 0

    while True:
        step_count += 1
        V = policy_evaluation(policy, V, gamma=gamma)
        policy_stable = True

        for s in states:
            old_action = policy[s]
            best_action = old_action
            max_value = -float("inf")

            for a in valid_actions(s):
                reward, next_probs = get_transition_and_reward(s, a)
                val = reward + gamma * sum(prob * V[next_s] for next_s, prob in next_probs.items())
                if val > max_value + 1e-9:
                    max_value = val
                    best_action = a

            policy[s] = best_action
            if old_action != best_action:
                policy_stable = False

        if policy_stable:
            break

    return V, policy, step_count


def expected_profit_3_months(policy):
    """Tính chính xác tổng lợi nhuận kỳ vọng không chiết khấu trong 3 tháng tới cho từng mức tồn kho đầu kỳ."""
    V_step = {s: 0.0 for s in states}
    for _ in range(3):
        V_next = {}
        for s in states:
            r, next_probs = get_transition_and_reward(s, policy[s])
            V_next[s] = r + sum(prob * V_step[ns] for ns, prob in next_probs.items())
        V_step = V_next
    return V_step


def simulate_3_months(start_stock, policy, rng):
    """Mô phỏng chi tiết kế hoạch sản xuất trong 3 tháng liên tiếp."""
    demands = [sc["demand"] for sc in demand_scenarios]
    probs = [sc["prob"] for sc in demand_scenarios]
    s = start_stock
    rows = []
    for month in range(1, 4):
        a = policy[s]
        demand = int(rng.choice(demands, p=probs))
        available = s + a
        sold = min(available, demand)
        end_inv = max(0, available - demand)
        profit = sold * SELLING_PRICE - a * PRODUCTION_COST - end_inv * HOLDING_COST
        rows.append(
            {
                "Thang": month,
                "TonDauThang": s,
                "SanXuat": a,
                "NhuCauThiTruong": demand,
                "BanDuoc": sold,
                "TonCuoiThang": end_inv,
                "LoiNhuan": round(profit, 2),
            }
        )
        s = end_inv
    return pd.DataFrame(rows)


if __name__ == "__main__":
    V_opt, policy_opt, n_sweeps = policy_iteration(gamma=gamma)
    profit_3m = expected_profit_3_months(policy_opt)

    print(f"BÀI 2: LẬP KẾ HOẠCH SẢN XUẤT TỐI ƯU (POLICY ITERATION - hội tụ sau {n_sweeps} vòng cải thiện)")
    df_policy = pd.DataFrame(
        [
            {
                "TonKhoDauThang": s,
                "SanXuatToiUu": policy_opt[s],
                "MucHangSanCo (s+a)": s + policy_opt[s],
                "V_DaiHan": round(V_opt[s], 2),
                "LoiNhuanKyVong_3Thang": round(profit_3m[s], 2),
            }
            for s in states
        ]
    )
    print("\nBảng chính sách sản xuất tối ưu và lợi nhuận kỳ vọng:")
    print(df_policy.to_string(index=False))

    rng = np.random.default_rng(42)
    df_sim = simulate_3_months(start_stock=1, policy=policy_opt, rng=rng)
    print("\nMô phỏng kế hoạch sản xuất 3 tháng tới (bắt đầu từ tồn kho = 1):")
    print(df_sim.to_string(index=False))
    print(f"Tổng lợi nhuận thực tế đợt mô phỏng 3 tháng: {df_sim['LoiNhuan'].sum():.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    axes[0].bar(states, [policy_opt[s] for s in states], color="#42a5f5", edgecolor="k", label="Sản xuất thêm π*(s)")
    axes[0].plot(states, [s + policy_opt[s] for s in states], color="#d32f2f", marker="o", linewidth=2, label="Tổng hàng sẵn có (s + a)")
    axes[0].set_xticks(states)
    axes[0].set_yticks(range(0, max_inventory + 2))
    axes[0].set_xlabel("Tồn kho đầu tháng")
    axes[0].set_ylabel("Số lượng sản phẩm")
    axes[0].set_title("Chính sách sản xuất tối ưu (Order-up-to level)")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].plot(states, [V_opt[s] for s in states], marker="s", linewidth=2, color="#2e7d32", label="Giá trị dài hạn V*(s)")
    axes[1].plot(states, [profit_3m[s] for s in states], marker="o", linewidth=2, color="#ef6c00", label="Lợi nhuận kỳ vọng 3 tháng")
    axes[1].set_xticks(states)
    axes[1].set_xlabel("Tồn kho đầu tháng")
    axes[1].set_ylabel("Lợi nhuận quy đổi")
    axes[1].set_title("Đánh giá lợi nhuận kỳ vọng theo mức tồn kho đầu kỳ")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()
