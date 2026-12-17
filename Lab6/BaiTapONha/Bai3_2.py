# Bài 3.2. Thực hiện lại Bài 2 (Lập kế hoạch sản xuất tối ưu) với thuật toán Q-Learning
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Bai2 import (
    HOLDING_COST,
    PRODUCTION_COST,
    SELLING_PRICE,
    actions,
    demand_scenarios,
    gamma,
    max_inventory,
    policy_iteration,
    simulate_3_months,
    states,
    valid_actions,
)


def step_production(s, a, rng):
    """Lấy mẫu ngẫu nhiên nhu cầu thị trường của tháng và trả về (tồn kho cuối tháng, lợi nhuận)."""
    demands = [d["demand"] for d in demand_scenarios]
    probs = [d["prob"] for d in demand_scenarios]
    demand = int(rng.choice(demands, p=probs))

    available = s + a
    sold = min(available, demand)
    ending_inventory = max(0, available - demand)
    profit = sold * SELLING_PRICE - a * PRODUCTION_COST - ending_inventory * HOLDING_COST
    return ending_inventory, profit


def q_learning_production(
    episodes=15000,
    alpha=0.06,
    gamma=0.95,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay=0.9996,
    steps_per_ep=24,
    seed=42,
):
    rng = np.random.default_rng(seed)
    Q = {s: {a: (0.0 if a in valid_actions(s) else np.nan) for a in actions} for s in states}
    epsilon = epsilon_start
    ep_rewards = []

    for _ in range(episodes):
        current = int(rng.choice(states))
        tot_r = 0.0

        for _ in range(steps_per_ep):
            valid = valid_actions(current)
            if rng.random() < epsilon:
                action = int(rng.choice(valid))
            else:
                action = max(valid, key=lambda act: Q[current][act])

            next_state, reward = step_production(current, action, rng)
            best_next = max(Q[next_state][act] for act in valid_actions(next_state))
            Q[current][action] += alpha * (reward + gamma * best_next - Q[current][action])

            tot_r += reward
            current = next_state

        ep_rewards.append(tot_r)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

    policy = {s: max(valid_actions(s), key=lambda act: Q[s][act]) for s in states}
    return Q, policy, ep_rewards


if __name__ == "__main__":
    Q_opt, policy_q, ep_rewards = q_learning_production()
    V_mdp, policy_mdp, _ = policy_iteration(gamma=gamma)

    print("BÀI 3.2: LẬP KẾ HOẠCH SẢN XUẤT TỐI ƯU (Q-LEARNING)")
    df_q = pd.DataFrame(
        {f"SX_{a}": [round(Q_opt[s][a], 2) if not np.isnan(Q_opt[s][a]) else np.nan for s in states] for a in actions},
        index=[f"Tồn_{s}" for s in states],
    )
    print("\nBảng Q-table học được (NaN là mức sản xuất vượt sức chứa kho = 5):")
    print(df_q)

    max_q_vals = [max(Q_opt[s][a] for a in valid_actions(s)) for s in states]
    df_cmp = pd.DataFrame(
        {
            "TonKhoDauThang": states,
            "V_PolicyIteration": [round(V_mdp[s], 2) for s in states],
            "max_Q_QLearning": [round(v, 2) for v in max_q_vals],
            "SX_PolicyIteration": [policy_mdp[s] for s in states],
            "SX_QLearning": [policy_q[s] for s in states],
        }
    )
    print("\nĐối chiếu kết quả giữa Policy Iteration (Bài 2) và Q-Learning:")
    print(df_cmp.to_string(index=False))

    rng_eval = np.random.default_rng(42)
    df_sim = simulate_3_months(start_stock=1, policy=policy_q, rng=rng_eval)
    print("\nMô phỏng kế hoạch sản xuất 3 tháng theo chính sách Q-Learning (tồn đầu = 1):")
    print(df_sim.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
    x_idx = np.arange(len(states))
    axes[0].bar(x_idx - 0.18, [V_mdp[s] for s in states], width=0.35, label="V*(s) - Policy Iteration", color="#42a5f5")
    axes[0].bar(x_idx + 0.18, max_q_vals, width=0.35, label="max Q(s,a) - Q-Learning", color="#66bb6a")
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(states)
    axes[0].set_xlabel("Tồn kho đầu tháng")
    axes[0].set_ylabel("Giá trị lợi nhuận kỳ vọng")
    axes[0].set_title("So sánh Policy Iteration và Q-Learning")
    axes[0].legend()
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].plot(pd.Series(ep_rewards).rolling(200, min_periods=1).mean(), color="#ef6c00", linewidth=2)
    axes[1].set_xlabel("Tập huấn luyện (Episode)")
    axes[1].set_ylabel("Tổng lợi nhuận 24 tháng")
    axes[1].set_title("Quá trình hội tụ của Q-Learning (trung bình trượt 200 tập)")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()
