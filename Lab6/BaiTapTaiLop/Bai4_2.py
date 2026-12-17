# Bài 4.2. Thực hiện lại Bài 2 (Quản lý hàng tồn kho hàng tuần) bằng thuật toán Q-Learning
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Bai2 import (
    HOLDING_COST,
    ORDER_COST,
    SELLING_PRICE,
    actions,
    demand_prob,
    demand_values,
    gamma,
    max_capacity,
    states,
    valid_actions,
    value_iteration_inventory,
)


def step_inventory(s, a, rng):
    demand = int(rng.choice(demand_values, p=demand_prob))
    sold = min(s + a, demand)
    next_s = max(0, (s + a) - demand)
    reward = sold * SELLING_PRICE - ORDER_COST * a - HOLDING_COST * s
    return next_s, reward


# Huấn luyện Q-Learning chỉ chọn trong tập hành động hợp lệ (s + a <= max_capacity)
rng = np.random.default_rng(42)
Q = np.full((len(states), len(actions)), np.nan)
for s in states:
    for a in valid_actions(s):
        Q[s, a] = 0.0

alpha = 0.08
epsilon = 1.0
min_epsilon = 0.05
epsilon_decay = 0.9992
episodes = 8000
steps_per_ep = 25
ep_rewards = []

for _ in range(episodes):
    s = int(rng.choice(states))
    tot_r = 0.0
    for _ in range(steps_per_ep):
        valid = valid_actions(s)
        if rng.random() < epsilon:
            a = int(rng.choice(valid))
        else:
            a = max(valid, key=lambda act: Q[s, act])

        next_s, reward = step_inventory(s, a, rng)
        best_next = max(Q[next_s, act] for act in valid_actions(next_s))
        Q[s, a] += alpha * (reward + gamma * best_next - Q[s, a])
        tot_r += reward
        s = next_s

    ep_rewards.append(tot_r)
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

policy_q = [max(valid_actions(s), key=lambda act: Q[s, act]) for s in states]
max_q = [max(Q[s, act] for act in valid_actions(s)) for s in states]
V_mdp, policy_mdp = value_iteration_inventory()

print("BÀI 4.2: QUẢN LÝ HÀNG TỒN KHO HÀNG TUẦN VỚI Q-LEARNING")
df_q = pd.DataFrame(
    np.round(Q, 2),
    index=[f"Tồn {s}" for s in states],
    columns=[f"Đặt {a}" for a in actions],
)
print("\nBảng Q-table (NaN là hành động vượt sức chứa kho):")
print(df_q)

df_cmp = pd.DataFrame(
    {
        "TonKho": states,
        "V_MDP": np.round(V_mdp, 2),
        "max_Q": np.round(max_q, 2),
        "DatHang_MDP": policy_mdp,
        "DatHang_QLearning": policy_q,
    }
)
print("\nĐối chiếu kết quả giữa Value Iteration (Bài 2) và Q-Learning:")
print(df_cmp.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
x_idx = np.arange(len(states))
axes[0].bar(x_idx - 0.18, V_mdp, width=0.35, label="V*(s) - Value Iteration", color="#42a5f5")
axes[0].bar(x_idx + 0.18, max_q, width=0.35, label="max Q(s,a) - Q-Learning", color="#ffa726")
axes[0].set_xticks(x_idx)
axes[0].set_xticklabels(states)
axes[0].set_xlabel("Tồn kho đầu tuần")
axes[0].set_ylabel("Giá trị kỳ vọng")
axes[0].set_title("So sánh V*(s) và max Q(s,a) cho bài toán kho hàng")
axes[0].legend()
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

axes[1].plot(pd.Series(ep_rewards).rolling(150, min_periods=1).mean(), color="#2e7d32", linewidth=2)
axes[1].set_xlabel("Tập huấn luyện (Episode)")
axes[1].set_ylabel("Tổng lợi nhuận 25 tuần")
axes[1].set_title("Quá trình học của Q-Learning (trung bình trượt 150 tập)")
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()
