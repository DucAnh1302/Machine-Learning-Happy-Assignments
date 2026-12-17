# Bài 4.1. Thực hiện lại Bài 1 (Tối ưu lộ trình xe giao hàng) bằng thuật toán Q-Learning
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Bai1 import actions, gamma, get_transitions, path_names, states, station_names, value_iteration_delivery


def step_delivery(s, a, rng):
    if s == 4:
        return 4, 0.0, True
    candidates = get_transitions(s, a)
    probs = [item[1] for item in candidates]
    idx = int(rng.choice(len(candidates), p=probs))
    next_s, _, reward = candidates[idx]
    return next_s, reward, (next_s == 4)


# Huấn luyện Q-Learning không cần biết trước xác suất tắc đường
rng = np.random.default_rng(42)
Q = np.zeros((len(states), len(actions)))
alpha = 0.08
epsilon = 1.0
min_epsilon = 0.05
epsilon_decay = 0.9985
episodes = 5000
ep_rewards = []

for _ in range(episodes):
    s = 0
    tot_r = 0.0
    for _ in range(40):
        if rng.random() < epsilon:
            a = int(rng.integers(len(actions)))
        else:
            a = int(np.argmax(Q[s]))

        next_s, reward, done = step_delivery(s, a, rng)
        target = reward if done else reward + gamma * float(np.max(Q[next_s]))
        Q[s, a] += alpha * (target - Q[s, a])
        tot_r += reward
        s = next_s
        if done:
            break
    ep_rewards.append(tot_r)
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

policy_q = np.argmax(Q, axis=1)
V_mdp, policy_mdp = value_iteration_delivery(gamma=gamma)

print("BÀI 4.1: TỐI ƯU LỘ TRÌNH XE GIAO HÀNG VỚI Q-LEARNING")
df_q = pd.DataFrame(
    np.round(Q[:4], 2),
    index=[f"Trạm {station_names[s]}" for s in range(4)],
    columns=[path_names[a] for a in actions],
)
print("\nBảng Q-table học được tại 4 trạm xuất phát/trung gian:")
print(df_q)

print("\nĐối chiếu Q-Learning với nghiệm chuẩn Value Iteration (Bài 1):")
rows = []
for s in range(4):
    rows.append(
        {
            "Tram": station_names[s],
            "V_MDP": round(V_mdp[s], 2),
            "max_Q": round(float(np.max(Q[s])), 2),
            "ChinhSach_MDP": path_names[policy_mdp[s]],
            "ChinhSach_QLearning": path_names[policy_q[s]],
        }
    )
print(pd.DataFrame(rows).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))
x_idx = np.arange(4)
axes[0].bar(x_idx - 0.18, V_mdp[:4], width=0.35, label="V*(s) - Value Iteration", color="#42a5f5")
axes[0].bar(x_idx + 0.18, np.max(Q[:4], axis=1), width=0.35, label="max Q(s,a) - Q-Learning", color="#66bb6a")
axes[0].set_xticks(x_idx)
axes[0].set_xticklabels([station_names[s] for s in range(4)])
axes[0].set_title("So sánh giá trị trạng thái: MDP vs Q-Learning")
axes[0].set_xlabel("Trạm")
axes[0].set_ylabel("Giá trị kỳ vọng")
axes[0].legend()
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

axes[1].plot(pd.Series(ep_rewards).rolling(100, min_periods=1).mean(), color="#d32f2f", linewidth=2)
axes[1].set_title("Đường trung bình trượt tổng thưởng (cửa sổ 100 chuyến)")
axes[1].set_xlabel("Chuyến huấn luyện (Episode)")
axes[1].set_ylabel("Tổng phần thưởng")
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()
