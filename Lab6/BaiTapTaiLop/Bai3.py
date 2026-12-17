# Bài 3. Tối ưu hóa chiến lược quảng cáo hàng ngày bằng thuật toán Q-Learning
# Yêu cầu:
# 1. Xây dựng mô hình với trạng thái là lượng khách hàng hiện tại (Thấp, Trung bình, Cao)
#    và hành động là chiến lược quảng cáo (Thấp, Trung bình, Cao).
# 2. Dùng Q-Learning học chính sách chọn mức quảng cáo hàng ngày để tối đa hóa lợi nhuận.
# 3. Mô phỏng chiến dịch theo chính sách đã học và trực quan hóa kết quả.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

states_ad = [0, 1, 2]   # 0: Ít khách, 1: Khách trung bình, 2: Đông khách
actions_ad = [0, 1, 2]  # 0: Quảng cáo Thấp, 1: Trung bình, 2: Cao
state_desc = {0: "Ít khách", 1: "Khách trung bình", 2: "Đông khách"}
action_desc = {0: "QC Thấp", 1: "QC Trung bình", 2: "QC Cao"}

# Ma trận chuyển trạng thái phụ thuộc cả vào lượng khách hiện tại (hiệu ứng giữ chân khách) và mức quảng cáo
TRANS_PROBS = {
    0: {  # Đang ít khách: cần quảng cáo mạnh hơn để kéo khách mới
        0: [0.75, 0.20, 0.05],
        1: [0.30, 0.50, 0.20],
        2: [0.10, 0.30, 0.60],
    },
    1: {  # Đang khách trung bình: quảng cáo vừa đã giữ và tăng khách khá tốt
        0: [0.45, 0.45, 0.10],
        1: [0.15, 0.50, 0.35],
        2: [0.10, 0.25, 0.65],
    },
    2: {  # Đang đông khách: thương hiệu đã có đà, không cần đốt ngân sách quá cao
        0: [0.20, 0.45, 0.35],
        1: [0.10, 0.30, 0.60],
        2: [0.05, 0.25, 0.70],
    },
}
AD_COSTS = [1.0, 2.5, 5.5]
REVENUES = [2.0, 6.0, 10.0]


def step_advertisement(s, a, rng):
    probs = TRANS_PROBS[s][a]
    next_s = int(rng.choice(states_ad, p=probs))
    reward = REVENUES[next_s] - AD_COSTS[a]
    return next_s, reward


# Huấn luyện Q-Learning
rng = np.random.default_rng(42)
Q_ad = np.zeros((len(states_ad), len(actions_ad)))
alpha = 0.1
gamma = 0.85
epsilon = 1.0
epsilon_min = 0.05
epsilon_decay = 0.998
episodes = 3000
days_per_episode = 30
episode_rewards = []

for _ in range(episodes):
    s = int(rng.choice(states_ad))
    total_r = 0.0
    for _ in range(days_per_episode):
        if rng.random() < epsilon:
            a = int(rng.integers(len(actions_ad)))
        else:
            a = int(np.argmax(Q_ad[s]))

        next_s, reward = step_advertisement(s, a, rng)
        Q_ad[s, a] += alpha * (reward + gamma * float(np.max(Q_ad[next_s])) - Q_ad[s, a])
        total_r += reward
        s = next_s

    episode_rewards.append(total_r)
    epsilon = max(epsilon_min, epsilon * epsilon_decay)

policy_ad = np.argmax(Q_ad, axis=1)

print("BÀI 3: TỐI ƯU CHIẾN LƯỢC QUẢNG CÁO HÀNG NGÀY (Q-LEARNING)")
df_q = pd.DataFrame(
    np.round(Q_ad, 2),
    index=[state_desc[s] for s in states_ad],
    columns=[action_desc[a] for a in actions_ad],
)
print("\nBảng Q-Table sau khi huấn luyện:")
print(df_q)

print("\nChính sách quảng cáo tối ưu theo từng trạng thái khách hàng:")
for s in states_ad:
    best_a = int(policy_ad[s])
    print(f"  Khi [{state_desc[s]:16s}] -> Chọn [{action_desc[best_a]:13s}] (Q = {Q_ad[s, best_a]:.2f})")

# Mô phỏng 30 ngày chạy chiến dịch theo chính sách đã học so với chọn ngẫu nhiên
rng_eval = np.random.default_rng(100)
sim_profits = []
s = 0
for _ in range(30):
    a = int(policy_ad[s])
    s, r = step_advertisement(s, a, rng_eval)
    sim_profits.append(r)

print(f"\nMô phỏng 30 ngày từ trạng thái Ít khách: Tổng lợi nhuận = {sum(sim_profits):.2f} (TB {np.mean(sim_profits):.2f}/ngày)")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.heatmap(df_q, annot=True, fmt=".2f", cmap="YlGnBu", ax=axes[0])
axes[0].set_title("Bảng Q-Table (Trạng thái khách vs Mức quảng cáo)")
axes[0].set_xlabel("Chiến lược quảng cáo")
axes[0].set_ylabel("Lượng khách hiện tại")

rolling_r = pd.Series(episode_rewards).rolling(100, min_periods=1).mean()
axes[1].plot(episode_rewards, alpha=0.25, color="#90caf9", label="Lợi nhuận 30 ngày / tập")
axes[1].plot(rolling_r, color="#1565c0", linewidth=2, label="Trung bình trượt (100 tập)")
axes[1].set_title("Quá trình hội tụ lợi nhuận của Q-Learning")
axes[1].set_xlabel("Tập huấn luyện (Episode)")
axes[1].set_ylabel("Tổng lợi nhuận 30 ngày")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.show()
