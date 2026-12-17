# Bài tập mẫu 1: Ứng dụng MDP và Value Iteration cho bài toán quản lý hàng tồn kho hàng ngày
import matplotlib.pyplot as plt
import numpy as np

# 1. Thiết lập không gian trạng thái, hành động và tham số MDP
states = [0, 1, 2, 3, 4]          # Số lượng hàng tồn kho hiện có
actions = [0, 1, 2, 3]            # Số lượng đơn vị hàng đặt thêm mỗi ngày
gamma = 0.9                       # Hệ số chiết khấu
demand_prob = [0.1, 0.2, 0.4, 0.2, 0.1]  # Xác suất nhu cầu mua từ 0 đến 4 đơn vị


def get_reward(s, a):
    """Tính lợi nhuận kỳ vọng tức thời R(s, a)."""
    cost_per_unit = 1.0
    holding_cost = 0.5
    selling_price = 2.0
    reward = -a * cost_per_unit - holding_cost * s
    for demand, prob in enumerate(demand_prob):
        sold = min(s + a, demand)
        reward += prob * (sold * selling_price)
    return reward


def transition(s, a):
    """Tính phân phối xác suất trạng thái tồn kho ngày kế tiếp P(s' | s, a)."""
    next_state_prob = np.zeros(len(states))
    for demand, prob in enumerate(demand_prob):
        new_inventory = max(0, min(s + a - demand, max(states)))
        next_state_prob[new_inventory] += prob
    return next_state_prob


def value_iteration(states, actions, gamma=0.9, theta=1e-4):
    """Giải MDP bằng thuật toán lặp giá trị (Value Iteration)."""
    V = np.zeros(len(states))
    policy = np.zeros(len(states), dtype=int)
    iterations = 0

    while True:
        iterations += 1
        delta = 0.0
        for s in states:
            v_old = V[s]
            action_values = [
                get_reward(s, a) + gamma * np.sum(transition(s, a) * V)
                for a in actions
            ]
            best_idx = int(np.argmax(action_values))
            V[s] = action_values[best_idx]
            policy[s] = actions[best_idx]
            delta = max(delta, abs(v_old - V[s]))
        if delta < theta:
            break

    return V, policy, iterations


if __name__ == "__main__":
    V, policy, n_iter = value_iteration(states, actions, gamma)

    print(f"Value Iteration hội tụ sau {n_iter} vòng lặp:")
    print("\nGiá trị tối ưu của từng trạng thái:")
    for s in states:
        print(f"  Trạng thái {s}: V*({s}) = {V[s]:.2f}")

    print("\nChính sách đặt hàng tối ưu:")
    for s in states:
        print(f"  Ở trạng thái {s}, đặt hàng {policy[s]} đơn vị.")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(states, V, color="#42a5f5", edgecolor="k")
    axes[0].set_xticks(states)
    axes[0].set_xlabel("Trạng thái tồn kho (s)")
    axes[0].set_ylabel("Giá trị kỳ vọng V*(s)")
    axes[0].set_title("Hàm giá trị tối ưu theo mức tồn kho")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(states, policy, color="#66bb6a", edgecolor="k")
    axes[1].set_xticks(states)
    axes[1].set_yticks(actions)
    axes[1].set_xlabel("Trạng thái tồn kho (s)")
    axes[1].set_ylabel("Số lượng đặt hàng π*(s)")
    axes[1].set_title("Chính sách đặt hàng tối ưu")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()
