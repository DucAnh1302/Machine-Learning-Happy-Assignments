# Bài 1. Tối ưu lộ trình cho xe giao hàng bằng MDP và Value Iteration
# Yêu cầu:
# 1. Mô hình hóa bài toán chọn lộ trình giao hàng dưới dạng MDP (có xác suất tắc đường).
# 2. Sử dụng Value Iteration để tìm chính sách chọn đường tối ưu tại mỗi trạm.
# 3. Viết mã Python mô phỏng các trạng thái và lộ trình di chuyển của xe theo chính sách tìm được.

import matplotlib.pyplot as plt
import numpy as np

# 1. Định nghĩa không gian trạng thái: 5 địa điểm từ A (0) đến E (4, điểm giao hàng cuối)
states = [0, 1, 2, 3, 4]
station_names = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E"}
actions = [0, 1]  # 0: Đường chính (ít tắc), 1: Đường tắt (ngắn nhưng dễ kẹt xe)
path_names = {0: "Đường chính", 1: "Đường tắt"}
gamma = 0.9

# Xác suất tắc đường khác nhau ở từng trạm:
# Một số chặng nội đô đường tắt kẹt rất nặng, trong khi chặng ngoại ô cuối (D -> E) đường tắt thông thoáng hơn
route_specs = {
    0: {  # Chặng A -> B (nội đô đông xe)
        0: [(1, 0.90, -2.0), (0, 0.10, -5.0)],
        1: [(1, 0.45, -1.0), (0, 0.55, -8.0)],
    },
    1: {  # Chặng B -> C (qua nút giao lớn)
        0: [(2, 0.85, -2.0), (1, 0.15, -5.0)],
        1: [(2, 0.40, -1.0), (1, 0.60, -8.0)],
    },
    2: {  # Chặng C -> D (khu thương mại)
        0: [(3, 0.90, -2.0), (2, 0.10, -5.0)],
        1: [(3, 0.50, -1.0), (2, 0.50, -7.0)],
    },
    3: {  # Chặng D -> E (ngoại ô thoáng, đường tắt ít kẹt)
        0: [(4, 0.90, -2.5), (3, 0.10, -5.0)],
        1: [(4, 0.85, -1.0), (3, 0.15, -4.0)],
    },
}


def get_transitions(s, a):
    """Trả về danh sách (next_state, prob, reward) cho trạng thái s và hành động a."""
    if s == 4:
        return [(4, 1.0, 0.0)]
    return route_specs[s][a]


# 2. Thuật toán Value Iteration tìm chính sách tối ưu
def value_iteration_delivery(gamma=0.9, theta=1e-6):
    V = np.zeros(len(states))
    policy = np.zeros(len(states), dtype=int)

    while True:
        delta = 0.0
        for s in states:
            if s == 4:
                continue
            v_old = V[s]
            q_vals = []
            for a in actions:
                val = sum(prob * (reward + gamma * V[next_s]) for next_s, prob, reward in get_transitions(s, a))
                q_vals.append(val)
            V[s] = max(q_vals)
            policy[s] = int(np.argmax(q_vals))
            delta = max(delta, abs(v_old - V[s]))
        if delta < theta:
            break
    return V, policy


# 3. Mô phỏng hành trình xe giao hàng từ trạm A (0) đến trạm E (4)
def simulate_trip(policy, rng, max_steps=30):
    s = 0
    history = []
    total_reward = 0.0
    for step_idx in range(1, max_steps + 1):
        if s == 4:
            break
        a = int(policy[s])
        candidates = get_transitions(s, a)
        probs = [item[1] for item in candidates]
        chosen_idx = int(rng.choice(len(candidates), p=probs))
        next_s, _, reward = candidates[chosen_idx]
        jammed = next_s == s
        total_reward += reward
        history.append((step_idx, station_names[s], path_names[a], jammed, station_names[next_s], reward))
        s = next_s
    return history, total_reward, len(history)


if __name__ == "__main__":
    V_opt, policy_opt = value_iteration_delivery(gamma=gamma)

    print("BÀI 1: TỐI ƯU LỘ TRÌNH XE GIAO HÀNG (VALUE ITERATION)")
    print("Giá trị kỳ vọng V*(s) và chính sách chọn tuyến tại từng trạm:")
    for s in states:
        if s == 4:
            print(f"  Trạm {station_names[s]} (Đích): V* = {V_opt[s]:.2f}")
        else:
            print(
                f"  Trạm {station_names[s]}: V* = {V_opt[s]:6.2f} | "
                f"Chọn tuyến -> {path_names[policy_opt[s]]}"
            )

    # Mô phỏng chi tiết 1 chuyến giao hàng mẫu
    rng = np.random.default_rng(42)
    sample_trip, sample_reward, sample_steps = simulate_trip(policy_opt, rng)
    print(f"\nMô phỏng 1 chuyến giao hàng từ A đến E ({sample_steps} chặng, tổng chi phí quy đổi: {sample_reward:.1f}):")
    for step_idx, cur_st, route_name, jammed, nxt_st, rew in sample_trip:
        status = "Tắc đường, kẹt lại" if jammed else "Thông thoáng"
        print(f"  Bước {step_idx}: {cur_st} --({route_name} | {status})--> {nxt_st} | Thưởng: {rew:.1f}")

    # So sánh 500 chuyến giữa chính sách tối ưu và chính sách luôn đi đường tắt
    n_runs = 500
    opt_rewards = [simulate_trip(policy_opt, rng)[1] for _ in range(n_runs)]
    shortcut_policy = np.ones(len(states), dtype=int)
    short_rewards = [simulate_trip(shortcut_policy, rng)[1] for _ in range(n_runs)]

    print(f"\nĐánh giá qua {n_runs} chuyến mô phỏng:")
    print(f"  Chính sách tối ưu MDP:      Phần thưởng TB = {np.mean(opt_rewards):.2f} (ít hao phí hơn)")
    print(f"  Luôn đi đường tắt mạo hiểm: Phần thưởng TB = {np.mean(short_rewards):.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar([station_names[s] for s in states], V_opt, color="#29b6f6", edgecolor="k")
    axes[0].set_title("Giá trị tối ưu V*(s) tại từng trạm giao hàng")
    axes[0].set_xlabel("Trạm")
    axes[0].set_ylabel("V*(s)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].hist(opt_rewards, bins=16, alpha=0.75, label="Chính sách tối ưu MDP", color="#43a047")
    axes[1].hist(short_rewards, bins=16, alpha=0.65, label="Luôn đi đường tắt", color="#e53935")
    axes[1].set_title(f"Phân phối tổng phần thưởng qua {n_runs} chuyến xe")
    axes[1].set_xlabel("Tổng phần thưởng mỗi chuyến")
    axes[1].set_ylabel("Số chuyến")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()
