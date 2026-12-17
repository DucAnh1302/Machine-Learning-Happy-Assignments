# Bài 1. Điều hướng Robot trong Mê Cung 5x5 bằng MDP và Value Iteration
# Yêu cầu:
# 1. Mô hình hóa mê cung 5x5 từ (0, 0) đến (4, 4), có vật cản và xác suất 0.1 trượt sang hướng liền kề ngẫu nhiên.
#    Phần thưởng theo gợi ý đề: +10 khi đến đích, -1 cho mỗi bước đi, -10 nếu rơi vào ô có vật cản.
# 2. Sử dụng Value Iteration để tìm hàm giá trị V*(s) và chính sách di chuyển tối ưu.
# 3. Mô phỏng đường đi của robot qua mê cung và trực quan hóa kết quả.

import matplotlib.pyplot as plt
import numpy as np

GRID_SIZE = 5
states = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
actions = ["UP", "DOWN", "LEFT", "RIGHT"]
action_vectors = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1),
}
action_arrows = {"UP": "↑", "DOWN": "↓", "LEFT": "←", "RIGHT": "→"}

obstacles = {(1, 1), (2, 2), (3, 1)}
goal_state = (4, 4)
start_state = (0, 0)
SLIP_PROB = 0.10


def in_bounds(r, c):
    return 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE


def resolve_move(state, direction):
    """
    Tính (next_state, reward, done) khi robot thực tế di chuyển theo hướng `direction` từ `state`:
    - Đến ô đích (4, 4): nhận +10 và kết thúc ván (done = True).
    - Đâm vào ô vật cản: bị phạt -10 và bị đẩy lùi lại ô `state` (done = False).
    - Đi ra ngoài biên lưới: đứng yên tại `state` và nhận -1.
    - Bước vào ô trống hợp lệ: sang ô mới và nhận -1.
    """
    dr, dc = action_vectors[direction]
    nr, nc = state[0] + dr, state[1] + dc
    if not in_bounds(nr, nc):
        return state, -1.0, False
    candidate = (nr, nc)
    if candidate in obstacles:
        return state, -10.0, False
    if candidate == goal_state:
        return candidate, 10.0, True
    return candidate, -1.0, False


def get_transition_outcomes(state, action):
    """Trả về danh sách (prob, next_state, reward, done) với 90% đúng hướng và 10% trượt đều 3 hướng còn lại."""
    if state == goal_state or state in obstacles:
        return [(1.0, state, 0.0, True)]

    outcomes = []
    # 90% đi theo hướng đã chọn
    ns_main, r_main, done_main = resolve_move(state, action)
    outcomes.append((1.0 - SLIP_PROB, ns_main, r_main, done_main))

    # 10% trượt ngẫu nhiên sang 3 hướng còn lại
    other_actions = [a for a in actions if a != action]
    slip_each = SLIP_PROB / len(other_actions)
    for oa in other_actions:
        ns_slip, r_slip, done_slip = resolve_move(state, oa)
        outcomes.append((slip_each, ns_slip, r_slip, done_slip))

    return outcomes


def value_iteration(gamma=0.9, theta=1e-6):
    V = {s: 0.0 for s in states}
    policy = {s: "RIGHT" for s in states}
    iterations = 0

    while True:
        iterations += 1
        delta = 0.0
        for s in states:
            if s == goal_state or s in obstacles:
                continue
            v_old = V[s]
            action_values = {}
            for a in actions:
                q_sa = 0.0
                for prob, next_s, reward, done in get_transition_outcomes(s, a):
                    q_sa += prob * (reward if done else reward + gamma * V[next_s])
                action_values[a] = q_sa
            best_a = max(actions, key=lambda act: action_values[act])
            V[s] = action_values[best_a]
            policy[s] = best_a
            delta = max(delta, abs(v_old - V[s]))
        if delta < theta:
            break

    return V, policy, iterations


def step_env(state, action, rng):
    """Mô phỏng 1 bước di chuyển thực tế trong mê cung có trượt ngẫu nhiên 10%."""
    if state == goal_state:
        return state, 0.0, True
    if rng.random() < SLIP_PROB:
        other = [a for a in actions if a != action]
        actual_dir = other[int(rng.integers(len(other)))]
    else:
        actual_dir = action
    return resolve_move(state, actual_dir)


def simulate_robot(start, policy, rng, max_steps=50):
    current = start
    path = [current]
    total_reward = 0.0
    obstacle_hits = 0
    for _ in range(max_steps):
        if current == goal_state:
            break
        action = policy[current]
        next_s, reward, done = step_env(current, action, rng)
        if reward == -10.0:
            obstacle_hits += 1
        total_reward += reward
        path.append(next_s)
        current = next_s
        if done:
            break
    return path, total_reward, obstacle_hits


def print_grid_summary(V, policy):
    print("\nBảng giá trị tối ưu V*(s) trên lưới 5x5:")
    for r in range(GRID_SIZE):
        cells = []
        for c in range(GRID_SIZE):
            s = (r, c)
            if s in obstacles:
                cells.append("  #### ")
            elif s == goal_state:
                cells.append("  GOAL ")
            else:
                cells.append(f"{V[s]:6.2f} ")
        print("  " + " ".join(cells))

    print("\nLưới chính sách tối ưu π*(s) (S=Xuất phát, #=Vật cản, G=Đích):")
    for r in range(GRID_SIZE):
        cells = []
        for c in range(GRID_SIZE):
            s = (r, c)
            if s in obstacles:
                cells.append(" # ")
            elif s == goal_state:
                cells.append(" G ")
            elif s == start_state:
                cells.append(f"S{action_arrows[policy[s]]} ")
            else:
                cells.append(f" {action_arrows[policy[s]]} ")
        print("  " + "  ".join(cells))


if __name__ == "__main__":
    V_opt, policy_opt, n_iter = value_iteration(gamma=0.9)
    print(f"BÀI 1: ĐIỀU HƯỚNG ROBOT TRONG MÊ CUNG 5x5 (VALUE ITERATION - hội tụ sau {n_iter} vòng)")
    print_grid_summary(V_opt, policy_opt)

    rng = np.random.default_rng(42)
    sim_path, sim_reward, sim_hits = simulate_robot(start_state, policy_opt, rng)
    print(f"\nMô phỏng 1 lượt đi từ {start_state} đến {goal_state}:")
    print(f"  Số bước: {len(sim_path) - 1} | Tổng phần thưởng: {sim_reward:.1f} | Số lần va vật cản: {sim_hits}")
    print("  Lộ trình:", " -> ".join(str(p) for p in sim_path))

    # Thống kê trên 200 lượt chạy có nhiễu trượt 10%
    stats = [simulate_robot(start_state, policy_opt, rng) for _ in range(200)]
    success_rate = np.mean([p[-1] == goal_state for p, _, _ in stats]) * 100
    avg_steps = np.mean([len(p) - 1 for p, _, _ in stats])
    avg_reward = np.mean([rew for _, rew, _ in stats])
    total_hits = sum(h for _, _, h in stats)
    print(
        f"\nĐánh giá trên 200 lượt mô phỏng (xác suất trượt 10%): "
        f"Tới đích = {success_rate:.1f}% | Bước TB = {avg_steps:.2f} | "
        f"Thưởng TB = {avg_reward:.2f} | Tổng lần trúng vật cản = {total_hits}"
    )

    # Trực quan hóa lưới V*(s), mũi tên chính sách và đường đi mô phỏng
    grid_vals = np.zeros((GRID_SIZE, GRID_SIZE))
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if (r, c) in obstacles:
                grid_vals[r, c] = np.nan
            elif (r, c) == goal_state:
                grid_vals[r, c] = 10.0
            else:
                grid_vals[r, c] = V_opt[(r, c)]

    plt.figure(figsize=(7, 6))
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#616161")
    plt.imshow(grid_vals, cmap=cmap, origin="upper")
    plt.colorbar(label="Giá trị V*(s)")

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            s = (r, c)
            if s in obstacles:
                plt.text(c, r, "VẬT CẢN\n(-10)", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
            elif s == goal_state:
                plt.text(c, r, "ĐÍCH\n(+10)", ha="center", va="center", color="black", fontsize=9, fontweight="bold")
            else:
                txt = f"{action_arrows[policy_opt[s]]}\n({V_opt[s]:.1f})"
                plt.text(c, r, txt, ha="center", va="center", color="black", fontsize=10, fontweight="bold")

    p_rows = [p[0] for p in sim_path]
    p_cols = [p[1] for p in sim_path]
    plt.plot(p_cols, p_rows, color="#d32f2f", linewidth=2.5, marker="o", label="Quỹ đạo mô phỏng")
    plt.xticks(range(GRID_SIZE))
    plt.yticks(range(GRID_SIZE))
    plt.title("Value Iteration: Chính sách tránh vật cản trên mê cung 5x5")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.show()
