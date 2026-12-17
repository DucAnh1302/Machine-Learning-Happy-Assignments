# Bài 3.1. Thực hiện lại Bài 1 (Điều hướng Robot trong Mê Cung 5x5) với Q-Learning
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from Bai1 import (
    GRID_SIZE,
    action_arrows,
    actions,
    goal_state,
    obstacles,
    simulate_robot,
    start_state,
    states,
    step_env,
    value_iteration,
)


def q_learning_maze(
    episodes=4000,
    alpha=0.1,
    gamma=0.9,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay=0.9985,
    max_steps=50,
    seed=42,
):
    rng = np.random.default_rng(seed)
    Q = {s: {a: 0.0 for a in actions} for s in states}
    epsilon = epsilon_start
    ep_rewards = []

    valid_starts = [s for s in states if s != goal_state and s not in obstacles]

    for ep in range(episodes):
        # Đan xen xuất phát từ (0, 0) và các ô hợp lệ để mọi ô trong mê cung đều được học kỹ
        current = start_state if ep % 2 == 0 else valid_starts[int(rng.integers(len(valid_starts)))]
        total_r = 0.0

        for _ in range(max_steps):
            if rng.random() < epsilon:
                action = actions[int(rng.integers(len(actions)))]
            else:
                action = max(actions, key=lambda act: Q[current][act])

            next_state, reward, done = step_env(current, action, rng)
            best_next = 0.0 if done else max(Q[next_state].values())
            Q[current][action] += alpha * (reward + gamma * best_next - Q[current][action])

            total_r += reward
            current = next_state
            if done:
                break

        if ep % 2 == 0:
            ep_rewards.append(total_r)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

    policy = {}
    for s in states:
        if s == goal_state or s in obstacles:
            continue
        policy[s] = max(actions, key=lambda act: Q[s][act])

    return Q, policy, ep_rewards


if __name__ == "__main__":
    Q_opt, policy_q, ep_rewards = q_learning_maze()
    V_mdp, policy_mdp, _ = value_iteration(gamma=0.9)

    print("BÀI 3.1: ĐIỀU HƯỚNG ROBOT TRONG MÊ CUNG 5x5 (Q-LEARNING)")
    print("\nBảng Q tối ưu tại các ô hợp lệ (làm tròn 2 chữ số):")
    q_rows = []
    for s in states:
        if s in obstacles or s == goal_state:
            continue
        row = {"TrangThai": str(s)}
        for a in actions:
            row[a] = round(Q_opt[s][a], 2)
        row["ChonHuong"] = policy_q[s]
        q_rows.append(row)
    print(pd.DataFrame(q_rows).to_string(index=False))

    print("\nLưới chính sách rút từ Q-Learning:")
    for r in range(GRID_SIZE):
        cells = []
        for c in range(GRID_SIZE):
            s = (r, c)
            if s in obstacles:
                cells.append(" # ")
            elif s == goal_state:
                cells.append(" G ")
            elif s == start_state:
                cells.append(f"S{action_arrows[policy_q[s]]} ")
            else:
                cells.append(f" {action_arrows[policy_q[s]]} ")
        print("  " + "  ".join(cells))

    valid_cells = [s for s in states if s not in obstacles and s != goal_state]
    matched = sum(policy_q[s] == policy_mdp[s] for s in valid_cells)
    print(f"\nMức độ khớp hướng đi so với Value Iteration (Bài 1): {matched}/{len(valid_cells)} ô hợp lệ")

    rng_eval = np.random.default_rng(42)
    sim_path, sim_reward, sim_hits = simulate_robot(start_state, policy_q, rng_eval)
    print(f"\nMô phỏng lộ trình từ {start_state} đến {goal_state} theo chính sách Q-Learning:")
    print(f"  Số bước: {len(sim_path) - 1} | Tổng phần thưởng: {sim_reward:.1f} | Số lần va vật cản: {sim_hits}")
    print("  Lộ trình:", " -> ".join(str(p) for p in sim_path))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    rolling_r = pd.Series(ep_rewards).rolling(50, min_periods=1).mean()
    axes[0].plot(ep_rewards, alpha=0.25, color="#90caf9", label="Phần thưởng mỗi tập từ (0,0)")
    axes[0].plot(rolling_r, color="#1565c0", linewidth=2, label="Trung bình trượt (50 tập)")
    axes[0].set_title("Quá trình học của Robot trong mê cung (Q-Learning)")
    axes[0].set_xlabel("Tập xuất phát từ (0, 0)")
    axes[0].set_ylabel("Tổng phần thưởng")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    grid_q = np.zeros((GRID_SIZE, GRID_SIZE))
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if (r, c) in obstacles:
                grid_q[r, c] = np.nan
            elif (r, c) == goal_state:
                grid_q[r, c] = 10.0
            else:
                grid_q[r, c] = max(Q_opt[(r, c)].values())

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#616161")
    im = axes[1].imshow(grid_q, cmap=cmap, origin="upper")
    fig.colorbar(im, ax=axes[1], label="max Q(s, a)")

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            s = (r, c)
            if s in obstacles:
                axes[1].text(c, r, "#", ha="center", va="center", color="white", fontsize=13, fontweight="bold")
            elif s == goal_state:
                axes[1].text(c, r, "G", ha="center", va="center", color="black", fontsize=13, fontweight="bold")
            else:
                axes[1].text(
                    c,
                    r,
                    f"{action_arrows[policy_q[s]]}\n({grid_q[r, c]:.1f})",
                    ha="center",
                    va="center",
                    color="black",
                    fontsize=9.5,
                    fontweight="bold",
                )

    axes[1].plot([p[1] for p in sim_path], [p[0] for p in sim_path], color="#d32f2f", linewidth=2.5, marker="o")
    axes[1].set_xticks(range(GRID_SIZE))
    axes[1].set_yticks(range(GRID_SIZE))
    axes[1].set_title("Chính sách và đường đi rút từ bảng Q")

    plt.tight_layout()
    plt.show()
