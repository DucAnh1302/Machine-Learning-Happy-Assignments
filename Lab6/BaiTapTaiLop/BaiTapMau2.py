# Bài tập mẫu 2: Sử dụng Q-Learning tìm đường đi ngắn nhất trên lưới 5x5
import random

import matplotlib.pyplot as plt
import numpy as np

# Cố định nguồn ngẫu nhiên để kết quả ổn định qua các lần chạy
np.random.seed(42)
random.seed(42)

grid_size = 5
Q = np.zeros((grid_size * grid_size, 4))  # 4 hành động: 0=Lên, 1=Xuống, 2=Trái, 3=Phải
alpha = 0.1
gamma = 0.9
epsilon = 0.2
max_steps = grid_size * grid_size * 4
arrows = {0: "↑", 1: "↓", 2: "←", 3: "→"}


def state_to_index(x, y):
    return x * grid_size + y


def step(x, y, action):
    if action == 0:    # Lên
        x = max(0, x - 1)
    elif action == 1:  # Xuống
        x = min(grid_size - 1, x + 1)
    elif action == 2:  # Trái
        y = max(0, y - 1)
    elif action == 3:  # Phải
        y = min(grid_size - 1, y + 1)

    if (x, y) == (grid_size - 1, grid_size - 1):
        return x, y, 10.0
    return x, y, -1.0


# Huấn luyện Q-Learning qua 1.000 tập
for _ in range(1000):
    x, y = 0, 0
    for _ in range(max_steps):
        if (x, y) == (grid_size - 1, grid_size - 1):
            break
        state = state_to_index(x, y)
        if random.uniform(0, 1) < epsilon:
            action = random.randint(0, 3)
        else:
            action = int(np.argmax(Q[state]))

        new_x, new_y, reward = step(x, y, action)
        new_state = state_to_index(new_x, new_y)

        target = reward if (new_x, new_y) == (grid_size - 1, grid_size - 1) else reward + gamma * np.max(Q[new_state])
        Q[state, action] += alpha * (target - Q[state, action])
        x, y = new_x, new_y

# Kiểm tra đường đi học được từ (0, 0) đến (4, 4)
x, y = 0, 0
path = [(x, y)]
total_reward = 0.0
for _ in range(max_steps):
    if (x, y) == (grid_size - 1, grid_size - 1):
        break
    state = state_to_index(x, y)
    action = int(np.argmax(Q[state]))
    x, y, r = step(x, y, action)
    total_reward += r
    path.append((x, y))

print(f"Số bước đi từ (0, 0) đến (4, 4): {len(path) - 1} bước | Tổng phần thưởng: {total_reward:.1f}")
print("Đường đi tối ưu tìm được từ Q-Learning:", path)

print("\nLưới chính sách mũi tên 5x5:")
for r_idx in range(grid_size):
    row_cells = []
    for c_idx in range(grid_size):
        if (r_idx, c_idx) == (grid_size - 1, grid_size - 1):
            row_cells.append("G")
        else:
            best_a = int(np.argmax(Q[state_to_index(r_idx, c_idx)]))
            row_cells.append(arrows[best_a])
    print("  " + "  ".join(row_cells))

# Trực quan hóa giá trị max Q(s, a) và quỹ đạo tìm được trên lưới 5x5
max_q_grid = np.max(Q, axis=1).reshape(grid_size, grid_size)
max_q_grid[grid_size - 1, grid_size - 1] = 10.0

plt.figure(figsize=(6.5, 5.5))
plt.imshow(max_q_grid, cmap="YlGnBu", origin="upper")
plt.colorbar(label="max Q(s, a)")

for r_idx in range(grid_size):
    for c_idx in range(grid_size):
        label = "G" if (r_idx, c_idx) == (grid_size - 1, grid_size - 1) else arrows[int(np.argmax(Q[state_to_index(r_idx, c_idx)]))]
        plt.text(c_idx, r_idx, label, ha="center", va="center", fontsize=14, fontweight="bold", color="black")

path_rows = [p[0] for p in path]
path_cols = [p[1] for p in path]
plt.plot(path_cols, path_rows, color="#d32f2f", linewidth=2.5, marker="o", label="Đường đi học được")
plt.xticks(range(grid_size))
plt.yticks(range(grid_size))
plt.title("Chính sách và đường đi Q-Learning trên lưới 5x5")
plt.legend(loc="lower left")
plt.tight_layout()
plt.show()
