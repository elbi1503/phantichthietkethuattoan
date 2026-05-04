import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Cấu hình tham số
POP_SIZE = 100       # Số lượng cá thể
GENES_LEN = 1        # Số biến (x)
GENERATIONS = 50     # Số thế hệ
MUTATION_RATE = 0.1  # Tỉ lệ đột biến
BOUNDS = [-10, 10]   # Khoảng tìm kiếm của x

# 1. Hàm mục tiêu (Cần tìm giá trị cực đại của hàm này)
def fitness_function(x):
    # Hàm số có nhiều ổ gà: f(x) = x * sin(x) + cos(2x)
    return x * np.sin(x) + np.cos(2 * x)

# 2. Khởi tạo quần thể ngẫu nhiên bằng Numpy
population = np.random.uniform(BOUNDS[0], BOUNDS[1], (POP_SIZE, GENES_LEN))

history = []

for gen in range(GENERATIONS):
    # Tính điểm thích nghi
    scores = fitness_function(population).flatten()
    
    # Lưu lại dữ liệu để phân tích bằng Pandas
    history.append({
        'Generation': gen,
        'Best_Score': np.max(scores),
        'Avg_Score': np.mean(scores),
        'Best_X': population[np.argmax(scores)][0]
    })
    
    # 3. Chọn lọc (Selection) - Dùng phương pháp Roulette Wheel hoặc Tournament
    # Ở đây dùng đơn giản: Chọn top 50% tốt nhất
    idx = np.argsort(scores)[-POP_SIZE//2:]
    parents = population[idx]
    
    # 4. Lai ghép (Crossover)
    children = []
    for _ in range(POP_SIZE - len(parents)):
        p1, p2 = parents[np.random.randint(0, len(parents), 2)]
        alpha = np.random.rand()
        child = alpha * p1 + (1 - alpha) * p2 # Lai ghép số thực
        children.append(child)
    
    # 5. Đột biến (Mutation)
    children = np.array(children)
    mutation_mask = np.random.rand(*children.shape) < MUTATION_RATE
    children[mutation_mask] += np.random.normal(0, 1, size=children[mutation_mask].shape)
    
    # Cập nhật quần thể mới
    population = np.vstack((parents, children))

# --- PHÂN TÍCH VÀ TRỰC QUAN HÓA ---

# Chuyển lịch sử vào Pandas DataFrame
df_history = pd.DataFrame(history)

# Thiết lập phong cách seaborn
sns.set_theme(style="whitegrid")
plt.figure(figsize=(12, 6))

# Biểu đồ 1: Sự hội tụ của điểm số
plt.subplot(1, 2, 1)
sns.lineplot(data=df_history, x='Generation', y='Best_Score', label='Best Fitness', color='green')
sns.lineplot(data=df_history, x='Generation', y='Avg_Score', label='Average Fitness', color='blue')
plt.title('Quá trình hội tụ của thuật toán')
plt.xlabel('Thế hệ')
plt.ylabel('Điểm thích nghi')

# Biểu đồ 2: Hàm số và vị trí các cá thể cuối cùng
plt.subplot(1, 2, 2)
x_range = np.linspace(BOUNDS[0], BOUNDS[1], 500)
plt.plot(x_range, fitness_function(x_range), color='black', alpha=0.3, label='Hàm mục tiêu')
plt.scatter(population, fitness_function(population), color='red', s=20, label='Quần thể cuối cùng')
plt.title('Vị trí quần thể ở thế hệ cuối')
plt.xlabel('Giá trị X')
plt.legend()

plt.tight_layout()
plt.show()

# Hiển thị bảng kết quả 5 thế hệ cuối
print("Tóm tắt 5 thế hệ cuối cùng:")
print(df_history.tail())