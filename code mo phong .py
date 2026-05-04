import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import random
import time
from datetime import datetime
import os

# Cấu hình phong cách biểu đồ bằng seaborn
sns.set_theme(style="whitegrid")

# =================================================================
# 1. LỚP CẤU TRÌNH DỮ LIỆU VÀ TIỆN ÍCH (UTILITIES)
# =================================================================

class City:
    """Đại diện cho một thành phố với tọa độ x, y"""
    def __init__(self, name, x, y):
        self.name = name
        self.x = x
        self.y = y

    def distance_to(self, city):
        return np.sqrt((self.x - city.x)**2 + (self.y - city.y)**2)

    def __repr__(self):
        return f"({self.x}, {self.y})"

class StatisticsLogger:
    """Lưu trữ và phân tích dữ liệu quá trình tiến hóa bằng Pandas"""
    def __init__(self):
        self.history = []

    def log(self, generation, best_fitness, avg_fitness, worst_fitness):
        self.history.append({
            'Generation': generation,
            'Best': best_fitness,
            'Average': avg_fitness,
            'Worst': worst_fitness,
            'Timestamp': datetime.now()
        })

    def get_dataframe(self):
        return pd.DataFrame(self.history)

# =================================================================
# 2. CÁC THÀNH PHẦN CỐT LÕI CỦA GIẢI THUẬT DI TRUYỀN (GA CORE)
# =================================================================

class GeneticAlgorithm:
    def __init__(self, cities, pop_size=100, elite_size=20, mutation_rate=0.01, generations=500):
        self.cities = cities
        self.pop_size = pop_size
        self.elite_size = elite_size
        self.mutation_rate = mutation_rate
        self.generations = generations
        self.logger = StatisticsLogger()

    def create_route(self):
        """Tạo một cá thể (Individual) - một lộ trình ngẫu nhiên"""
        return random.sample(self.cities, len(self.cities))

    def initial_population(self):
        """Tạo quần thể ban đầu (Population)"""
        return [self.create_route() for _ in range(self.pop_size)]

    def calculate_fitness(self, route):
        """Hàm thích nghi (Fitness Function) - Nghịch đảo của tổng quãng đường"""
        distance = 0
        for i in range(len(route)):
            from_city = route[i]
            to_city = route[(i + 1) % len(route)]
            distance += from_city.distance_to(to_city)
        return 1 / float(distance)

    def rank_routes(self, population):
        """Đánh giá và sắp xếp quần thể dựa trên độ thích nghi"""
        fitness_results = {}
        for i in range(len(population)):
            fitness_results[i] = self.calculate_fitness(population[i])
        return sorted(fitness_results.items(), key=lambda x: x[1], reverse=True)

    def selection(self, pop_ranked):
        """Lựa chọn cha mẹ bằng phương pháp Roulette Wheel kết hợp Elitism"""
        selection_results = []
        df = pd.DataFrame(np.array(pop_ranked), columns=["Index", "Fitness"])
        df['cum_sum'] = df.Fitness.cumsum()
        df['cum_perc'] = 100 * df.cum_sum / df.Fitness.sum()

        for i in range(self.elite_size):
            selection_results.append(pop_ranked[i][0])
        
        for _ in range(len(pop_ranked) - self.elite_size):
            pick = 100 * random.random()
            for i in range(len(pop_ranked)):
                if pick <= df.iat[i, 3]:
                    selection_results.append(pop_ranked[i][0])
                    break
        return selection_results

    def breed(self, parent1, parent2):
        """Phép lai (Crossover) - Ordered Crossover cho bài toán TSP"""
        child = []
        gene_a = int(random.random() * len(parent1))
        gene_b = int(random.random() * len(parent1))
        
        start_gene = min(gene_a, gene_b)
        end_gene = max(gene_a, gene_b)

        for i in range(start_gene, end_gene):
            child.append(parent1[i])
            
        child_p2 = [item for item in parent2 if item not in child]
        return child + child_p2

    def mutate(self, individual):
        """Phép đột biến (Mutation) - Swap Mutation"""
        for swapped in range(len(individual)):
            if random.random() < self.mutation_rate:
                swap_with = int(random.random() * len(individual))
                
                city1 = individual[swapped]
                city2 = individual[swap_with]
                
                individual[swapped] = city2
                individual[swap_with] = city1
        return individual

    def next_generation(self, current_gen):
        """Tiến hóa sang thế hệ tiếp theo"""
        pop_ranked = self.rank_routes(current_gen)
        
        # Logging
        fits = [p[1] for p in pop_ranked]
        self.logger.log(0, max(fits), np.mean(fits), min(fits))
        
        selection_results = self.selection(pop_ranked)
        pool = [current_gen[i] for i in selection_results]
        
        # Tạo thế hệ mới
        children = []
        length = len(pool) - self.elite_size
        
        for i in range(self.elite_size):
            children.append(pool[i])
            
        for i in range(length):
            child = self.breed(pool[i], pool[len(pool)-i-1])
            children.append(self.mutate(child))
            
        return children

# =================================================================
# 3. MÔ PHỎNG VÀ TRỰC QUAN HÓA (VISUALIZATION)
# =================================================================

class Visualizer:
    @staticmethod
    def plot_evolution(df):
        """Vẽ biểu đồ sự thay đổi độ thích nghi qua các thế hệ"""
        plt.figure(figsize=(12, 6))
        sns.lineplot(data=df, x='Generation', y='Best', label='Best Fitness', color='royalblue')
        sns.lineplot(data=df, x='Generation', y='Average', label='Average Fitness', color='orange')
        plt.title('Quá trình tối ưu hóa của Giải thuật di truyền', fontsize=15)
        plt.xlabel('Thế hệ')
        plt.ylabel('Độ thích nghi (Fitness)')
        plt.legend()
        plt.show()

    @staticmethod
    def plot_route(route, title="Lộ trình"):
        """Vẽ bản đồ các thành phố và đường đi"""
        x = [c.x for c in route] + [route[0].x]
        y = [c.y for c in route] + [route[0].y]
        
        plt.figure(figsize=(10, 7))
        plt.plot(x, y, marker='o', linestyle='-', color='crimson', markersize=8)
        for i, city in enumerate(route):
            plt.annotate(f" {city.name}", (city.x, city.y))
        plt.title(title)
        plt.show()

# =================================================================
# 4. THỰC THI CHÍNH (MAIN EXECUTION)
# =================================================================

def run_simulation():
    # Khởi tạo dữ liệu thành phố ngẫu nhiên bằng Numpy
    num_cities = 25
    city_list = [City(name=f"C{i}", x=int(random.random() * 200), y=int(random.random() * 200)) 
                 for i in range(num_cities)]

    # Cấu hình tham số
    ga = GeneticAlgorithm(
        cities=city_list, 
        pop_size=120, 
        elite_size=25, 
        mutation_rate=0.015, 
        generations=300
    )

    print("Đang bắt đầu quá trình tiến hóa...")
    population = ga.initial_population()
    
    start_time = time.time()
    
    for i in range(ga.generations):
        population = ga.next_generation(population)
        if i % 50 == 0:
            best_f = 1 / ga.rank_routes(population)[0][1]
            print(f"Thế hệ {i}: Quãng đường ngắn nhất hiện tại ≈ {best_f:.2f}")

    end_time = time.time()
    print(f"\nHoàn tất sau {end_time - start_time:.2f} giây.")

    # Kết quả cuối cùng
    best_route_idx = ga.rank_routes(population)[0][0]
    best_route = population[best_route_idx]
    
    # Hiển thị dữ liệu bằng Pandas
    history_df = ga.logger.get_dataframe()
    history_df['Generation'] = range(len(history_df)) # Sửa lại index generation
    
    # Trực quan hóa
    viz = Visualizer()
    viz.plot_evolution(history_df)
    viz.plot_route(best_route, title="Lộ trình tối ưu nhất tìm được")

if __name__ == "__main__":
    run_simulation()
