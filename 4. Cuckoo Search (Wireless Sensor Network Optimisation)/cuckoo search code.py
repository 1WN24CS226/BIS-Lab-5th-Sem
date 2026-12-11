import numpy as np
import random
import math
import matplotlib.pyplot as plt

NUM_SENSORS = 15      
SENSING_RANGE = 15.0  
FIELD_WIDTH = 100.0  
FIELD_HEIGHT = 100.0 

def calculate_coverage(nest):
    coords = nest.reshape((NUM_SENSORS, 2))
    grid_size = 2.0 
    x_grid = np.arange(0, FIELD_WIDTH, grid_size)
    y_grid = np.arange(0, FIELD_HEIGHT, grid_size)
    total_points = len(x_grid) * len(y_grid)
    covered_points = 0
    for x in x_grid:
        for y in y_grid:
            for sx, sy in coords:
                if (x - sx)**2 + (y - sy)**2 <= SENSING_RANGE**2:
                    covered_points += 1
                    break
    coverage_rate = covered_points / total_points
    return coverage_rate

def fitness_function(nest):
    coords = nest.reshape((NUM_SENSORS, 2))
    penalty = 0.0
    for sx, sy in coords:
        if sx < 0 or sx > FIELD_WIDTH or sy < 0 or sy > FIELD_HEIGHT:
            penalty += 1.0 
    coverage_rate = calculate_coverage(nest)
    return coverage_rate - penalty

def levy_flight(Lambda=1.5):
    sigma_u = (math.gamma(1 + Lambda) * np.sin(np.pi * Lambda / 2) /
              (math.gamma((1 + Lambda) / 2) * Lambda * 2**((Lambda - 1) / 2)))**(1 / Lambda)
    u = np.random.normal(0, sigma_u)
    v = np.random.normal(0, 1)
    step = u / (abs(v)**(1 / Lambda))
    return step

def print_puzzle(state):
    coords = state.reshape((NUM_SENSORS, 2))
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, FIELD_WIDTH)
    ax.set_ylim(0, FIELD_HEIGHT)
    for i, (sx, sy) in enumerate(coords):
        circle = plt.Circle((sx, sy), SENSING_RANGE, color='blue', alpha=0.15)
        ax.add_patch(circle)
        ax.plot(sx, sy, 'ro', label='Sensor Node' if i == 0 else "")
    plt.title(f"WSN Sensor Placement (Optimized Coverage)")
    plt.xlabel("X Coordinate (meters)")
    plt.ylabel("Y Coordinate (meters)")
    plt.grid(True)
    plt.legend()
    plt.show()

N = 15    
Pa = 0.25    
max_iter = 30   
dim = 2 * NUM_SENSORS  
nests = np.random.uniform(0.0, max(FIELD_WIDTH, FIELD_HEIGHT), (N, dim))
print("Evaluating initial topologies...")
fitness = np.array([fitness_function(nest) for nest in nests])
best_index = np.argmax(fitness)
best_nest = nests[best_index].copy()
best_fitness = fitness[best_index]

for iteration in range(max_iter):
    print(f"Iteration {iteration + 1}/{max_iter} (Best Coverage: {best_fitness:.2%})")
    for i in range(N):
        step_size = levy_flight() * 0.5 * (nests[i] - best_nest)
        new_solution = nests[i] + step_size * np.random.normal(0, 1, dim)
        new_solution = np.clip(new_solution, 0.0, max(FIELD_WIDTH, FIELD_HEIGHT))
        new_fitness = fitness_function(new_solution)
        random_index = random.randint(0, N - 1)
        if new_fitness > fitness[random_index]:
            nests[random_index] = new_solution
            fitness[random_index] = new_fitness
    sorted_indices = np.argsort(fitness)
    worst_count = int(N * Pa)
    for i in range(worst_count):
        worst_index = sorted_indices[i]
        nests[worst_index] = np.random.uniform(0.0, max(FIELD_WIDTH, FIELD_HEIGHT), dim)
        fitness[worst_index] = fitness_function(nests[worst_index])
    current_best_index = np.argmax(fitness)
    if fitness[current_best_index] > best_fitness:
        best_fitness = fitness[current_best_index]
        best_nest = nests[current_best_index].copy()
print(f"Optimal WSN Coverage Achieved: {best_fitness:.2%}")
print_puzzle(best_nest)
