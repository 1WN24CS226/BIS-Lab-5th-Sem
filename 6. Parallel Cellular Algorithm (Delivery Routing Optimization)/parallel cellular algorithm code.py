import numpy as np
import matplotlib.pyplot as plt
import random
import copy
from concurrent.futures import ThreadPoolExecutor

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# 1. Problem Setup: Create Delivery Locations
NUM_DELIVERIES = 20
MAP_SIZE = 100

# Generate random (x, y) coordinates for delivery locations
locations = np.random.rand(NUM_DELIVERIES, 2) * MAP_SIZE
# Depot is located at index 0
depot = locations[0]

# Compute distance matrix
dist_matrix = np.zeros((NUM_DELIVERIES, NUM_DELIVERIES))
for i in range(NUM_DELIVERIES):
    for j in range(NUM_DELIVERIES):
        dist_matrix[i, j] = np.linalg.norm(locations[i] - locations[j])

def evaluate_route_fitness(route):
    """Calculate total travel distance. Lower distance = Higher fitness (we return 1 / distance)."""
    # Route starts and ends at the depot (index 0)
    full_route = [0] + list(route) + [0]
    total_distance = sum(dist_matrix[full_route[k], full_route[k+1]] for k in range(len(full_route)-1))
    return 1.0 / total_distance, total_distance

# Visualization helper
plt.figure(figsize=(6, 6))
plt.scatter(locations[1:, 0], locations[1:, 1], color='blue', label='Deliveries')
plt.scatter(locations[0, 0], locations[0, 1], color='red', marker='s', s=100, label='Depot')
plt.title('Delivery Locations Map')
plt.legend()
plt.grid(True)
plt.show()

# 2. Cellular Genetic Algorithm Implementation

GRID_SIZE = 8  # 8x8 grid of cells = 64 parallel candidate solutions
MAX_ITERATIONS = 150
MUTATION_RATE = 0.2

# Helper for Order Crossover (OX) for Permutations
def order_crossover(parent1, parent2):
    size = len(parent1)
    start, end = sorted(random.sample(range(size), 2))
    
    child = [-1] * size
    child[start:end+1] = parent1[start:end+1]
    
    pointer = 0
    for item in parent2:
        if item not in child:
            while child[pointer] != -1:
                pointer += 1
            child[pointer] = item
    return child

# Helper for Swap Mutation
def mutate(route):
    if random.random() < MUTATION_RATE:
        idx1, idx2 = random.sample(range(len(route)), 2)
        route[idx1], route[idx2] = route[idx2], route[idx1]
    return route

class Cell:
    def __init__(self, x, y, num_deliveries):
        self.x = x
        self.y = y
        # Initialize randomly (excluding the depot at index 0)
        self.route = list(np.random.permutation(range(1, num_deliveries)))
        self.fitness, self.distance = evaluate_route_fitness(self.route)

# Initialize a population of N cells arranged in a cellular grid
grid = [[Cell(x, y, NUM_DELIVERIES) for y in range(GRID_SIZE)] for x in range(GRID_SIZE)]

def get_neighbors(x, y):
    """Define Von Neumann (L5) neighborhood structure with toroidal boundary conditions."""
    neighbors = []
    offsets = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
    for dx, dy in offsets:
        nx = (x + dx) % GRID_SIZE
        ny = (y + dy) % GRID_SIZE
        neighbors.append(grid[nx][ny])
    return neighbors

def update_cell_parallel(x, y):
    """Compute step 5.a for a single cell"""
    current_cell = grid[x][y]
    neighbors = get_neighbors(x, y)
    
    # Selection: Tournament selection within the neighborhood
    parent1 = max(random.sample(neighbors, 2), key=lambda c: c.fitness)
    parent2 = max(random.sample(neighbors, 2), key=lambda c: c.fitness)
    
    # Crossover and Mutation
    candidate_route = order_crossover(parent1.route, parent2.route)
    candidate_route = mutate(candidate_route)
    
    # Evaluation
    candidate_fitness, candidate_dist = evaluate_route_fitness(candidate_route)
    
    # Compare and return replacement choice
    if candidate_fitness > current_cell.fitness:
        return candidate_route, candidate_fitness, candidate_dist
    return current_cell.route, current_cell.fitness, current_cell.distance

# Evolutionary Loop
best_overall_distance = float('inf')
best_overall_route = None
history = []

for iteration in range(MAX_ITERATIONS):
    # Prepare temporary grid to hold next generation updates concurrently
    next_generation = [[None for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
    
    # Simulate Parallel execution of cells using a ThreadPoolExecutor
    with ThreadPoolExecutor() as executor:
        futures = {}
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                futures[(x, y)] = executor.submit(update_cell_parallel, x, y)
        
        for (x, y), future in futures.items():
            route, fit, dist = future.result()
            next_generation[x][y] = (route, fit, dist)
            
    # Update the population grid simultaneously
    for x in range(GRID_SIZE):
        for y in range(GRID_SIZE):
            grid[x][y].route = next_generation[x][y][0]
            grid[x][y].fitness = next_generation[x][y][1]
            grid[x][y].distance = next_generation[x][y][2]
            
            # Track global best
            if grid[x][y].distance < best_overall_distance:
                best_overall_distance = grid[x][y].distance
                best_overall_route = copy.deepcopy(grid[x][y].route)
                
    history.append(best_overall_distance)
    if (iteration + 1) % 25 == 0 or iteration == 0:
        print(f"Iteration {iteration+1:03d} | Best Neighborhood Distance: {best_overall_distance:.2f} km")


# 6. Display the best solution and its fitness value
full_best_route = [0] + [int(node) for node in best_overall_route] + [0]
print(f"Optimal Delivery Sequence: {full_best_route}")
print(f"Minimum Delivery Distance: {best_overall_distance:.2f} km")

# Plot optimization history and best route map
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot Fitness History
axes[0].plot(history, color='orange', linewidth=2)
axes[0].set_title('Convergence History')
axes[0].set_xlabel('Iteration')
axes[0].set_ylabel('Best Distance')
axes[0].grid(True)

# Plot Best Route
axes[1].scatter(locations[1:, 0], locations[1:, 1], color='blue', label='Deliveries')
axes[1].scatter(locations[0, 0], locations[0, 1], color='red', marker='s', s=120, label='Depot')

for i in range(len(full_best_route) - 1):
    pt1 = locations[full_best_route[i]]
    pt2 = locations[full_best_route[i+1]]
    axes[1].annotate('', xy=pt2, xytext=pt1,
                     arrowprops=dict(arrowstyle="->", color="green", lw=1.5))

axes[1].set_title(f'Optimized Delivery Path (Dist: {best_overall_distance:.2f} km)')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()