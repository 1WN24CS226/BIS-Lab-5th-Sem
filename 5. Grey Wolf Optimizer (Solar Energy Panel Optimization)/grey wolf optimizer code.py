import numpy as np
import matplotlib.pyplot as plt

# Define the Solar Irradiance Objective Function (to be maximized)
def calculate_solar_irradiance(position):
    # position[0] = tilt angle (0 to 90 degrees)
    # position[1] = azimuth angle (-90 to 90 degrees)
    tilt, azimuth = position[0], position[1]
    
    # Ideal tilt and azimuth based on a simulated location (e.g., latitude 35 degrees North)
    # We create a synthetic fitness landscape simulating daily solar energy output
    optimal_tilt = 35.0
    optimal_azimuth = 0.0 # Facing directly South
    
    # Calculate loss based on deviation from optimal angles
    tilt_loss = (tilt - optimal_tilt) ** 2
    azimuth_loss = (azimuth - optimal_azimuth) ** 2
    
    # Max potential energy output is 1000 kWh/day
    total_energy = 1000.0 - 0.1 * tilt_loss - 0.05 * azimuth_loss
    return total_energy

def grey_wolf_optimization(objective_func, num_wolves=30, max_iter=100, dim=2, bounds=None):
    # bounds: list of tuples [(min, max), (min, max)]
    lower_bounds = np.array([b[0] for b in bounds])
    upper_bounds = np.array([b[1] for b in bounds])
    
    # 1. Initialize a population of N grey wolves randomly
    positions = np.random.uniform(lower_bounds, upper_bounds, (num_wolves, dim))
    
    # Initialize Alpha, Beta, Delta positions and fitness (maximize fitness)
    alpha_pos = np.zeros(dim)
    alpha_fit = -float('inf')
    
    beta_pos = np.zeros(dim)
    beta_fit = -float('inf')
    
    delta_pos = np.zeros(dim)
    delta_fit = -float('inf')
    
    history = []
    
    # Main Loop
    for l in range(max_iter):
        # 2. & 3. Evaluate and update Alpha, Beta, Delta
        for i in range(num_wolves):
            # Clip boundary violations
            positions[i] = np.clip(positions[i], lower_bounds, upper_bounds)
            
            fitness = objective_func(positions[i])
            
            if fitness > alpha_fit:
                delta_fit = beta_fit
                delta_pos = beta_pos.copy()
                beta_fit = alpha_fit
                beta_pos = alpha_pos.copy()
                alpha_fit = fitness
                alpha_pos = positions[i].copy()
                
            elif fitness > beta_fit:
                delta_fit = beta_fit
                delta_pos = beta_pos.copy()
                beta_fit = fitness
                beta_pos = positions[i].copy()
                
            elif fitness > delta_fit:
                delta_fit = fitness
                delta_pos = positions[i].copy()
                
        # 4. Initialize parameter a (linearly decreases from 2 to 0)
        a = 2 - l * (2 / max_iter)
        
        # 5. Update positions
        for i in range(num_wolves):
            for j in range(dim):
                # Equations for Alpha
                r1, r2 = np.random.rand(), np.random.rand()
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = abs(C1 * alpha_pos[j] - positions[i, j])
                X1 = alpha_pos[j] - A1 * D_alpha
                
                # Equations for Beta
                r1, r2 = np.random.rand(), np.random.rand()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * beta_pos[j] - positions[i, j])
                X2 = beta_pos[j] - A2 * D_beta
                
                # Equations for Delta
                r1, r2 = np.random.rand(), np.random.rand()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * delta_pos[j] - positions[i, j])
                X3 = delta_pos[j] - A3 * D_delta
                
                # Update position based on average
                positions[i, j] = (X1 + X2 + X3) / 3
                
        history.append(alpha_fit)
        
    return alpha_pos, alpha_fit, history


# Bounds: Tilt [0, 90] and Azimuth [-90, 90]
bounds = [(0, 90), (-90, 90)]

# Run GWO
best_angles, best_energy, fitness_history = grey_wolf_optimization(
    calculate_solar_irradiance,
    num_wolves=20,
    max_iter=50,
    dim=2,
    bounds=bounds
)

print(f"Best Tilt Angle (Alpha): {best_angles[0]:.2f} degrees")
print(f"Best Azimuth Angle (Alpha): {best_angles[1]:.2f} degrees")
print(f"Optimized Daily Solar Energy: {best_energy:.2f} kWh")

# Plot Convergence Curve
plt.figure(figsize=(8, 5))
plt.plot(fitness_history, color='orange', linewidth=2)
plt.title('GWO Solar Energy Convergence Curve')
plt.xlabel('Iterations')
plt.ylabel('Solar Energy Output (kWh)')
plt.grid(True)
plt.show()

def grey_wolf_optimization_detailed(objective_func, num_wolves=30, max_iter=100, dim=2, bounds=None):
    lower_bounds = np.array([b[0] for b in bounds])
    upper_bounds = np.array([b[1] for b in bounds])
    
    positions = np.random.uniform(lower_bounds, upper_bounds, (num_wolves, dim))
    
    alpha_pos = np.zeros(dim)
    alpha_fit = -float('inf')
    
    beta_pos = np.zeros(dim)
    beta_fit = -float('inf')
    
    delta_pos = np.zeros(dim)
    delta_fit = -float('inf')
    
    for l in range(max_iter):
        for i in range(num_wolves):
            positions[i] = np.clip(positions[i], lower_bounds, upper_bounds)
            fitness = objective_func(positions[i])
            
            if fitness > alpha_fit:
                delta_fit = beta_fit
                delta_pos = beta_pos.copy()
                beta_fit = alpha_fit
                beta_pos = alpha_pos.copy()
                alpha_fit = fitness
                alpha_pos = positions[i].copy()
                
            elif fitness > beta_fit:
                delta_fit = beta_fit
                delta_pos = beta_pos.copy()
                beta_fit = fitness
                beta_pos = positions[i].copy()
                
            elif fitness > delta_fit:
                delta_fit = fitness
                delta_pos = positions[i].copy()
                
        a = 2 - l * (2 / max_iter)
        
        for i in range(num_wolves):
            for j in range(dim):
                r1, r2 = np.random.rand(), np.random.rand()
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = abs(C1 * alpha_pos[j] - positions[i, j])
                X1 = alpha_pos[j] - A1 * D_alpha
                
                r1, r2 = np.random.rand(), np.random.rand()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * beta_pos[j] - positions[i, j])
                X2 = beta_pos[j] - A2 * D_beta
                
                r1, r2 = np.random.rand(), np.random.rand()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * delta_pos[j] - positions[i, j])
                X3 = delta_pos[j] - A3 * D_delta
                
                positions[i, j] = (X1 + X2 + X3) / 3
                
    return (alpha_pos, alpha_fit), (beta_pos, beta_fit), (delta_pos, delta_fit)

# Run GWO and retrieve details for the three leaders
alpha, beta, delta = grey_wolf_optimization_detailed(
    calculate_solar_irradiance,
    num_wolves=20,
    max_iter=50,
    dim=2,
    bounds=bounds
)

print("===========================================================")
print("             GREY WOLF OPTIMIZATION LEADERS                ")
print("===========================================================")
print(f"Alpha Wolf (α)  - Best Solution:")
print(f"  > Position (Tilt, Azimuth): [{alpha[0][0]:.4f}°, {alpha[0][1]:.4f}°]")
print(f"  > Fitness Value (Energy):   {alpha[1]:.4f} kWh\n")

print(f"Beta Wolf (β)   - Second-Best Solution:")
print(f"  > Position (Tilt, Azimuth): [{beta[0][0]:.4f}°, {beta[0][1]:.4f}°]")
print(f"  > Fitness Value (Energy):   {beta[1]:.4f} kWh\n")

print(f"Delta Wolf (δ)  - Third-Best Solution:")
print(f"  > Position (Tilt, Azimuth): [{delta[0][0]:.4f}°, {delta[0][1]:.4f}°]")
print(f"  > Fitness Value (Energy):   {delta[1]:.4f} kWh")
print("===========================================================")


def grey_wolf_optimization_multi_history(objective_func, num_wolves=30, max_iter=100, dim=2, bounds=None):
    lower_bounds = np.array([b[0] for b in bounds])
    upper_bounds = np.array([b[1] for b in bounds])
    
    positions = np.random.uniform(lower_bounds, upper_bounds, (num_wolves, dim))
    
    alpha_pos = np.zeros(dim)
    alpha_fit = -float('inf')
    
    beta_pos = np.zeros(dim)
    beta_fit = -float('inf')
    
    delta_pos = np.zeros(dim)
    delta_fit = -float('inf')
    
    alpha_history = []
    beta_history = []
    delta_history = []
    
    for l in range(max_iter):
        for i in range(num_wolves):
            positions[i] = np.clip(positions[i], lower_bounds, upper_bounds)
            fitness = objective_func(positions[i])
            
            if fitness > alpha_fit:
                delta_fit = beta_fit
                delta_pos = beta_pos.copy()
                beta_fit = alpha_fit
                beta_pos = alpha_pos.copy()
                alpha_fit = fitness
                alpha_pos = positions[i].copy()
                
            elif fitness > beta_fit:
                delta_fit = beta_fit
                delta_pos = beta_pos.copy()
                beta_fit = fitness
                beta_pos = positions[i].copy()
                
            elif fitness > delta_fit:
                delta_fit = fitness
                delta_pos = positions[i].copy()
                
        a = 2 - l * (2 / max_iter)
        
        for i in range(num_wolves):
            for j in range(dim):
                r1, r2 = np.random.rand(), np.random.rand()
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = abs(C1 * alpha_pos[j] - positions[i, j])
                X1 = alpha_pos[j] - A1 * D_alpha
                
                r1, r2 = np.random.rand(), np.random.rand()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * beta_pos[j] - positions[i, j])
                X2 = beta_pos[j] - A2 * D_beta
                
                r1, r2 = np.random.rand(), np.random.rand()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * delta_pos[j] - positions[i, j])
                X3 = delta_pos[j] - A3 * D_delta
                
                positions[i, j] = (X1 + X2 + X3) / 3
        
        # Record fitness state at each iteration
        alpha_history.append(alpha_fit)
        beta_history.append(beta_fit)
        delta_history.append(delta_fit)
                
    return (alpha_pos, alpha_fit, alpha_history), (beta_pos, beta_fit, beta_history), (delta_pos, delta_fit, delta_history)

# Run GWO and get full histories
alpha_res, beta_res, delta_res = grey_wolf_optimization_multi_history(
    calculate_solar_irradiance,
    num_wolves=20,
    max_iter=50,
    dim=2,
    bounds=bounds
)

# Plot all three convergence curves
plt.figure(figsize=(10, 6))
plt.plot(alpha_res[2], label='Alpha Wolf (α) - Best', color='darkorange', linewidth=2.5)
plt.plot(beta_res[2], label='Beta Wolf (β) - 2nd Best', color='royalblue', linewidth=2, linestyle='--')
plt.plot(delta_res[2], label='Delta Wolf (δ) - 3rd Best', color='forestgreen', linewidth=1.5, linestyle=':')

plt.title('GWO Solar Energy Convergence (All Three Leaders)', fontsize=14)
plt.xlabel('Iterations', fontsize=12)
plt.ylabel('Solar Energy Output (kWh)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=11)
plt.show()