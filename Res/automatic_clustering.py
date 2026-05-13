import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, make_moons, load_digits
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import davies_bouldin_score
from sklearn.metrics.pairwise import pairwise_distances, pairwise_distances_argmin_min
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist
import time
import warnings

def load_data(dataset_name='iris'):
    """Loads and scales the specified dataset."""
    if dataset_name == 'iris':
        data, true_labels = load_iris(return_X_y=True)
    elif dataset_name == 'moons':
        data, true_labels = make_moons(n_samples=200, noise=0.05, random_state=42)
    elif dataset_name == 'digits':
        data, true_labels = load_digits(return_X_y=True)
    else:
        raise ValueError("Unknown dataset. Use 'iris', 'moons', or 'digits'.")
    
    scaler = MinMaxScaler()
    data_scaled = scaler.fit_transform(data)
    
    print(f"\n--- Loaded Dataset: {dataset_name.upper()} ---")
    print(f"Shape: {data_scaled.shape}")
    print(f"True clusters: {len(np.unique(true_labels))}")
    
    return data_scaled, true_labels

def decode_solution(position, k_max, n_features):
    """
    Helper function to decode a particle's position vector
    into centers and active labels.
    """
    # Cluster Centers (k_max * D)
    centers_flat = position[:k_max * n_features]
    all_centers = centers_flat.reshape(k_max, n_features)
    
    # Activation Thresholds (k_max)
    thresholds = position[k_max * n_features:]
    
    # Find "Active" Clusters (threshold > 0.5)
    active_indices = np.where(thresholds > 0.5)[0]
    
    if len(active_indices) < 2:
        return None, None, None # Invalid for clustering
        
    active_centers = all_centers[active_indices]
    return all_centers, active_centers, active_indices

def get_labels(data, active_centers):
    """Assigns each data point to the nearest active cluster."""
    if active_centers is None:
        return None
    labels, _ = pairwise_distances_argmin_min(data, active_centers)
    return labels

def calculate_db_index(position, data, k_max):
    """Fitness function using Davies-Bouldin Index (Lower is better)."""
    n_features = data.shape[1]
    _, active_centers, _ = decode_solution(position, k_max, n_features)
    
    # DB-index is undefined for < 2 clusters. Penalize this.
    if active_centers is None:
        return np.inf
        
    labels = get_labels(data, active_centers)
    
    try:
        score = davies_bouldin_score(data, labels)
        return score
    except ValueError:
        return np.inf

def calculate_cs_index(position, data, k_max):
    """
    Fitness function using CS-Index (Lower is better).
    Implementation of Equation 2 from the paper.
    """
    n_features = data.shape[1]
    _, active_centers, active_indices = decode_solution(position, k_max, n_features)
    
    if active_centers is None:
        return np.inf
        
    labels = get_labels(data, active_centers)
    n_active_clusters = len(active_indices)
    
    # --- Calculate Numerator: Sum of within-cluster dispersion (Gamma) ---
    sum_gamma = 0
    for i in range(n_active_clusters):
        cluster_points = data[labels == i]
        if len(cluster_points) == 0:
            continue
            
        # Calculate max distance between any two points in this cluster
        if len(cluster_points) > 1:
            intra_dists = pairwise_distances(cluster_points)
            max_dist = np.max(intra_dists)
        else:
            max_dist = 0 # Single-point cluster has 0 dispersion
        
        # This is Gamma(x_n) as per the formula's numerator part
        # Note: The paper's formula is slightly ambiguous.
        # \Gamma(x_n) = \frac{1}{|x_n|} \sum_{i \in x_n} max_{j \in x_n} {dist(i,j)}
        # This is often interpreted as the average of the maximum distance from
        # each point to any other point *in the same cluster*.
        # A simpler interpretation (and more common) is just the cluster diameter.
        # We are using the average max-distance-per-point interpretation:
        
        if len(cluster_points) > 1:
            gamma_i = np.sum(np.max(intra_dists, axis=1)) / len(cluster_points)
        else:
            gamma_i = 0
        sum_gamma += gamma_i

    # --- Calculate Denominator: Sum of min-separation between clusters ---
    sum_min_sep = 0
    if n_active_clusters > 1:
        # Get distances between all active cluster centroids
        centroid_dists = pairwise_distances(active_centers)
        # Set diagonal to infinity so a cluster doesn't find itself
        np.fill_diagonal(centroid_dists, np.inf)
        
        # Find the minimum distance for each cluster to its nearest neighbor
        min_seps = np.min(centroid_dists, axis=1)
        sum_min_sep = np.sum(min_seps)
    
    if sum_min_sep == 0:
        return np.inf # Avoid division by zero
        
    return sum_gamma / sum_min_sep

class BaseOptimizer:
    """A base class to hold common properties and methods."""
    def __init__(self, objective_func, data, n_agents, max_iter, k_max):
        self.objective_func = objective_func
        self.data = data
        self.n_agents = n_agents # n_particles, population_size, n_wolves
        self.max_iter = max_iter
        self.k_max = k_max
        self.n_features = data.shape[1]
        self.dim = (self.k_max * self.n_features) + self.k_max
        
        # --- Solution Boundaries ---
        self.data_min = data.min(axis=0)
        self.data_max = data.max(axis=0)
        lb_centers = np.tile(self.data_min, self.k_max)
        ub_centers = np.tile(self.data_max, self.k_max)
        self.lower_bound = np.concatenate([lb_centers, np.zeros(self.k_max)])
        self.upper_bound = np.concatenate([ub_centers, np.ones(self.k_max)])
        
        # --- Population / Swarm ---
        self.positions = np.zeros((self.n_agents, self.dim))
        self.fitness = np.full(self.n_agents, np.inf)
        
        # --- Global Best ---
        self.gbest_position = np.zeros(self.dim)
        self.gbest_fitness = np.inf
        
        self.convergence_curve = []

    def _init_positions(self):
        """Initialize agent positions within bounds."""
        for i in range(self.n_agents):
            self.positions[i] = self.lower_bound + np.random.rand(self.dim) * (self.upper_bound - self.lower_bound)
            self.fitness[i] = self.objective_func(self.positions[i], self.data, self.k_max)
            if self.fitness[i] < self.gbest_fitness:
                self.gbest_fitness = self.fitness[i]
                self.gbest_position = self.positions[i].copy()
    
    def _clamp_position(self, position):
        """Ensure position stays within problem bounds."""
        return np.clip(position, self.lower_bound, self.upper_bound)
        
    def run(self):
        """Placeholder for the main optimization loop."""
        raise NotImplementedError

class DS_PSO(BaseOptimizer):
    """Dynamic Social Particle Swarm Optimization (DS-PSO)"""
    def __init__(self, objective_func, data, n_agents, max_iter, k_max,
                 w_max=0.9, w_min=0.4, c1=2.0, c2=2.0):
        super().__init__(objective_func, data, n_agents, max_iter, k_max)
        self.w_max, self.w_min, self.c1, self.c2 = w_max, w_min, c1, c2
        
        # DS-PSO specific
        self.velocities = np.zeros((self.n_agents, self.dim))
        self.pbest_positions = self.positions.copy()
        self.pbest_fitness = self.fitness.copy()
        self.social_network = self._init_social_network()
        self.social_k = max(1, self.n_agents // 10) # Top 10%
        
    def _init_social_network(self):
        network = np.random.rand(self.n_agents, self.n_agents) > 0.5
        np.fill_diagonal(network, 0)
        return network.astype(int)

    def _update_social_network(self, i, sorted_indices):
        social_threshold = np.median(self.pbest_fitness)
        top_k_performers = sorted_indices[:self.social_k]
        poor_performers = np.where(self.pbest_fitness > social_threshold)[0]
        
        self.social_network[i, :] = 0
        self.social_network[i, top_k_performers] = 1
        self.social_network[i, poor_performers] = 0
        self.social_network[i, i] = 0

    def _get_lbest(self, i):
        neighbors = np.where(self.social_network[i, :] == 1)[0]
        if len(neighbors) == 0:
            return self.pbest_positions[i]
        best_neighbor_idx = np.argmin(self.pbest_fitness[neighbors])
        best_neighbor_true_idx = neighbors[best_neighbor_idx]
        return self.pbest_positions[best_neighbor_true_idx]

    def run(self):
        self._init_positions()
        self.pbest_positions = self.positions.copy()
        self.pbest_fitness = self.fitness.copy()
        
        for t in range(self.max_iter):
            w = self.w_max - (self.w_max - self.w_min) * (t / self.max_iter)
            
            sorted_indices = np.argsort(self.pbest_fitness)
            
            for i in range(self.n_agents):
                # Update pbest
                if self.fitness[i] < self.pbest_fitness[i]:
                    self.pbest_fitness[i] = self.fitness[i]
                    self.pbest_positions[i] = self.positions[i].copy()
                
                # Update social network (Alg 3)
                self._update_social_network(i, sorted_indices)
                
                # Get lbest (social best)
                lbest_pos = self._get_lbest(i)
                
                # Update Velocity (Alg 4)
                r1, r2 = np.random.rand(), np.random.rand()
                cognitive_v = self.c1 * r1 * (self.pbest_positions[i] - self.positions[i])
                social_v = self.c2 * r2 * (lbest_pos - self.positions[i])
                self.velocities[i] = (w * self.velocities[i]) + cognitive_v + social_v
                
                # Update Position (Alg 4)
                self.positions[i] = self.positions[i] + self.velocities[i]
                self.positions[i] = self._clamp_position(self.positions[i])
                
                # Evaluate new position
                self.fitness[i] = self.objective_func(self.positions[i], self.data, self.k_max)

            # Update gbest after all particles move
            best_particle_idx = np.argmin(self.fitness)
            if self.fitness[best_particle_idx] < self.gbest_fitness:
                self.gbest_fitness = self.fitness[best_particle_idx]
                self.gbest_position = self.positions[best_particle_idx].copy()
                
            self.convergence_curve.append(self.gbest_fitness)
        return self.gbest_position, self.gbest_fitness

class PSO(BaseOptimizer):
    """Standard Particle Swarm Optimization (PSO)"""
    def __init__(self, objective_func, data, n_agents, max_iter, k_max,
                 w=0.729, c1=1.494, c2=1.494):
        super().__init__(objective_func, data, n_agents, max_iter, k_max)
        self.w, self.c1, self.c2 = w, c1, c2
        self.velocities = np.zeros((self.n_agents, self.dim))
        self.pbest_positions = self.positions.copy()
        self.pbest_fitness = self.fitness.copy()

    def run(self):
        self._init_positions()
        self.pbest_positions = self.positions.copy()
        self.pbest_fitness = self.fitness.copy()
        
        for t in range(self.max_iter):
            for i in range(self.n_agents):
                # Update pbest
                if self.fitness[i] < self.pbest_fitness[i]:
                    self.pbest_fitness[i] = self.fitness[i]
                    self.pbest_positions[i] = self.positions[i].copy()
                    
                    # Update gbest
                    if self.fitness[i] < self.gbest_fitness:
                        self.gbest_fitness = self.fitness[i]
                        self.gbest_position = self.positions[i].copy()

                # Update Velocity (Standard PSO formula)
                r1, r2 = np.random.rand(), np.random.rand()
                cognitive_v = self.c1 * r1 * (self.pbest_positions[i] - self.positions[i])
                social_v = self.c2 * r2 * (self.gbest_position - self.positions[i])
                self.velocities[i] = (self.w * self.velocities[i]) + cognitive_v + social_v
                
                # Update Position
                self.positions[i] = self.positions[i] + self.velocities[i]
                self.positions[i] = self._clamp_position(self.positions[i])
                
                # Evaluate new position
                self.fitness[i] = self.objective_func(self.positions[i], self.data, self.k_max)

            self.convergence_curve.append(self.gbest_fitness)
        return self.gbest_position, self.gbest_fitness

class GA(BaseOptimizer):
    """Genetic Algorithm (GA)"""
    def __init__(self, objective_func, data, n_agents, max_iter, k_max,
                 crossover_rate=0.8, mutation_rate=0.01):
        super().__init__(objective_func, data, n_agents, max_iter, k_max)
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate

    def _selection(self, k=3):
        """Tournament selection."""
        parent_idx = np.random.randint(0, self.n_agents)
        for _ in range(k-1):
            idx = np.random.randint(0, self.n_agents)
            if self.fitness[idx] < self.fitness[parent_idx]:
                parent_idx = idx
        return self.positions[parent_idx]

    def _crossover(self, p1, p2):
        """Arithmetic crossover."""
        if np.random.rand() < self.crossover_rate:
            alpha = np.random.rand()
            c1 = alpha * p1 + (1 - alpha) * p2
            c2 = (1 - alpha) * p1 + alpha * p2
            return c1, c2
        return p1.copy(), p2.copy()

    def _mutate(self, child):
        """Gaussian mutation."""
        for i in range(self.dim):
            if np.random.rand() < self.mutation_rate:
                scale = (self.upper_bound[i] - self.lower_bound[i]) * 0.1
                mutation = np.random.normal(0, scale)
                child[i] += mutation
        return self._clamp_position(child)

    def run(self):
        self._init_positions()
        
        for t in range(self.max_iter):
            # Elitism: Keep the best agent
            best_idx = np.argmin(self.fitness)
            new_positions = [self.positions[best_idx].copy()]
            
            # Generate the rest of the population
            while len(new_positions) < self.n_agents:
                p1 = self._selection()
                p2 = self._selection()
                c1, c2 = self._crossover(p1, p2)
                c1 = self._mutate(c1)
                c2 = self._mutate(c2)
                new_positions.append(c1)
                if len(new_positions) < self.n_agents:
                    new_positions.append(c2)
            
            self.positions = np.array(new_positions)
            
            # Evaluate the new population
            for i in range(self.n_agents):
                self.fitness[i] = self.objective_func(self.positions[i], self.data, self.k_max)
            
            # Update gbest
            best_idx = np.argmin(self.fitness)
            if self.fitness[best_idx] < self.gbest_fitness:
                self.gbest_fitness = self.fitness[best_idx]
                self.gbest_position = self.positions[best_idx].copy()
                
            self.convergence_curve.append(self.gbest_fitness)
        return self.gbest_position, self.gbest_fitness

class GWO(BaseOptimizer):
    """Grey Wolf Optimizer (GWO)"""
    def __init__(self, objective_func, data, n_agents, max_iter, k_max):
        super().__init__(objective_func, data, n_agents, max_iter, k_max)
        self.alpha_pos, self.beta_pos, self.delta_pos = np.zeros(self.dim), np.zeros(self.dim), np.zeros(self.dim)
        self.alpha_fit, self.beta_fit, self.delta_fit = np.inf, np.inf, np.inf

    def run(self):
        self._init_positions()
        
        for t in range(self.max_iter):
            # Update Alpha, Beta, Delta wolves
            sorted_indices = np.argsort(self.fitness)
            self.alpha_pos = self.positions[sorted_indices[0]].copy()
            self.alpha_fit = self.fitness[sorted_indices[0]]
            self.beta_pos = self.positions[sorted_indices[1]].copy()
            self.beta_fit = self.fitness[sorted_indices[1]]
            self.delta_pos = self.positions[sorted_indices[2]].copy()
            self.delta_fit = self.fitness[sorted_indices[2]]
            
            # Update gbest (same as alpha)
            if self.alpha_fit < self.gbest_fitness:
                self.gbest_fitness = self.alpha_fit
                self.gbest_position = self.alpha_pos.copy()
            
            self.convergence_curve.append(self.gbest_fitness)
            
            # 'a' parameter decreases linearly from 2 to 0
            a = 2 - t * (2 / self.max_iter)
            
            # Update positions of Omega wolves
            for i in range(self.n_agents):
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A1, C1 = 2 * a * r1 - a, 2 * r2
                D_alpha = np.abs(C1 * self.alpha_pos - self.positions[i])
                X1 = self.alpha_pos - A1 * D_alpha
                
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A2, C2 = 2 * a * r1 - a, 2 * r2
                D_beta = np.abs(C2 * self.beta_pos - self.positions[i])
                X2 = self.beta_pos - A2 * D_beta
                
                r1, r2 = np.random.rand(self.dim), np.random.rand(self.dim)
                A3, C3 = 2 * a * r1 - a, 2 * r2
                D_delta = np.abs(C3 * self.delta_pos - self.positions[i])
                X3 = self.delta_pos - A3 * D_delta
                
                # New position is the average of the 3 influences
                self.positions[i] = self._clamp_position((X1 + X2 + X3) / 3)
                
            # Evaluate all new positions
            for i in range(self.n_agents):
                self.fitness[i] = self.objective_func(self.positions[i], self.data, self.k_max)
                
        return self.gbest_position, self.gbest_fitness

def plot_clusters(solution, data, k_max, title=""):
    """
    Decodes the best solution and plots the resulting clusters.
    Uses PCA for visualization if data dimension > 2.
    """
    n_features = data.shape[1]
    all_centers, active_centers, active_indices = decode_solution(solution, k_max, n_features)
    
    if active_centers is None:
        print(f"{title}: No valid clusters found (<= 1).")
        return 0
        
    labels = get_labels(data, active_centers)
    n_found = len(active_indices)
    
    # --- PCA for Visualization if n_features > 2 ---
    if n_features > 2:
        pca = PCA(n_components=2, random_state=42)
        data_2d = pca.fit_transform(data)
        active_centers_2d = pca.transform(active_centers)
        
        # Transform inactive centers for plotting
        inactive_indices = np.setdiff1d(np.arange(k_max), active_indices)
        if len(inactive_indices) > 0:
            inactive_centers = all_centers[inactive_indices]
            inactive_centers_2d = pca.transform(inactive_centers)
        else:
            inactive_centers_2d = np.array([])
            
        plot_data = data_2d
        plot_active_centers = active_centers_2d
        plot_inactive_centers = inactive_centers_2d
    else:
        plot_data = data
        plot_active_centers = active_centers
        inactive_indices = np.setdiff1d(np.arange(k_max), active_indices)
        if len(inactive_indices) > 0:
            plot_inactive_centers = all_centers[inactive_indices]
        else:
            plot_inactive_centers = np.array([])
    # --- End PCA ---

    plt.scatter(plot_data[:, 0], plot_data[:, 1], c=labels, cmap='viridis', s=50, alpha=0.7)
    plt.scatter(plot_active_centers[:, 0], plot_active_centers[:, 1], c='red', marker='X', s=200, edgecolor='black', label='Active Centers')
    
    if plot_inactive_centers.shape[0] > 0:
        plt.scatter(plot_inactive_centers[:, 0], plot_inactive_centers[:, 1], c='gray', marker='o', s=100, alpha=0.3, label='Inactive Centers')
        
    plt.title(f"{title} (Found {n_found} clusters)")
    plt.xlabel("Feature 1 (or PCA1)")
    plt.ylabel("Feature 2 (or PCA2)")
    plt.legend()
    plt.grid(True)
    return n_found

def main():
    warnings.filterwarnings('ignore', category=RuntimeWarning) # Suppress warnings
    warnings.filterwarnings('ignore', category=UserWarning) # Suppress UserWarning from sklearn
    
    # --- Parameters ---
    N_AGENTS = 40      # Population size for all algos
    MAX_ITER = 200     # Max iterations
    FITNESS_FUNC_NAME = 'cs'  # 'cs' or 'db'

    # --- Datasets to run ---
    # We define a list of tuples: (dataset_name, k_max_to_search)
    datasets_to_run = [
        ('iris', 5),    # True = 3
        ('moons', 4),   # True = 2
        ('digits', 15)  # True = 10
    ]
    
    if FITNESS_FUNC_NAME == 'cs':
        fitness_func = calculate_cs_index
    else:
        fitness_func = calculate_db_index
        
    print(f"Global Settings: Agents={N_AGENTS}, Iterations={MAX_ITER}, Fitness Func={FITNESS_FUNC_NAME.upper()}")

    # --- Main Loop: Iterate over all datasets ---
    for dataset_name, k_max in datasets_to_run:
        
        # --- Load Data ---
        data, true_labels = load_data(dataset_name)
        
        # --- Define Optimizers ---
        # We re-define them here to reset them for the new dataset
        optimizers = {
            "DS-PSO": DS_PSO(fitness_func, data, N_AGENTS, MAX_ITER, k_max),
            "PSO": PSO(fitness_func, data, N_AGENTS, MAX_ITER, k_max),
            "GA": GA(fitness_func, data, N_AGENTS, MAX_ITER, k_max),
            "GWO": GWO(fitness_func, data, N_AGENTS, MAX_ITER, k_max)
        }
        
        results = {}
        
        # --- Run Optimizers ---
        for name, opt in optimizers.items():
            print(f"  Running {name}...")
            start_time = time.time()
            best_sol, best_fit = opt.run()
            end_time = time.time()
            
            results[name] = {
                "solution": best_sol,
                "fitness": best_fit,
                "time": end_time - start_time,
                "convergence": opt.convergence_curve
            }
            print(f"  {name} finished in {results[name]['time']:.2f}s. Best Fitness: {best_fit:.4f}")

        # --- Plot Results ---
        
        # Plot Convergence Curves
        plt.figure(figsize=(12, 6))
        for name, res in results.items():
            plt.plot(res['convergence'], label=name)
        plt.title(f"Convergence Curves for {dataset_name.upper()} ({FITNESS_FUNC_NAME.upper()}-Index)")
        plt.xlabel("Iteration")
        plt.ylabel("Best Fitness")
        plt.legend()
        plt.grid(True)
        plt.show()

        # Plot Cluster Results
        num_algos = len(optimizers)
        plt.figure(figsize=(6 * num_algos, 6))
        
        print(f"\nFinal Cluster Counts for {dataset_name.upper()}:")
        for i, (name, res) in enumerate(results.items()):
            plt.subplot(1, num_algos, i + 1)
            title = f"{name}\nFit: {res['fitness']:.4f}"
            n_found = plot_clusters(res['solution'], data, k_max, title)
            print(f"  {name} found {n_found} clusters.")
        
        plt.suptitle(f"Clustering Results for {dataset_name.upper()}", fontsize=16, y=1.02)
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()