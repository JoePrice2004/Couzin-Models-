import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from IPython import display

# Ensure proper rendering in Jupyter
  

# Parameters
N = 20  # Number of particles
L = 50.0  # Size of the domain
v0 = 1.0  # Desired speed of particles
r_repulsion = 3.0  # Repulsion zone
r_alignment = 3.5  # Alignment zone
r_attraction = 10.0  # Attraction zone
C = 150.0  # Force constant
dt = 0.1  # Time step
eta = 0.3  # Noise strength
steps = 3000  # Number of simulation steps
K = 100  # Strength of social forces

# Initialize positions and velocities in 3D
positions = np.random.rand(N, 3) * L
velocities = np.random.rand(N, 3) - 0.5
velocities = (velocities.T / np.linalg.norm(velocities, axis=1)).T * v0

# Compute nearest image vector for periodic boundary conditions in 3D
def compute_minimagevec(position1, position2, L):
    r12 = position2 - position1
    return np.where(np.abs(r12) < L / 2, r12, r12 - np.sign(r12) * L)

# Compute forces based on Couzin’s Zonal Model (in 3D)
def compute_couzin_forces(positions, velocities):
    forces = np.zeros_like(positions)
    for i in range(N):
        neighbors = []
        for j in range(N):
            if i != j:
                rij = compute_minimagevec(positions[i], positions[j], L)
                dist = np.linalg.norm(rij)
                if dist < r_repulsion:
                    forces[i] -= rij / dist  # Repulsion force
                elif dist < r_alignment: 
                    neighbors.append(j)  # Neighbor for alignment
                elif dist < r_attraction:
                    forces[i] += rij / dist  # Attraction force
        
        # Alignment with neighbors
        if neighbors:
            avg_velocity = np.mean(velocities[neighbors], axis=0)
            forces[i] += (avg_velocity - velocities[i]) * 0.1  # Align force
    
    return forces

# Compute Swarm Cohesion (average distance to center of mass)  <-- NEW FUNCTION
def compute_swarm_cohesion(positions):
    # Compute unwrapped center of mass
    angles = positions * (2 * np.pi / L)  # Convert to angular representation
    com_x = np.arctan2(np.mean(np.sin(angles), axis=0), np.mean(np.cos(angles), axis=0)) * (L / (2 * np.pi))
    
    # Compute distances while considering periodicity to fix plot spiking issue 
    distances = np.linalg.norm(compute_minimagevec(positions, com_x, L), axis=1)
    
    return np.mean(distances)  # Lower value = more cohesion


# Update positions and velocities in 3D
def update(positions, velocities):
    forces = compute_couzin_forces(positions, velocities)
    velocities += forces * dt
    velocities = (velocities.T / np.linalg.norm(velocities, axis=1)).T * v0
    positions = (positions + velocities * dt) % L  # Apply periodic boundary conditions
    return positions, velocities

# Initialize figure for two plots (3D simulation + 2D cohesion graph)
fig = plt.figure(figsize=(12, 6))
ax1 = fig.add_subplot(121, projection='3d')  # 3D scatter plot
ax2 = fig.add_subplot(122)  # 2D graph for Swarm Cohesion

plt.ion()  # Enable interactive mode

cohesion_values = []  # Store swarm cohesion values

for t in range(steps):
    for _ in range(4):  # Internal updates per step
        positions, velocities = update(positions, velocities)

    # Clear and redraw 3D particle simulation
    ax1.clear()
    ax1.scatter(positions[:, 0], positions[:, 1], positions[:, 2], c='b')
    ax1.set_xlim(0, L)
    ax1.set_ylim(0, L)
    ax1.set_zlim(0, L)
    ax1.set_title(f"Step: {t+1}")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")

    # Compute and plot swarm cohesion
    cohesion_values.append(compute_swarm_cohesion(positions))
    ax2.clear()
    ax2.plot(cohesion_values, label="Swarm Cohesion", color='r') 
    ax2.set_xlabel("Time Step")
    ax2.set_ylabel("Avg. Distance to Center of Mass")
    ax2.set_title("Swarm Cohesion Over Time")
    ax2.legend()
    ax2.set_ylim(0, L/2)  # Keep y-axis in range [0, L/2] for visibility

    # Force Matplotlib to update display
    display.clear_output(wait=True)
    display.display(fig)
    plt.draw()
    plt.pause(0.01)  # Reduce pause time for smoother updates

plt.ioff()  # Disable interactive mode
plt.show()  # Show final state