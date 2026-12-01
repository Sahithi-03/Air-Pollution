#This file contains the followig functions:
# solve_forward_2D(D, U, T, Nt, dx, dy, xy0, S=None)
# find_frame(x,y) <- for plotting and animation
# plot_snapshots(c, x, y, T, frame)
# animate_3D(c, x, y, T, frame, interval_ms=100, frame_skip=10)
# evaluate_objective(c, x, y, T, region, mode="cumulative"):
# 
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def solve_forward_2D_xy(D, Ux, Uy, T, Nt, dx, dy, xy0, S=None):
    """
    Solve a 2D advection-diffusion step forward in time on an (nx, ny) grid.

    INPUTS:
    D   : diffusion coefficient
    Ux   : x-diriection advection velocity
    Uy   : y-diriection advection velocity
    T   : total simulation time
    Nt  : number of time steps
    dx  : grid spacing in x
    dy  : grid spacing in y
    xy0 : 2D initial condition array of shape (nx, ny)

    OUTPUTS:
    c   : solution array of shape (Nt + 1, nx, ny), or None if unstable
    """
    if xy0 is None:
        raise ValueError("xy0 must be a 2D numpy array of initial conditions, not None. This could be a result of a previous simulation...")

    xy0 = np.asarray(xy0, dtype=float)
    nx, ny = xy0.shape
    dt = T / Nt
    if S is None:
            S = lambda t: np.zeros_like(xy0)
    ax = D * dt / (dx ** 2)
    ay = D * dt / (dy ** 2)
    bx = Ux * dt / (2.0 * dx)
    by = Uy * dt / (2.0 * dy)

    # Explicit stability checks (diffusion CFL + central-difference advection bound)
    if ax + ay > 0.5 or abs(bx) > ax or abs(by) > ay:
        print(f"UNSTABLE: ax={ax:.4g}, ay={ay:.4g}, bx={bx:.4g}, by={by:.4g}")
        return None

    # deal with x and y seperatelt, these are still stored in c[k] as (x,y) arrays for all timesteps in 
    # 1D operators for x (size nx) and y (size ny)
    # Using central difference for advection + 2nd-order central difference for diffusion
    #
    #
    Lx = sp.diags(
        [ax + bx, -2.0 * ax, ax - bx],
        offsets=[-1, 0, 1],
        shape=(nx, nx),
        format="csr",
    )
    Ly = sp.diags(
        [ay + by, -2.0 * ay, ay - by],
        offsets=[-1, 0, 1],
        shape=(ny, ny),
        format="csr",
    )

    Ix = sp.eye(nx, format="csr")
    Iy = sp.eye(ny, format="csr")

    # 2D transition matrix on flattened state of length nx * ny: c_{n+1} = A @ c_n
    # kron is the Kronecker product, which is used to construct the 2D operator from the 1D operators
    A = sp.eye(nx * ny, format="csr") + sp.kron(Lx, Iy, format="csr") + sp.kron(Ix, Ly, format="csr")

    c = np.zeros((Nt + 1, nx, ny), dtype=float)
    c[0] = xy0

    state = xy0.ravel().copy()
    for i in range(Nt):
        state = A @ state
        #the reshape changes it to a 2D array of shape (nx, ny) for the BC implementation
        state = state.reshape((nx, ny))

        source_t = np.asarray(S(i * dt), dtype=float)
        if source_t.shape != xy0.shape:
            raise ValueError("S(t) must have the same shape as xy0")
        state += dt * source_t
        #BC's
        state[0, :] = 0.0
        state[-1, :] = 0.0
        state[:, 0] = 0.0
        state[:, -1] = 0.0

        c[i + 1] = state
        state = state.ravel()   
        # flatten it again for the next A @ state

    return c

def solve_forward_2D(D, U, T, Nt, dx, dy, xy0, S=None):
    """
    Solve a 2D advection-diffusion step forward in time on an (nx, ny) grid.

    INPUTS:
    D   : diffusion coefficient
    U   : constant advection velocity
    T   : total simulation time
    Nt  : number of time steps
    dx  : grid spacing in x
    dy  : grid spacing in y
    xy0 : 2D initial condition array of shape (nx, ny)
    S   : Source term

    OUTPUTS:
    c   : solution array of shape (Nt + 1, nx, ny), or None if unstable
    """
    if xy0 is None:
        raise ValueError("xy0 must be a 2D numpy array of initial conditions, not None. This could be a result of a previous simulation...")

    xy0 = np.asarray(xy0, dtype=float)
    nx, ny = xy0.shape
    dt = T / Nt
    if S is None:
        S = lambda t: np.zeros_like(xy0)
    ax = D * dt / (dx ** 2)
    ay = D * dt / (dy ** 2)
    bx = U * dt / (2.0 * dx)
    by = U * dt / (2.0 * dy)

    # Explicit stability checks (diffusion CFL + central-difference advection bound)
    if ax + ay > 0.5 or abs(bx) > ax or abs(by) > ay:
        print(f"UNSTABLE: ax={ax:.4g}, ay={ay:.4g}, bx={bx:.4g}, by={by:.4g}")
        return None

    # deal with x and y seperatelt, these are still stored in c[k] as (x,y) arrays for all timesteps in
    # 1D operators for x (size nx) and y (size ny)
    # Using central difference for advection + 2nd-order central difference for diffusion
    #
    #
    Lx = sp.diags(
        [ax + bx, -2.0 * ax, ax - bx],
        offsets=[-1, 0, 1],
        shape=(nx, nx),
        format="csr",
    )
    Ly = sp.diags(
        [ay + by, -2.0 * ay, ay - by],
        offsets=[-1, 0, 1],
        shape=(ny, ny),
        format="csr",
    )

    Ix = sp.eye(nx, format="csr")
    Iy = sp.eye(ny, format="csr")

    # 2D transition matrix on flattened state of length nx * ny: c_{n+1} = A @ c_n
    # kron is the Kronecker product, which is used to construct the 2D operator from the 1D operators
    A = sp.eye(nx * ny, format="csr") + sp.kron(Lx, Iy, format="csr") + sp.kron(Ix, Ly, format="csr")

    c = np.zeros((Nt + 1, nx, ny), dtype=float)
    c[0] = xy0

    state = xy0.ravel().copy()
    for i in range(Nt):
        state = A @ state
        #the reshape changes it to a 2D array of shape (nx, ny) for the BC implementation
        state = state.reshape((nx, ny))
        #source contribution
        source_t = np.asarray(S(i * dt), dtype=float)
        if source_t.shape != xy0.shape:
            raise ValueError("S(t) must have the same shape as xy0")
        state += dt * source_t
        #BC's
        state[0, :] = 0.0
        state[-1, :] = 0.0
        state[:, 0] = 0.0
        state[:, -1] = 0.0

        c[i + 1] = state
        state = state.ravel()
        # flatten it again for the next A @ state

    return c

def plot_snapshots(c, x, y, T, frame):
    """
    Plot initial, midpoint, and final concentration fields side by side.
    frame is [xmin, xmax, ymin, ymax] for the plot limits
    """
    indices = [10, len(c) // 2, len(c) - 1]
    times = np.linspace(0.0, T, len(c))
    vmin, vmax = c.min(), c.max()

    fig, axes = plt.subplots(1, len(indices), figsize=(14, 4), constrained_layout=True)
    for ax_plot, idx in zip(axes, indices):
        # transpose so x is horizontal and y is vertical
        im = ax_plot.pcolormesh(x, y, c[idx].T, shading="auto", vmin=vmin, vmax=vmax, cmap="viridis")
        ax_plot.set_title(f"t = {times[idx]:.2f}")
        ax_plot.set_xlabel("x")
        ax_plot.set_ylabel("y")

        ax_plot.set_xlim(frame[0], frame[1])
        ax_plot.set_ylim(frame[2], frame[3])
        ax_plot.set_aspect("equal")

    fig.colorbar(im, ax=axes, label="Concentration c")
    plt.show()
def find_frame(x,y):
    """
        Return [xmin, xmax, ymin, ymax] covering the central fifth of the domain.
    """
    xmid = (x[0] + x[-1]) / 2.0
    ymid = (y[0] + y[-1]) / 2.0
    xhalf = (x[-1] - x[0]) / 10.0
    yhalf = (y[-1] - y[0]) / 10.0
    return [xmid - xhalf, xmid + xhalf, ymid - yhalf, ymid + yhalf]


def animate_3D(c, x, y, T, frame, interval_ms=100, frame_skip=10):
    """Animate the concentration surface over time within frame."""

    #we have to mask the points for 3d or the surface plot spills out
    x_mask = (x >= frame[0]) & (x <= frame[1])
    y_mask = (y >= frame[2]) & (y <= frame[3])
    x_view = x[x_mask]
    y_view = y[y_mask]
    if x_view.size == 0 or y_view.size == 0:
        raise ValueError("frame must overlap the x and y coordinate ranges")

    X, Y = np.meshgrid(x_view, y_view, indexing="ij")
    Z = c[:, x_mask, :][:, :, y_mask]
    times = np.linspace(0.0, T, len(c))
    z_min = min(0.0, float(Z.min()))
    z_max = float(Z.max())
    if z_min == z_max:
        z_max = z_min + 1.0

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("c(x, y, t)")
    ax.set_xlim(frame[0], frame[1])
    ax.set_ylim(frame[2], frame[3])
    ax.set_zlim(z_min, z_max)
    ax.set_title(f"Concentration at t = {times[0]:.2f}")

    surface = [ax.plot_surface(X, Y, Z[0], cmap="viridis", vmin=z_min, vmax=z_max)]

    def update(frame_idx):
        surface[0].remove()
        surface[0] = ax.plot_surface(
            X, Y, Z[frame_idx], cmap="viridis", vmin=z_min, vmax=z_max
        )
        ax.set_title(f"Concentration at t = {times[frame_idx]:.2f}")
        return (surface[0],)

    frame_indices = list(range(0, len(c), frame_skip))
    if frame_indices[-1] != len(c) - 1:
        frame_indices.append(len(c) - 1)
    anim = FuncAnimation(
        fig, update, frames=frame_indices, interval=interval_ms, blit=False
    )
    plt.close(fig)
    return anim

def evaluate_objective(c, x, y, T, region, mode="cumulative"):
    ''' c : ndarray of shape (Nt + 1, Nx, Ny) from solver
    x, y : 1d coordinate arrays
    T : total simulation time
    region : [xmin, xmax, ymin, ymax] defining target subdomain omega
    mode : "final", "cumulative", "mean_cumulative", or "peak"
    '''
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    dt = T / (c.shape[0] - 1)

    xmin, xmax, ymin, ymax = region
    x_mask = (x >= xmin) & (x <= xmax)
    y_mask = (y >= ymin) & (y <= ymax)

    if not np.any(x_mask) or not np.any(y_mask):
        raise ValueError("Target region doesn't overlap the spatial grid.")

    # Slice (Nt + 1, nx_sub, ny_sub) - axis 1 is x, axis 2 is y
    sub_c = c[:, x_mask, :][:, :, y_mask]

    # Mass inside omega at each timestep: shape (Nt + 1,)
    mass_t = np.sum(sub_c, axis=(1, 2)) * dx * dy
    if mode == "final":
        return float(mass_t[-1])
    elif mode == "cumulative":
        return float(np.trapezoid(mass_t, dx=dt))
    elif mode == "mean_cumulative":
        area = (np.sum(x_mask) * dx) * (np.sum(y_mask) * dy)
        return float(np.trapezoid(mass_t / area, dx=dt))
    else:
        raise ValueError("mode must be 'final', 'cumulative', 'mean_cumulative', or 'peak'")


