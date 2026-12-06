#This file contains the followig functions:
# solve_forward_2D(D_x, D_y, U_x, U_y, T, Nt, dx, dy, xy0, S=None)
# find_frame(x,y) <- for plotting and animation
# plot_snapshots(c, x, y, T, frame)
# animate_3D(c, x, y, T, frame, interval_ms=100, frame_skip=10)
# evaluate_objective(c, x, y, T, region, mode="cumulative"):
# 
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.animation import FuncAnimation

def solve_forward_2D(functDx, functDy, functUx, functUy, T, Nt, dx, dy, Nx = None, Ny = None, xy0 = None, S=None):
    """
    Solve a 2D advection-diffusion step forward in time on an (nx, ny) grid.

    INPUTS:
    Dx  : x-direction diffusion coefficient; a scalar or function of time
    Dy  : y-direction diffusion coefficient; a scalar or function of time
    Ux  : x-direction advection velocity; a scalar or function of time
    Uy  : y-direction advection velocity; a scalar or function of time
    T   : total simulation time
    Nt  : number of time steps
    dx  : grid spacing in x
    dy  : grid spacing in y
    Nx  : number of grid points in x
    Ny  : number of grid points in y
    xy0 : 2D initial condition array of shape (nx, ny)
    S   : optional function of time returning a source array shaped like xy0
    Time-dependent coefficients are evaluated at the start of each time step.

    OUTPUTS:
    c   : solution array of shape (Nt + 1, nx, ny), or None if unstable
    """
    if xy0 is None and S is None:
        raise ValueError("cant have no initial condition and no source term")
    elif xy0 is None and S is not None:
        if Nx is None or Ny is None:
            raise ValueError("Nx and Ny must be specified if xy0 is None")
        else:
            xy0 = np.zeros((Nx, Ny), dtype=float)
            xy0 = S(0)  # initial condition is the source at t=0
    if S is None:
        S = lambda t: np.zeros_like(xy0)

    #setup some params
    xy0 = np.asarray(xy0, dtype=float)
    nx, ny = xy0.shape
    dt = T / Nt

    def coefficient_at_time(coeffFunct, time,):
        value = coeffFunct(time)
        value = np.asarray(value, dtype=float)
        return float(value)

    c = np.zeros((Nt + 1, nx, ny), dtype=float)
    c[0] = xy0

    state = xy0.ravel().copy()
    Ix = sp.eye(nx, format="csr")
    Iy = sp.eye(ny, format="csr")
    for i in range(Nt):
        time = i * dt
        Dx = coefficient_at_time(functDx, time)
        Dy = coefficient_at_time(functDy, time)
        Ux = coefficient_at_time(functUx, time)
        Uy = coefficient_at_time(functUy, time)

        ax = Dx * dt / (dx ** 2)
        ay = Dy * dt / (dy ** 2)
        bx = Ux * dt / (2.0 * dx)
        by = Uy * dt / (2.0 * dy)

        # Check stability at every step because coefficients may change over time.
        if ax + ay > 0.5:
            raise RuntimeError(f"Unstable at t={time:.4g}: ax+ay={ax+ay:.4g} > 0.5")
        # 2(bx^2/ax + by^2/ay) <= 1, written without division
        if (bx != 0 and ax == 0) or (by != 0 and ay == 0) or \
           2 * ((bx**2 / ax if ax else 0) + (by**2 / ay if ay else 0)) > 1:
            raise RuntimeError(f"Unstable (advection-dominated) at t={time:.4g}")
        if abs(bx) > ax or abs(by) > ay:
            print(f"Warning t={time:.4g}: cell Peclet > 2, oscillations possible")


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
        A = sp.eye(nx * ny, format="csr") + sp.kron(Lx, Iy, format="csr") + sp.kron(Ix, Ly, format="csr")

        state = A @ state
        state = state.reshape((nx, ny))

        #source term
        source_t = np.asarray(S(time), dtype=float)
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


def plot_snapshots(c, x, y, T, frame, release_duration=None):
    """
    Plot concentration fields at the start, release end, and final time.
    frame is [xmin, xmax, ymin, ymax] for the plot limits
    """
    dt = T / (len(c) - 1)
    if release_duration is None:
        indices = [0, len(c) // 2, len(c) - 1]
    else:
        release_index = int(round(release_duration / dt))
        if not 0 <= release_index < len(c):
            raise ValueError("release_duration must fall within the simulated time span")
        indices = [0, release_index, len(c) - 1]
    times = np.arange(len(c)) * dt
    x_mask = (x >= frame[0]) & (x <= frame[1])
    y_mask = (y >= frame[2]) & (y <= frame[3])
    visible_c = c[:, x_mask, :][:, :, y_mask]
    mean = float(np.mean(visible_c))
    std = float(np.std(visible_c))
    vmin = mean - 2*std
    vmax = mean + 2*std
    if vmin == vmax:
        vmax = vmin + 1.0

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

def animate_3D(
    c, x, y, T, frame, interval_ms=100, frame_skip=10, z_min=None, z_max=None,
    town=None, snapshot_time=None, snapshot_stem=None,
):
    """Animate the concentration surface and optionally save a static frame."""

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
    if (snapshot_time is None) != (snapshot_stem is None):
        raise ValueError("snapshot_time and snapshot_stem must be provided together")
    if snapshot_time is not None and not 0.0 <= snapshot_time <= T:
        raise ValueError("snapshot_time must fall within the simulated time span")
    mean = float(np.mean(Z))
    std = float(np.std(Z))
    if z_min is None:
        z_min = mean - 2.0 * std
    if z_max is None:
        z_max = mean + 2.0 * std
    if z_min == z_max:
        raise ValueError("z_min and z_max are equal, nothing to animate")

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    if town is not None:
        ax.computed_zorder = False
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("c(x, y, t)")
    ax.set_xlim(frame[0], frame[1])
    ax.set_ylim(frame[2], frame[3])
    town_offset = max(
        (z_max - z_min) * 0.02,
        np.finfo(float).eps * max(1.0, abs(z_max)),
    ) if town is not None else 0.0
    ax.set_zlim(z_min, z_max + town_offset)
    ax.set_title(f"Concentration at t = {times[0]:.2f}")

    town_indices = None
    town_surface_x = None
    town_surface_y = None
    town_surface_values = None
    if town is not None:
        xmin, xmax, ymin, ymax = town
        if xmin > xmax or ymin > ymax:
            raise ValueError("town must be [xmin, xmax, ymin, ymax] with ordered bounds")
        town_center_x = (xmin + xmax) / 2
        town_center_y = (ymin + ymax) / 2
        if not frame[0] <= town_center_x <= frame[1] or not frame[2] <= town_center_y <= frame[3]:
            raise ValueError("town center must fall within the animation frame")
        town_indices = (
            int(np.argmin(np.abs(x_view - town_center_x))),
            int(np.argmin(np.abs(y_view - town_center_y))),
        )
        town_x_mask = (x_view >= xmin) & (x_view <= xmax)
        town_y_mask = (y_view >= ymin) & (y_view <= ymax)
        if np.count_nonzero(town_x_mask) >= 2 and np.count_nonzero(town_y_mask) >= 2:
            town_surface_x, town_surface_y = np.meshgrid(
                x_view[town_x_mask], y_view[town_y_mask], indexing="ij"
            )
            town_surface_values = Z[:, town_x_mask, :][:, :, town_y_mask]

    surface = [ax.plot_surface(
        X, Y, Z[0], cmap="viridis", vmin=z_min, vmax=z_max, zorder=1
    )]
    town_surface = [None]
    town_outline_lines = []
    town_marker = [None]

    def draw_town_highlight(frame_idx):
        town_x_index, town_y_index = town_indices
        if town_surface_values is not None:
            highlighted_z = np.clip(town_surface_values[frame_idx], z_min, z_max) + town_offset
            town_surface[0] = ax.plot_surface(
                town_surface_x,
                town_surface_y,
                highlighted_z,
                color="red",
                alpha=0.45,
                shade=False,
                edgecolor="red",
                linewidth=1.2,
                zorder=2,
            )
            town_outline_lines.extend(ax.plot(
                town_surface_x[:, 0],
                town_surface_y[:, 0],
                highlighted_z[:, 0],
                color="red",
                linewidth=2,
                zorder=3,
            ))
            town_outline_lines.extend(ax.plot(
                town_surface_x[-1, :],
                town_surface_y[-1, :],
                highlighted_z[-1, :],
                color="red",
                linewidth=2,
                zorder=3,
            ))
            town_outline_lines.extend(ax.plot(
                town_surface_x[::-1, -1],
                town_surface_y[::-1, -1],
                highlighted_z[::-1, -1],
                color="red",
                linewidth=2,
                zorder=3,
            ))
            town_outline_lines.extend(ax.plot(
                town_surface_x[0, ::-1],
                town_surface_y[0, ::-1],
                highlighted_z[0, ::-1],
                color="red",
                linewidth=2,
                zorder=3,
            ))
        marker_z = float(
            np.clip(Z[frame_idx, town_x_index, town_y_index], z_min, z_max) + town_offset
        )
        town_marker[0] = ax.scatter(
            [x_view[town_x_index]],
            [y_view[town_y_index]],
            [marker_z],
            color="red",
            edgecolors="white",
            linewidths=1,
            marker="o",
            s=70,
            depthshade=False,
            zorder=4,
        )

    if town_indices is not None:
        draw_town_highlight(0)

    def update(frame_idx):
        surface[0].remove()
        surface[0] = ax.plot_surface(
            X, Y, Z[frame_idx], cmap="viridis", vmin=z_min, vmax=z_max, zorder=1
        )
        artists = [surface[0]]
        if town_marker[0] is not None:
            if town_surface[0] is not None:
                town_surface[0].remove()
            for line in town_outline_lines:
                line.remove()
            town_outline_lines.clear()
            town_marker[0].remove()
            draw_town_highlight(frame_idx)
            if town_surface[0] is not None:
                artists.append(town_surface[0])
            artists.extend(town_outline_lines)
            artists.append(town_marker[0])
        ax.set_title(f"Concentration at t = {times[frame_idx]:.2f}")
        return tuple(artists)

    frame_indices = list(range(0, len(c), frame_skip))
    if frame_indices[-1] != len(c) - 1:
        frame_indices.append(len(c) - 1)
    anim = FuncAnimation(
        fig, update, frames=frame_indices, interval=interval_ms, blit=False
    )
    if snapshot_stem is not None:
        snapshot_index = int(np.argmin(np.abs(times - snapshot_time)))
        update(snapshot_index)
        snapshot_stem = Path(snapshot_stem)
        fig.savefig(snapshot_stem.with_suffix(".pdf"), bbox_inches="tight")
        fig.savefig(snapshot_stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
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


