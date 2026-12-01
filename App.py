import io
import warnings

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import root
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
)

# ------------------------- Page setup -------------------------
st.set_page_config(page_title="2D Phase Portrait", layout="wide")
st.title("2D Phase Portrait & Equilibrium Analysis")
st.caption("Enter a two-dimensional autonomous system and view its phase portrait.")

# ------------------------- Sidebar inputs --------------------
st.sidebar.header("System of Equations")
f_text = st.sidebar.text_input("dx/dt = f(x,y)", value="y")
g_text = st.sidebar.text_input("dy/dt = g(x,y)", value="x - x**3")

st.sidebar.markdown("---")
st.sidebar.header("Plot Window")
xmin = st.sidebar.number_input("x minimum", value=-10.0, step=1.0)
xmax = st.sidebar.number_input("x maximum", value=10.0, step=1.0)
ymin = st.sidebar.number_input("y minimum", value=-10.0, step=1.0)
ymax = st.sidebar.number_input("y maximum", value=10.0, step=1.0)
density = st.sidebar.slider("Vector field density", min_value=10, max_value=35, value=22)

st.sidebar.markdown("---")
st.sidebar.header("Trajectory")
show_traj = st.sidebar.checkbox("Show trajectory", value=True)
x0 = st.sidebar.number_input("Initial x", value=1.0, step=0.1)
y0 = st.sidebar.number_input("Initial y", value=1.0, step=0.1)
tmax = st.sidebar.slider("Integration time", min_value=1, max_value=30, value=10)

if xmin >= xmax or ymin >= ymax:
    st.error("Each minimum must be smaller than its corresponding maximum.")
    st.stop()

# ------------------------- Parse expressions ------------------
x, y = sp.symbols("x y")
transforms = standard_transformations + (implicit_multiplication_application,)

try:
    f_expr = parse_expr(
        f_text,
        local_dict={"x": x, "y": y},
        transformations=transforms,
    )

    g_expr = parse_expr(
        g_text,
        local_dict={"x": x, "y": y},
        transformations=transforms,
    )

    unknown_symbols = (f_expr.free_symbols | g_expr.free_symbols) - {x, y}

    if unknown_symbols:
        raise ValueError(
            "Unknown symbols: " + ", ".join(map(str, unknown_symbols))
        )

    f_np = sp.lambdify((x, y), f_expr, modules="numpy")
    g_np = sp.lambdify((x, y), g_expr, modules="numpy")

    jac_expr = sp.Matrix([f_expr, g_expr]).jacobian([x, y])
    jac_np = sp.lambdify((x, y), jac_expr, modules="numpy")

except Exception as err:
    st.error(f"Could not parse the equations: {err}")
    st.stop()


# ------------------------- Numerical functions ----------------
def eval_scalar(fun, xx, yy):
    val = np.asarray(fun(xx, yy))
    val = float(np.real(val))

    if not np.isfinite(val):
        raise ValueError("The vector field returned a non-finite value.")

    return val


def ode_rhs(t, state):
    return [
        eval_scalar(f_np, state[0], state[1]),
        eval_scalar(g_np, state[0], state[1]),
    ]


def is_affine_linear(expr):
    try:
        return sp.Poly(expr, x, y).total_degree() <= 1
    except Exception:
        return False


# ------------------------- Phase portrait ---------------------
st.subheader("Phase Portrait")

xx = np.linspace(xmin, xmax, density * 3)
yy = np.linspace(ymin, ymax, density * 3)
X, Y = np.meshgrid(xx, yy)

try:
    U = np.broadcast_to(
        np.asarray(f_np(X, Y), dtype=float), X.shape
    )

    V = np.broadcast_to(
        np.asarray(g_np(X, Y), dtype=float), Y.shape
    )

    if not np.all(np.isfinite(U)) or not np.all(np.isfinite(V)):
        raise ValueError(
            "The equations produce NaN or infinite values in this plot window."
        )

    # Normalize the vector field for clear direction visualization
    speed = np.hypot(U, V)
    safe_speed = np.where(speed == 0, 1.0, speed)

    U_dir = U / safe_speed
    V_dir = V / safe_speed

    # Compact figure
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=110)

    fig.patch.set_facecolor("white")
    ax.set_facecolor("#fbfcfe")

    # Smooth streamlines instead of crowded arrows
    ax.streamplot(
        xx,
        yy,
        U_dir,
        V_dir,
        density=1.15,
        color="#234f7d",
        linewidth=0.9,
        arrowsize=1.15,
        arrowstyle="-|>",
        minlength=0.08,
        maxlength=4.0,
        zorder=2,
    )

    # ------------------------- Trajectory ---------------------
    if show_traj:

        for direction, linestyle, label in (
            (1, "-", "Forward trajectory"),
            (-1, "--", "Backward trajectory"),
        ):

            sol = solve_ivp(
                ode_rhs,
                (0, direction * tmax),
                [x0, y0],
                method="RK45",
                max_step=max(tmax / 350.0, 0.01),
                rtol=1e-6,
                atol=1e-8,
            )

            if sol.y.shape[1] > 1:

                inside = (
                    (sol.y[0] >= xmin)
                    & (sol.y[0] <= xmax)
                    & (sol.y[1] >= ymin)
                    & (sol.y[1] <= ymax)
                )

                if np.any(inside):
                    ax.plot(
                        sol.y[0, inside],
                        sol.y[1, inside],
                        color="#d94841",
                        linestyle=linestyle,
                        linewidth=2.0,
                        label=label,
                        zorder=4,
                    )

        # Initial point
        ax.scatter(
            [x0],
            [y0],
            s=85,
            marker="*",
            color="#111827",
            edgecolor="white",
            linewidth=0.7,
            label="Initial point",
            zorder=6,
        )

    # ------------------------- Plot formatting ----------------
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    ax.set_xlabel("x", fontsize=11)
    ax.set_ylabel("y", fontsize=11)
    ax.set_title("Phase Portrait", fontsize=13, pad=10)

    ax.set_aspect("equal", adjustable="box")

    ax.grid(
        True,
        color="#d9dee7",
        linestyle=":",
        linewidth=0.8,
    )

    ax.tick_params(labelsize=9, colors="#374151")

    for spine in ax.spines.values():
        spine.set_color("#aab4c3")
        spine.set_linewidth(0.8)

    if show_traj:
        ax.legend(
            loc="upper right",
            fontsize=8,
            frameon=True,
            framealpha=0.92,
            facecolor="white",
            edgecolor="#d1d5db",
        )

    fig.tight_layout(pad=1.2)

    # Display plot
    st.pyplot(fig, use_container_width=False)

    # ------------------------- Download plot ------------------
    png_buffer = io.BytesIO()

    fig.savefig(
        png_buffer,
        format="png",
        dpi=220,
        bbox_inches="tight",
        facecolor="white",
    )

    png_buffer.seek(0)

    st.download_button(
        label="Download Phase Portrait PNG",
        data=png_buffer,
        file_name="phase_portrait.png",
        mime="image/png",
    )

    plt.close(fig)

except Exception as error:
    st.error(f"Plot error: {error}")
    st.stop()


# ------------------------- System analysis --------------------
st.divider()
st.subheader("System Analysis")

st.write(
    f"**f(x,y) affine-linear:** {is_affine_linear(f_expr)}"
)

st.write(
    f"**g(x,y) affine-linear:** {is_affine_linear(g_expr)}"
)

st.latex(
    r"f(x^*,y^*)=0,\qquad g(x^*,y^*)=0"
)

# ------------------------- Equilibrium analysis ---------------
if st.button("Analyze Equilibria", type="primary"):

    def equilibrium_residual(z):
        return [
            eval_scalar(f_np, z[0], z[1]),
            eval_scalar(g_np, z[0], z[1]),
        ]

    equilibria = []

    starts_x = np.linspace(xmin, xmax, 5)
    starts_y = np.linspace(ymin, ymax, 5)

    progress = st.progress(0)

    total = len(starts_x) * len(starts_y)
    completed = 0

    # Numerical multistart root search
    for sx in starts_x:
        for sy in starts_y:

            completed += 1
            progress.progress(completed / total)

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    sol_root = root(
                        equilibrium_residual,
                        [sx, sy],
                        options={"maxfev": 100},
                    )

                ex, ey = map(float, sol_root.x)

                if not np.isfinite(ex) or not np.isfinite(ey):
                    continue

                if not (
                    xmin <= ex <= xmax
                    and ymin <= ey <= ymax
                ):
                    continue

                residual = np.linalg.norm(
                    equilibrium_residual([ex, ey])
                )

                if residual > 1e-6:
                    continue

                duplicate = any(
                    np.linalg.norm(
                        np.array([ex, ey]) - np.array(point)
                    ) < 1e-4
                    for point in equilibria
                )

                if not duplicate:
                    equilibria.append((ex, ey))

            except Exception:
                continue

    progress.empty()

    equilibria.sort()

    st.write(
        f"**Equilibria detected in the selected window:** "
        f"{len(equilibria)}"
    )

    if not equilibria:
        st.warning(
            "No equilibrium was detected. Try a wider plot window "
            "or different initial guesses."
        )

    # ------------------------- Classification -----------------
    for idx, (ex, ey) in enumerate(equilibria, start=1):

        try:
            J = np.asarray(
                jac_np(ex, ey),
                dtype=float,
            ).reshape(2, 2)

            eigvals = np.linalg.eigvals(J)
            real_parts = eigvals.real
            tol = 1e-7

            if real_parts[0] * real_parts[1] < 0:
                label = "Saddle (unstable)"

            elif np.any(np.abs(real_parts) < tol):
                label = (
                    "Non-hyperbolic "
                    "(linearization inconclusive)"
                )

            elif np.all(real_parts < 0):
                label = "Stable sink"

            elif np.all(real_parts > 0):
                label = "Unstable source"

            else:
                label = "Non-hyperbolic"

            with st.expander(
                f"Equilibrium {idx}: ({ex:.6g}, {ey:.6g})",
                expanded=True,
            ):

                st.write(
                    f"x* = {ex:.8g}, y* = {ey:.8g}"
                )

                st.write("Jacobian:")

                st.latex(
                    sp.latex(sp.Matrix(J))
                )

                eigenvalue_text = ", ".join(
                    (
                        f"{v.real:.6g}{v.imag:+.6g}i"
                        if abs(v.imag) > 1e-8
                        else f"{v.real:.6g}"
                    )
                    for v in eigvals
                )

                st.write(
                    "Eigenvalues: " + eigenvalue_text
                )

                st.write(
                    f"Classification: **{label}**"
                )

        except Exception as err:
            st.warning(
                f"Could not classify equilibrium {idx}: {err}"
            )
