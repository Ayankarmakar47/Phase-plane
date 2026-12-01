
import io
import warnings

import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
import streamlit as st
from scipy.integrate import solve_ivp
from scipy.optimize import root
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
)

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Phase Portrait Generator",
    layout="wide"
)

st.title("2D Phase Portrait & Equilibrium Analysis")

st.info(
    "Supports linear and nonlinear systems. "
    "The phase portrait is plotted before equilibrium analysis."
)

# -------------------------------------------------
# Sidebar inputs
# -------------------------------------------------
st.sidebar.header("System of Equations")

f_text = st.sidebar.text_input(
    "Enter dx/dt",
    value="y"
)

g_text = st.sidebar.text_input(
    "Enter dy/dt",
    value="x - x**3"
)

st.sidebar.markdown("---")
st.sidebar.header("Plot Window")

xmin = st.sidebar.number_input("x min", value=-10.0)
xmax = st.sidebar.number_input("x max", value=10.0)

ymin = st.sidebar.number_input("y min", value=-10.0)
ymax = st.sidebar.number_input("y max", value=10.0)

density = st.sidebar.slider(
    "Vector field density",
    10, 35, 22
)

st.sidebar.markdown("---")
st.sidebar.header("Trajectory")

show_trajectory = st.sidebar.checkbox(
    "Enable trajectory",
    value=True
)

x0 = st.sidebar.number_input(
    "Starting x",
    value=1.0,
    step=0.1
)

y0 = st.sidebar.number_input(
    "Starting y",
    value=1.0,
    step=0.1
)

tmax = st.sidebar.slider(
    "Integration time",
    1, 30, 10
)

# -------------------------------------------------
# Validate plot limits
# -------------------------------------------------
if xmin >= xmax or ymin >= ymax:
    st.error("Minimum values must be smaller than maximum values.")
    st.stop()

# -------------------------------------------------
# Parse equations
# -------------------------------------------------
x, y = sp.symbols("x y")

transformations = standard_transformations + (
    implicit_multiplication_application,
)

try:
    f_expr = parse_expr(
        f_text,
        local_dict={"x": x, "y": y},
        transformations=transformations
    )

    g_expr = parse_expr(
        g_text,
        local_dict={"x": x, "y": y},
        transformations=transformations
    )

    extra_symbols = (
        f_expr.free_symbols | g_expr.free_symbols
    ) - {x, y}

    if extra_symbols:
        raise ValueError(
            "Unknown variables: "
            + ", ".join(map(str, extra_symbols))
        )

    f_num = sp.lambdify(
        (x, y), f_expr, modules="numpy"
    )

    g_num = sp.lambdify(
        (x, y), g_expr, modules="numpy"
    )

    jac_expr = sp.Matrix(
        [f_expr, g_expr]
    ).jacobian([x, y])

    jac_num = sp.lambdify(
        (x, y), jac_expr, modules="numpy"
    )

except Exception as exc:
    st.error(f"Equation input error: {exc}")
    st.stop()

# -------------------------------------------------
# Numerical functions
# -------------------------------------------------
def evaluate_scalar(function, xx, yy):
    value = np.asarray(function(xx, yy))
    value = float(np.real(value))

    if not np.isfinite(value):
        raise ValueError("Non-finite value encountered")

    return value


def ode_system(t, state):
    xx, yy = state

    dx = evaluate_scalar(f_num, xx, yy)
    dy = evaluate_scalar(g_num, xx, yy)

    return [dx, dy]


def is_linear(expression):
    try:
        polynomial = sp.Poly(expression, x, y)
        return polynomial.total_degree() <= 1

    except Exception:
        return False


# -------------------------------------------------
# PHASE PORTRAIT
# -------------------------------------------------
st.subheader("Phase Portrait")

try:
    x_values = np.linspace(
        xmin, xmax, density
    )

    y_values = np.linspace(
        ymin, ymax, density
    )

    X, Y = np.meshgrid(
        x_values, y_values
    )

    U = np.broadcast_to(
        np.asarray(f_num(X, Y), dtype=float),
        X.shape
    )

    V = np.broadcast_to(
        np.asarray(g_num(X, Y), dtype=float),
        Y.shape
    )

    # Normalize vector field
    magnitude = np.hypot(U, V)

    magnitude[magnitude == 0] = 1.0

    U_norm = U / magnitude
    V_norm = V / magnitude

    # Create figure
    fig, ax = plt.subplots(
        figsize=(9, 7)
    )

    ax.quiver(
        X,
        Y,
        U_norm,
        V_norm,
        color="navy",
        pivot="mid",
        angles="xy",
        scale_units="xy",
        scale=2.0,
        width=0.003
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax.set_title("2D Phase Portrait")

    ax.grid(
        True,
        linestyle="--",
        alpha=0.35
    )

    # -------------------------------------------------
    # Plot trajectories
    # -------------------------------------------------
    if show_trajectory:

        ax.plot(
            x0, y0,
            "k*",
            markersize=11,
            label="Starting point"
        )

        directions = [
            (1, "-"),
            (-1, "--")
        ]

        for direction, linestyle in directions:

            try:
                solution = solve_ivp(
                    ode_system,
                    (0, direction * tmax),
                    [x0, y0],
                    method="RK45",
                    max_step=max(tmax / 250, 0.02),
                    rtol=1e-6,
                    atol=1e-8
                )

                if solution.y.shape[1] > 1:

                    ax.plot(
                        solution.y[0],
                        solution.y[1],
                        color="red",
                        linestyle=linestyle,
                        linewidth=1.8
                    )

            except Exception as exc:
                st.warning(
                    f"Trajectory error: {exc}"
                )

        ax.legend()

    # Display plot
    st.pyplot(
        fig,
        use_container_width=True
    )

    # -------------------------------------------------
    # Download plot
    # -------------------------------------------------
    image_buffer = io.BytesIO()

    fig.savefig(
        image_buffer,
        format="png",
        dpi=250,
        bbox_inches="tight"
    )

    image_buffer.seek(0)

    st.download_button(
        label="Download Phase Portrait PNG",
        data=image_buffer,
        file_name="phase_portrait.png",
        mime="image/png"
    )

    plt.close(fig)

except Exception as exc:
    st.error(f"Plot error: {exc}")
    st.stop()

# -------------------------------------------------
# SYSTEM ANALYSIS
# -------------------------------------------------
st.divider()

st.subheader("System Analysis")

st.write(
    f"First equation affine-linear: "
    f"{is_linear(f_expr)}"
)

st.write(
    f"Second equation affine-linear: "
    f"{is_linear(g_expr)}"
)

st.latex(
    r"f(x^*,y^*)=0,\qquad "
    r"g(x^*,y^*)=0"
)

# Equilibrium search button
analyze = st.button(
    "Analyze Equilibria",
    type="primary"
)

# -------------------------------------------------
# EQUILIBRIUM SEARCH
# -------------------------------------------------
if analyze:

    def equilibrium_function(state):

        xx, yy = state

        return [
            evaluate_scalar(f_num, xx, yy),
            evaluate_scalar(g_num, xx, yy)
        ]

    equilibria = []

    # Starting points for numerical root finding
    start_x = np.linspace(
        xmin, xmax, 5
    )

    start_y = np.linspace(
        ymin, ymax, 5
    )

    progress = st.progress(0)

    total = len(start_x) * len(start_y)
    count = 0

    for sx in start_x:

        for sy in start_y:

            count += 1

            progress.progress(
                count / total
            )

            try:
                with warnings.catch_warnings():

                    warnings.simplefilter("ignore")

                    result = root(
                        equilibrium_function,
                        [sx, sy],
                        options={"maxfev": 60}
                    )

                ex, ey = map(
                    float, result.x
                )

                if not np.isfinite(ex + ey):
                    continue

                if not (
                    xmin <= ex <= xmax
                    and ymin <= ey <= ymax
                ):
                    continue

                residual = np.linalg.norm(
                    equilibrium_function([ex, ey])
                )

                if residual > 1e-6:
                    continue

                # Remove duplicate equilibria
                duplicate = any(
                    np.linalg.norm(
                        np.array([ex, ey])
                        - np.array(point)
                    ) < 1e-4
                    for point in equilibria
                )

                if not duplicate:
                    equilibria.append(
                        (ex, ey)
                    )

            except Exception:
                continue

    progress.empty()

    equilibria.sort()

    st.write(
        f"Distinct equilibria found: "
        f"{len(equilibria)}"
    )

    if not equilibria:

        st.warning(
            "No equilibria detected. "
            "Try increasing the plot window."
        )

    # -------------------------------------------------
    # Jacobian and eigenvalue analysis
    # -------------------------------------------------
    for index, (ex, ey) in enumerate(
        equilibria, start=1
    ):

        try:
            J = np.asarray(
                jac_num(ex, ey),
                dtype=float
            ).reshape(2, 2)

            eigenvalues = np.linalg.eigvals(J)

            real_parts = eigenvalues.real

            tolerance = 1e-7

            if (
                real_parts[0] * real_parts[1] < 0
            ):
                classification = "Saddle (unstable)"

            elif np.any(
                np.abs(real_parts) < tolerance
            ):
                classification = (
                    "Non-hyperbolic "
                    "(linearization inconclusive)"
                )

            elif np.all(real_parts < 0):

                if np.any(
                    np.abs(eigenvalues.imag) > tolerance
                ):
                    classification = (
                        "Spiral sink (stable)"
                    )
                else:
                    classification = (
                        "Node sink (stable)"
                    )

            elif np.all(real_parts > 0):

                if np.any(
                    np.abs(eigenvalues.imag) > tolerance
                ):
                    classification = (
                        "Spiral source (unstable)"
                    )
                else:
                    classification = (
                        "Node source (unstable)"
                    )

            else:
                classification = "Non-hyperbolic"

            with st.expander(
                f"Fixed point {index}: "
                f"({ex:.6g}, {ey:.6g})",
                expanded=True
            ):

                st.write(
                    f"x* = {ex:.8g}"
                )

                st.write(
                    f"y* = {ey:.8g}"
                )

                st.write("Jacobian matrix:")

                st.latex(
                    sp.latex(
                        sp.Matrix(J)
                    )
                )

                st.write(
                    "Eigenvalues:",
                    ", ".join(
                        f"{v.real:.6g}{v.imag:+.6g}i"
                        if abs(v.imag) > 1e-8
                        else f"{v.real:.6g}"
                        for v in eigenvalues
                    )
                )

                st.write(
                    "Local classification:",
                    classification
                )

        except Exception as exc:

            st.warning(
                f"Could not classify fixed point "
                f"{index}: {exc}"
            )
