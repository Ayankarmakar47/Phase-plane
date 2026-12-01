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
st.caption("Enter a two-dimensional autonomous system.")

# ------------------------- Sidebar inputs --------------------
st.sidebar.header("System of Equations")

f_text = st.sidebar.text_input(
    "dx/dt = f(x,y)", value="y"
)
g_text = st.sidebar.text_input(
    "dy/dt = g(x,y)", value="x - x**3"
)

st.sidebar.markdown("---")
st.sidebar.header("Plot Window")

xmin = st.sidebar.number_input("x minimum", value=-10.0)
xmax = st.sidebar.number_input("x maximum", value=10.0)
ymin = st.sidebar.number_input("y minimum", value=-10.0)
ymax = st.sidebar.number_input("y maximum", value=10.0)

density = st.sidebar.slider(
    "Vector field density", 10, 35, 22
)

st.sidebar.markdown("---")
st.sidebar.header("Trajectory")

show_traj = st.sidebar.checkbox(
    "Show trajectory", value=True
)

x0 = st.sidebar.number_input("Initial x", value=1.0)
y0 = st.sidebar.number_input("Initial y", value=1.0)

tmax = st.sidebar.slider(
    "Integration time", 1, 30, 10
)

if xmin >= xmax or ymin >= ymax:
    st.error("Minimum values must be smaller than maximum values.")
    st.stop()

# ------------------------- Parse equations --------------------
x, y = sp.symbols("x y")

transformations = (
    standard_transformations
    + (implicit_multiplication_application,)
)

try:
    f_expr = parse_expr(
        f_text,
        local_dict={"x": x, "y": y},
        transformations=transformations,
    )

    g_expr = parse_expr(
        g_text,
        local_dict={"x": x, "y": y},
        transformations=transformations,
    )

    unknown = (
        f_expr.free_symbols | g_expr.free_symbols
    ) - {x, y}

    if unknown:
        raise ValueError(
            "Unknown variables: " + str(unknown)
        )

    f_np = sp.lambdify((x, y), f_expr, "numpy")
    g_np = sp.lambdify((x, y), g_expr, "numpy")

    jac_expr = sp.Matrix(
        [f_expr, g_expr]
    ).jacobian([x, y])

    jac_np = sp.lambdify(
        (x, y), jac_expr, "numpy"
    )

except Exception as error:
    st.error(f"Equation error: {error}")
    st.stop()


# ------------------------- ODE system -------------------------
def scalar(fun, xx, yy):
    value = np.asarray(fun(xx, yy))
    value = float(np.real(value))

    if not np.isfinite(value):
        raise ValueError("Non-finite value encountered.")

    return value


def ode_system(t, state):
    xx, yy = state

    return [
        scalar(f_np, xx, yy),
        scalar(g_np, xx, yy),
    ]


def is_linear(expr):
    try:
        return sp.Poly(expr, x, y).total_degree() <= 1
    except Exception:
        return False


# ------------------------- Phase portrait ---------------------
st.subheader("Phase Portrait")

xx = np.linspace(xmin, xmax, density)
yy = np.linspace(ymin, ymax, density)

X, Y = np.meshgrid(xx, yy)

try:
    U = np.asarray(f_np(X, Y), dtype=float)
    V = np.asarray(g_np(X, Y), dtype=float)

    U = np.broadcast_to(U, X.shape)
    V = np.broadcast_to(V, Y.shape)

    if not np.all(np.isfinite(U)):
        raise ValueError("Invalid values in dx/dt.")

    if not np.all(np.isfinite(V)):
        raise ValueError("Invalid values in dy/dt.")

    magnitude = np.hypot(U, V)
    magnitude[magnitude == 0] = 1.0

    U_norm = U / magnitude
    V_norm = V / magnitude

    # Compact figure
    fig, ax = plt.subplots(figsize=(5.5, 4))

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
        width=0.003,
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("2D Phase Portrait")

    ax.grid(True, linestyle="--", alpha=0.35)

    # ---------------- Trajectory ----------------
    if show_traj:

        ax.plot(
            x0,
            y0,
            "k*",
            markersize=10,
            label="Initial point",
        )

        for direction, linestyle in [
            (1, "-"),
            (-1, "--"),
        ]:

            try:
                solution = solve_ivp(
                    ode_system,
                    (0, direction * tmax),
                    [x0, y0],
                    method="RK45",
                    max_step=max(tmax / 250, 0.02),
                    rtol=1e-6,
                    atol=1e-8,
                )

                if solution.y.shape[1] > 1:
                    ax.plot(
                        solution.y[0],
                        solution.y[1],
                        color="red",
                        linestyle=linestyle,
                        linewidth=1.5,
                    )

            except Exception as error:
                st.warning(
                    f"Trajectory error: {error}"
                )

        ax.legend()

    # Display plot
    st.pyplot(fig)

    # Download plot
    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=250,
        bbox_inches="tight",
    )

    buffer.seek(0)

    st.download_button(
        label="Download Phase Portrait PNG",
        data=buffer,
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
    f"**dx/dt is affine-linear:** {is_linear(f_expr)}"
)

st.write(
    f"**dy/dt is affine-linear:** {is_linear(g_expr)}"
)

st.latex(
    r"f(x^*,y^*)=0,\qquad g(x^*,y^*)=0"
)

# Equilibrium analysis button
if st.button("Analyze Equilibria", type="primary"):

    def equilibrium_function(state):
        xx, yy = state

        return [
            scalar(f_np, xx, yy),
            scalar(g_np, xx, yy),
        ]

    equilibria = []

    start_x = np.linspace(xmin, xmax, 5)
    start_y = np.linspace(ymin, ymax, 5)

    progress = st.progress(0)

    total = len(start_x) * len(start_y)
    completed = 0

    # Numerical multistart root search
    for sx in start_x:
        for sy in start_y:

            completed += 1
            progress.progress(completed / total)

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")

                    result = root(
                        equilibrium_function,
                        [sx, sy],
                        options={"maxfev": 100},
                    )

                ex, ey = result.x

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

                duplicate = any(
                    np.linalg.norm(
                        np.array([ex, ey]) - np.array(point)
                    ) < 1e-4
                    for point in equilibria
                )

                if not duplicate:
                    equilibria.append(
                        (float(ex), float(ey))
                    )

            except Exception:
                continue

    progress.empty()

    equilibria.sort()

    st.write(
        f"**Equilibria found:** {len(equilibria)}"
    )

    if not equilibria:
        st.warning(
            "No equilibrium found. Try a wider plot window."
        )

    # ---------------- Classification ----------------
    for index, (ex, ey) in enumerate(
        equilibria, start=1
    ):

        try:
            J = np.asarray(
                jac_np(ex, ey),
                dtype=float,
            ).reshape(2, 2)

            eigenvalues = np.linalg.eigvals(J)
            real_parts = eigenvalues.real

            tolerance = 1e-7

            if real_parts[0] * real_parts[1] < 0:
                nature = "Saddle (unstable)"

            elif np.any(
                np.abs(real_parts) < tolerance
            ):
                nature = (
                    "Non-hyperbolic "
                    "(linearization inconclusive)"
                )

            elif np.all(real_parts < 0):
                nature = "Stable sink"

            elif np.all(real_parts > 0):
                nature = "Unstable source"

            else:
                nature = "Non-hyperbolic"

            with st.expander(
                f"Equilibrium {index}: "
                f"({ex:.6g}, {ey:.6g})",
                expanded=True,
            ):

                st.write(
                    f"x* = {ex:.8g}, y* = {ey:.8g}"
                )

                st.write("Jacobian matrix:")
                st.latex(
                    sp.latex(sp.Matrix(J))
                )

                st.write(
                    "Eigenvalues:",
                    ", ".join(
                        f"{value.real:.6g}"
                        f"{value.imag:+.6g}i"
                        if abs(value.imag) > 1e-8
                        else f"{value.real:.6g}"
                        for value in eigenvalues
                    ),
                )

                st.write(
                    f"Classification: **{nature}**"
                )

        except Exception as error:
            st.warning(
                f"Could not classify equilibrium: {error}"
            )
