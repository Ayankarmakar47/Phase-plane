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


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="2D Phase Portrait Generator",
    layout="wide",
)

st.title("2D Phase Portrait & Equilibrium Analysis")

st.caption(
    "Visualize direction fields, trajectories, "
    "equilibrium points, and stability."
)


# ============================================================
# 2. SIDEBAR INPUTS
# ============================================================

st.sidebar.header("System of Equations")

f_text = st.sidebar.text_input(
    "dx/dt = f(x,y)",
    value="y",
)

g_text = st.sidebar.text_input(
    "dy/dt = g(x,y)",
    value="-x - 0.3*y",
)


# ------------------------- Plot window ------------------------

st.sidebar.markdown("---")
st.sidebar.header("Plot Window")

xmin = st.sidebar.number_input(
    "x minimum",
    value=-2.0,
    step=0.5,
)

xmax = st.sidebar.number_input(
    "x maximum",
    value=2.0,
    step=0.5,
)

ymin = st.sidebar.number_input(
    "y minimum",
    value=-2.0,
    step=0.5,
)

ymax = st.sidebar.number_input(
    "y maximum",
    value=2.0,
    step=0.5,
)


density = st.sidebar.slider(
    "Vector field density",
    min_value=10,
    max_value=35,
    value=22,
)


# ------------------------- Trajectory ------------------------

st.sidebar.markdown("---")
st.sidebar.header("Trajectory")

show_traj = st.sidebar.checkbox(
    "Show trajectory",
    value=True,
)

x0 = st.sidebar.number_input(
    "Initial x",
    value=1.0,
    step=0.1,
)

y0 = st.sidebar.number_input(
    "Initial y",
    value=1.0,
    step=0.1,
)

tmax = st.sidebar.slider(
    "Integration time",
    min_value=1,
    max_value=30,
    value=10,
)


# Validate plot limits

if xmin >= xmax or ymin >= ymax:

    st.error(
        "Minimum values must be smaller than maximum values."
    )

    st.stop()


# ============================================================
# 3. SYMBOLIC EQUATIONS
# ============================================================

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


    # Check unknown variables

    unknown_symbols = (
        f_expr.free_symbols | g_expr.free_symbols
    ) - {x, y}

    if unknown_symbols:

        raise ValueError(
            "Unknown variables: "
            + ", ".join(map(str, unknown_symbols))
        )


    # Convert symbolic equations into numerical functions

    f_np = sp.lambdify(
        (x, y),
        f_expr,
        modules="numpy",
    )

    g_np = sp.lambdify(
        (x, y),
        g_expr,
        modules="numpy",
    )


    # Jacobian matrix

    jac_expr = sp.Matrix(
        [f_expr, g_expr]
    ).jacobian([x, y])


    jac_np = sp.lambdify(
        (x, y),
        jac_expr,
        modules="numpy",
    )


except Exception as error:

    st.error(
        f"Equation input error: {error}"
    )

    st.stop()


# ============================================================
# 4. NUMERICAL FUNCTIONS
# ============================================================

def eval_scalar(fun, xx, yy):

    value = np.asarray(
        fun(xx, yy)
    )

    value = float(
        np.real(value)
    )

    if not np.isfinite(value):

        raise ValueError(
            "The equation returned a non-finite value."
        )

    return value


# ODE system

def ode_rhs(t, state):

    xx, yy = state

    dx = eval_scalar(
        f_np,
        xx,
        yy,
    )

    dy = eval_scalar(
        g_np,
        xx,
        yy,
    )

    return [dx, dy]


# Check linearity

def is_affine_linear(expr):

    try:

        return (
            sp.Poly(expr, x, y).total_degree()
            <= 1
        )

    except Exception:

        return False


# ============================================================
# 5. PHASE PORTRAIT
# ============================================================

st.subheader("Phase Portrait")


# Create grid

xx = np.linspace(
    xmin,
    xmax,
    density,
)

yy = np.linspace(
    ymin,
    ymax,
    density,
)

X, Y = np.meshgrid(
    xx,
    yy,
)


try:

    # --------------------------------------------------------
    # Calculate vector field
    # --------------------------------------------------------

    U = np.asarray(
        f_np(X, Y),
        dtype=float,
    )

    V = np.asarray(
        g_np(X, Y),
        dtype=float,
    )


    U = np.broadcast_to(
        U,
        X.shape,
    )

    V = np.broadcast_to(
        V,
        Y.shape,
    )


    # Check invalid values

    if (
        not np.all(np.isfinite(U))
        or not np.all(np.isfinite(V))
    ):

        raise ValueError(
            "The equations produce NaN or infinite values."
        )


    # --------------------------------------------------------
    # Normalize vector field
    # --------------------------------------------------------

    magnitude = np.hypot(
        U,
        V,
    )

    magnitude[
        magnitude == 0
    ] = 1.0


    U_norm = U / magnitude

    V_norm = V / magnitude


    # --------------------------------------------------------
    # Create compact figure
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(7.5, 6.0),
        dpi=120,
    )

    fig.patch.set_facecolor("white")

    ax.set_facecolor("white")


    # --------------------------------------------------------
    # Blue direction field
    # --------------------------------------------------------

    ax.quiver(
        X,
        Y,
        U_norm,
        V_norm,

        color="navy",

        angles="xy",

        scale_units="xy",

        scale=5.5,

        width=0.0032,

        headwidth=3.5,

        headlength=4.5,

        headaxislength=4.0,

        pivot="mid",

        zorder=1,
    )


    # ========================================================
    # 6. FORWARD AND BACKWARD TRAJECTORIES
    # ========================================================

    if show_traj:


        # ----------------------------------------------------
        # Forward trajectory
        # ----------------------------------------------------

        sol_forward = solve_ivp(
            ode_rhs,

            (0, tmax),

            [x0, y0],

            method="RK45",

            max_step=max(
                tmax / 500.0,
                0.01,
            ),

            rtol=1e-7,

            atol=1e-9,
        )


        # ----------------------------------------------------
        # Backward trajectory
        # ----------------------------------------------------

        sol_backward = solve_ivp(
            ode_rhs,

            (0, -tmax),

            [x0, y0],

            method="RK45",

            max_step=max(
                tmax / 500.0,
                0.01,
            ),

            rtol=1e-7,

            atol=1e-9,
        )


        # ----------------------------------------------------
        # Plot forward time in red
        # ----------------------------------------------------

        ax.plot(
            sol_forward.y[0],
            sol_forward.y[1],

            color="red",

            linewidth=2.2,

            label="Forward Time",

            zorder=3,
        )


        # ----------------------------------------------------
        # Plot backward time in magenta
        # ----------------------------------------------------

        ax.plot(
            sol_backward.y[0],
            sol_backward.y[1],

            color="magenta",

            linewidth=2.2,

            label="Backward Time",

            zorder=3,
        )


        # ----------------------------------------------------
        # Initial point
        # ----------------------------------------------------

        ax.plot(
            x0,
            y0,

            "ko",

            markersize=7,

            label="Start Point",

            zorder=5,
        )


    # ========================================================
    # 7. AXIS FORMATTING
    # ========================================================

    ax.set_xlim(
        xmin,
        xmax,
    )

    ax.set_ylim(
        ymin,
        ymax,
    )


    ax.set_xlabel(
        r"$x_1$",
        fontsize=14,
    )

    ax.set_ylabel(
        r"$x_2$",
        fontsize=14,
    )


    ax.set_title(
        "2D Phase Portrait",
        fontsize=15,
        pad=10,
    )


    # Equal scaling

    ax.set_aspect(
        "equal",
        adjustable="box",
    )


    # Grid

    ax.grid(
        True,

        linestyle="--",

        linewidth=0.8,

        color="gray",

        alpha=0.35,
    )


    ax.tick_params(
        labelsize=10,
    )


    # Legend

    if show_traj:

        ax.legend(
            loc="upper right",

            fontsize=10,

            framealpha=0.9,

            facecolor="white",
        )


    # Compact layout

    fig.tight_layout()


    # Display plot

    st.pyplot(
        fig,
        use_container_width=False,
    )


    # ========================================================
    # 8. DOWNLOAD PHASE PORTRAIT
    # ========================================================

    png_buffer = io.BytesIO()


    fig.savefig(
        png_buffer,

        format="png",

        dpi=300,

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

    st.error(
        f"Plot error: {error}"
    )

    st.stop()


# ============================================================
# 9. SYSTEM ANALYSIS
# ============================================================

st.divider()

st.subheader("System Analysis")


st.write(
    "**First equation affine-linear:** "
    + str(is_affine_linear(f_expr))
)


st.write(
    "**Second equation affine-linear:** "
    + str(is_affine_linear(g_expr))
)


st.latex(
    r"f(x^*,y^*)=0,\qquad g(x^*,y^*)=0"
)


# ============================================================
# 10. EQUILIBRIUM ANALYSIS
# ============================================================

if st.button(
    "Analyze Equilibria",
    type="primary",
):


    # --------------------------------------------------------
    # Equilibrium residual
    # --------------------------------------------------------

    def equilibrium_residual(z):

        return [
            eval_scalar(
                f_np,
                z[0],
                z[1],
            ),

            eval_scalar(
                g_np,
                z[0],
                z[1],
            ),
        ]


    equilibria = []


    # Multistart points

    starts_x = np.linspace(
        xmin,
        xmax,
        5,
    )

    starts_y = np.linspace(
        ymin,
        ymax,
        5,
    )


    progress = st.progress(0)


    total = (
        len(starts_x)
        * len(starts_y)
    )

    completed = 0


    # --------------------------------------------------------
    # Numerical equilibrium search
    # --------------------------------------------------------

    for sx in starts_x:

        for sy in starts_y:

            completed += 1

            progress.progress(
                completed / total
            )


            try:

                with warnings.catch_warnings():

                    warnings.simplefilter(
                        "ignore"
                    )

                    result = root(
                        equilibrium_residual,

                        [sx, sy],

                        options={
                            "maxfev": 100
                        },
                    )


                ex, ey = map(
                    float,
                    result.x,
                )


                # Check finite values

                if (
                    not np.isfinite(ex)
                    or not np.isfinite(ey)
                ):

                    continue


                # Keep equilibria inside plot window

                if not (
                    xmin <= ex <= xmax
                    and ymin <= ey <= ymax
                ):

                    continue


                # Check residual

                residual = np.linalg.norm(
                    equilibrium_residual(
                        [ex, ey]
                    )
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
        "**Equilibria detected:** "
        + str(len(equilibria))
    )


    if not equilibria:

        st.warning(
            "No equilibrium was detected. "
            "Try a wider plot window."
        )


    # ========================================================
    # 11. JACOBIAN AND STABILITY CLASSIFICATION
    # ========================================================

    for idx, (ex, ey) in enumerate(
        equilibria,
        start=1,
    ):


        try:

            # Jacobian at equilibrium

            J = np.asarray(
                jac_np(ex, ey),
                dtype=float,
            ).reshape(2, 2)


            # Eigenvalues

            eigenvalues = np.linalg.eigvals(
                J
            )


            real_parts = eigenvalues.real

            tolerance = 1e-7


            # ------------------------------------------------
            # Classification
            # ------------------------------------------------

            if (
                real_parts[0]
                * real_parts[1]
                < 0
            ):

                nature = "Saddle (unstable)"


            elif np.any(
                np.abs(real_parts)
                < tolerance
            ):

                nature = (
                    "Non-hyperbolic "
                    "(linearization inconclusive)"
                )


            elif np.all(
                real_parts < 0
            ):

                if np.any(
                    np.abs(eigenvalues.imag)
                    > tolerance
                ):

                    nature = "Stable spiral"

                else:

                    nature = "Stable sink"


            elif np.all(
                real_parts > 0
            ):

                if np.any(
                    np.abs(eigenvalues.imag)
                    > tolerance
                ):

                    nature = "Unstable spiral"

                else:

                    nature = "Unstable source"


            else:

                nature = "Non-hyperbolic"


            # ------------------------------------------------
            # Display equilibrium information
            # ------------------------------------------------

            with st.expander(
                f"Equilibrium {idx}: "
                f"({ex:.6g}, {ey:.6g})",

                expanded=True,
            ):


                st.write(
                    f"x* = {ex:.8g}, "
                    f"y* = {ey:.8g}"
                )


                st.write(
                    "Jacobian matrix:"
                )


                st.latex(
                    sp.latex(
                        sp.Matrix(J)
                    )
                )


                eigenvalue_text = ", ".join(

                    (
                        f"{value.real:.6g}"
                        f"{value.imag:+.6g}i"

                        if abs(value.imag) > 1e-8

                        else f"{value.real:.6g}"
                    )

                    for value in eigenvalues
                )


                st.write(
                    "Eigenvalues: "
                    + eigenvalue_text
                )


                st.write(
                    f"Classification: **{nature}**"
                )


        except Exception as error:

            st.warning(
                f"Could not classify equilibrium "
                f"{idx}: {error}"
            )
