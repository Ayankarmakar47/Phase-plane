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

st.set_page_config(page_title="Phase Portrait Generator", layout="wide")
st.title("2D Phase Portrait & Equilibrium Analysis")
st.info("The vector field is plotted first. Equilibrium analysis runs only when requested.")

# Sidebar
st.sidebar.header("System of Equations")
f_text = st.sidebar.text_input("Enter dx/dt", value="y")
g_text = st.sidebar.text_input("Enter dy/dt", value="x - x**3")

st.sidebar.markdown("---")
st.sidebar.header("Plot Window")
xmin = st.sidebar.number_input("x min", value=-10.0, step=1.0)
xmax = st.sidebar.number_input("x max", value=10.0, step=1.0)
ymin = st.sidebar.number_input("y min", value=-10.0, step=1.0)
ymax = st.sidebar.number_input("y max", value=10.0, step=1.0)
density = st.sidebar.slider("Vector field density", 10, 35, 22)

st.sidebar.markdown("---")
st.sidebar.header("Trajectory")
show_traj = st.sidebar.checkbox("Enable trajectory", value=True)
x0 = st.sidebar.number_input("Starting x", value=1.0, step=0.1)
y0 = st.sidebar.number_input("Starting y", value=1.0, step=0.1)
tmax = st.sidebar.slider("Integration time", 1, 30, 10)

if xmin >= xmax or ymin >= ymax:
    st.error("Minimum values must be smaller than maximum values.")
    st.stop()

x, y = sp.symbols("x y")
transforms = standard_transformations + (implicit_multiplication_application,)

try:
    f_expr = parse_expr(
        f_text, local_dict={"x": x, "y": y},
        transformations=transforms
    )
    g_expr = parse_expr(
        g_text, local_dict={"x": x, "y": y},
        transformations=transforms
    )

    extra = (f_expr.free_symbols | g_expr.free_symbols) - {x, y}
    if extra:
        raise ValueError(
            "Unknown variable(s): " + ", ".join(map(str, extra))
        )

    f_num = sp.lambdify((x, y), f_expr, modules="numpy")
    g_num = sp.lambdify((x, y), g_expr, modules="numpy")
    jac_expr = sp.Matrix([f_expr, g_expr]).jacobian([x, y])
    jac_num = sp.lambdify((x, y), jac_expr, modules="numpy")

except Exception as exc:
    st.error(f"Equation input error: {exc}")
    st.stop()


def scalar(fun, xx, yy):
    value = np.asarray(fun(xx, yy))
    value = float(np.real(value))
    if not np.isfinite(value):
        raise ValueError("Non-finite value")
    return value


def ode(t, z):
    return [
        scalar(f_num, z[0], z[1]),
        scalar(g_num, z[0], z[1])
    ]


def linear_flag(expr):
    try:
        return sp.Poly(expr, x, y).total_degree() <= 1
    except Exception:
        return False
    starts_y = np.linspace(ymin, ymax, 5)

    progress = st.progress(0)
    total = len(starts_x) * len(starts_y)
    count = 0

    for sx in starts_x:
        for sy in starts_y:
            count += 1
            progress.progress(count / total)

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = root(
                        equilibrium_fun,
                        [sx, sy],
                        options={"maxfev": 60}
                    )

                ex, ey = map(float, result.x)

                if not np.isfinite(ex + ey):
                    continue

                if not (
                    xmin <= ex <= xmax
                    and ymin <= ey <= ymax
                ):
                    continue

                residual = np.linalg.norm(
                    equilibrium_fun([ex, ey])
                )
                if residual > 1e-6:
                    continue

                duplicate = any(
                    np.linalg.norm(
                        np.array([ex, ey]) - np.array(q)
                    ) < 1e-4
                    for q in found
                )

                if not duplicate:
                    found.append((ex, ey))

            except Exception:
                pass

    progress.empty()
    found.sort()

    st.write(f"**Distinct equilibria found:** {len(found)}")

    if not found:
        st.warning(
            "No equilibria detected in this plot window. "
            "Try wider limits."
        )

    for i, (ex, ey) in enumerate(found, 1):
        try:
            J = np.asarray(
                jac_num(ex, ey), dtype=float
            ).reshape(2, 2)

            eig = np.linalg.eigvals(J)
            re = eig.real
            tol = 1e-7

            if re[0] * re[1] < 0:
                nature = "Saddle (unstable)"

            elif np.any(np.abs(re) < tol):
                nature = (
                    "Non-hyperbolic "
                    "(linearization inconclusive)"
                )

            elif np.all(re < 0):
                nature = "Stable sink"

            elif np.all(re > 0):
                nature = "Unstable source"

            else:
                nature = "Non-hyperbolic"

            with st.expander(
                f"Fixed point {i}: ({ex:.6g}, {ey:.6g})",
                expanded=True
            ):
                st.write(f"x* = {ex:.8g}, y* = {ey:.8g}")
                st.write("Jacobian matrix:")
                st.latex(sp.latex(sp.Matrix(J)))

                st.write(
                    "Eigenvalues:",
                    ", ".join(
                        f"{v.real:.6g}{v.imag:+.6g}i"
                        if abs(v.imag) > 1e-8
                        else f"{v.real:.6g}"
                        for v in eig
                    )
                )

                st.write("Local classification:", nature)

        except Exception as exc:
            st.warning(
                f"Could not classify fixed point {i}: {exc}"
            )
