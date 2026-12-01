import io
import warnings

import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as la
import sympy as sp
import streamlit as st
from scipy.integrate import solve_ivp
from scipy.optimize import root
from sympy.parsing.sympy_parser import (
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
)

# ------------------------------------------------------------
# Page setup
# ------------------------------------------------------------
st.set_page_config(page_title="Phase Portrait Generator", layout="wide")
st.title("2D Phase Portrait & Equilibrium Analysis")
st.info(
    "Supports linear and nonlinear systems. Equilibria are searched "
    "symbolically when possible and numerically over the selected grid."
)

# ------------------------------------------------------------
# Sidebar controls
# ------------------------------------------------------------
st.sidebar.header("System of Equations")
expr1_text = st.sidebar.text_input("Enter dx/dt", value="y")
expr2_text = st.sidebar.text_input("Enter dy/dt", value="x - x**3")

st.sidebar.markdown("---")
st.sidebar.header("Plot Window")
xmin = st.sidebar.number_input("x min", value=-10.0, step=1.0)
xmax = st.sidebar.number_input("x max", value=10.0, step=1.0)
ymin = st.sidebar.number_input("y min", value=-10.0, step=1.0)
ymax = st.sidebar.number_input("y max", value=10.0, step=1.0)
grid_density = st.sidebar.slider("Vector field density", 10, 35, 22)

st.sidebar.markdown("---")
st.sidebar.header("Trajectory")
show_trajectories = st.sidebar.checkbox("Enable trajectory plotting", value=True)
x0 = st.sidebar.number_input("Starting x", value=1.0, step=0.1, format="%.3f")
y0 = st.sidebar.number_input("Starting y", value=1.0, step=0.1, format="%.3f")
time_span = st.sidebar.slider("Trajectory integration time", 1, 50, 10)
n_trajectories = st.sidebar.slider("Trajectories per equilibrium", 1, 30, 8)
perturbation = st.sidebar.number_input(
    "Perturbation around each equilibrium", value=0.15, min_value=0.001, step=0.05
)
plot_around_eq = st.sidebar.checkbox(
    "Plot trajectories around each equilibrium", value=True
)
plot_from_user = st.sidebar.checkbox(
    "Plot trajectory from chosen starting point", value=True
)

# ------------------------------------------------------------
# Parse equations
# ------------------------------------------------------------
x, y = sp.symbols("x y")
transformations = standard_transformations + (
    implicit_multiplication_application,
)

try:
    f_expr = parse_expr(
        expr1_text, local_dict={"x": x, "y": y}, transformations=transformations
    )
    g_expr = parse_expr(
        expr2_text, local_dict={"x": x, "y": y}, transformations=transformations
    )
    # Reject symbols other than x and y, which commonly indicate a typo.
    extra_symbols = (f_expr.free_symbols | g_expr.free_symbols) - {x, y}
    if extra_symbols:
        raise ValueError("Unknown symbols: " + ", ".join(map(str, extra_symbols)))
except Exception as exc:
    st.error(f"Could not parse the equations: {exc}")
    st.stop()

f_num = sp.lambdify((x, y), f_expr, modules=["numpy"])
g_num = sp.lambdify((x, y), g_expr, modules=["numpy"])
jac_expr = sp.Matrix([f_expr, g_expr]).jacobian([x, y])
jac_num = sp.lambdify((x, y), jac_expr, modules=["numpy"])


def evaluate_scalar(fun, xx, yy):
    """Evaluate an expression as a finite scalar."""
    value = np.asarray(fun(xx, yy))
    value = float(np.real(value))
    if not np.isfinite(value):
        raise ValueError("The expression returned a non-finite value.")
    return value

