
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
    f_expr = parse_expr(f_text, local_dict={"x": x, "y": y}, transformations=transforms)
    g_expr = parse_expr(g_text, local_dict={"x": x, "y": y}, transformations=transforms)

    unknown_symbols = (f_expr.free_symbols | g_expr.free_symbols) - {x, y}
    if unknown_symbols:
        raise ValueError("Unknown symbols: " + ", ".join(map(str, unknown_symbols)))

    f_np = sp.lambdify((x, y), f_expr, modules="numpy")
    g_np = sp.lambdify((x, y), g_expr, modules="numpy")
    jac_expr = sp.Matrix([f_expr, g_expr]).jacobian([x, y])
    jac_np = sp.lambdify((x, y), jac_expr, modules="numpy")
except Exception as err:
    st.error(f"Could not parse the equations: {err}")
    st.stop()


def eval_scalar(fun, xx, yy):
    val = np.asarray(fun(xx, yy))
    val = float(np.real(val))
    if not np.isfinite(val):
        raise ValueError("The vector field returned a non-finite value.")
    return val


def ode_rhs(t, state):
    return [eval_scalar(f_np, state[0], state[1]),
            eval_scalar(g_np, state[0], state[1])]


def is_affine_linear(expr):
    try:
        return sp.Poly(expr, x, y).total_degree() <= 1
    except Exception:
        return False


# ------------------------- Phase portrait ---------------------
st.subheader("Phase Portrait")
xx = np.linspace(xmin, xmax, density)
yy = np.linspace(ymin, ymax, density)
X, Y = np.meshgrid(xx, yy)
                    (0, direction * tmax),
                    [x0, y0],
                    method="RK45",
                    max_step=max(tmax / 250.0, 0.02),
                    rtol=1e-6,
                    atol=1e-8,
                )
                if sol.y.shape[1] > 1:
                    ax.plot(sol.y[0], sol.y[1], color="crimson",
                            linestyle=style, linewidth=1.6)
                if not sol.success:
                    st.warning(f"Trajectory solver: {sol.message}")
            except Exception as err:
                st.warning(f"Could not draw a trajectory: {err}")
        ax.legend(loc="best")

    st.pyplot(fig)
    image_bytes = io.BytesIO()
    fig.savefig(image_bytes, format="png", dpi=250, bbox_inches="tight")
    image_bytes.seek(0)
    st.download_button(
        "Download phase portrait PNG",
        data=image_bytes,
        file_name="phase_portrait.png",
        mime="image/png",
    )
    plt.close(fig)

except Exception as err:
    st.error(f"Could not draw the phase portrait: {err}")
    st.stop()

# ------------------------- System analysis --------------------
st.divider()
st.subheader("System Analysis")
st.write(f"**f(x,y) affine-linear:** {is_affine_linear(f_expr)}")
st.write(f"**g(x,y) affine-linear:** {is_affine_linear(g_expr)}")
st.latex(r"f(x^*,y^*)=0,\qquad g(x^*,y^*)=0")

if st.button("Analyze Equilibria", type="primary"):
    def equilibrium_residual(z):
        return [eval_scalar(f_np, z[0], z[1]),
                eval_scalar(g_np, z[0], z[1])]

    equilibria = []
    starts_x = np.linspace(xmin, xmax, 5)
    starts_y = np.linspace(ymin, ymax, 5)
    progress = st.progress(0)
    total = len(starts_x) * len(starts_y)
    completed = 0

    for sx in starts_x:
        for sy in starts_y:
            completed += 1
            progress.progress(completed / total)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    sol_root = root(
                        equilibrium_residual, [sx, sy],
                        options={"maxfev": 100},
                    )
                ex, ey = map(float, sol_root.x)
                if not np.isfinite(ex) or not np.isfinite(ey):
                    continue
                if not (xmin <= ex <= xmax and ymin <= ey <= ymax):
                    continue
                if np.linalg.norm(equilibrium_residual([ex, ey])) > 1e-6:
                    continue
                if not any(np.linalg.norm(np.array([ex, ey]) - np.array(q)) < 1e-4
                           for q in equilibria):
                    equilibria.append((ex, ey))
            except Exception:
                continue

    progress.empty()
    equilibria.sort()
    st.write(f"**Equilibria detected in the selected window:** {len(equilibria)}")

    if not equilibria:
        st.warning("No equilibrium was detected. Try a wider plot window or different initial guesses.")

    for idx, (ex, ey) in enumerate(equilibria, start=1):
        try:
            J = np.asarray(jac_np(ex, ey), dtype=float).reshape(2, 2)
            eigvals = np.linalg.eigvals(J)
            real_parts = eigvals.real
            tol = 1e-7

            if real_parts[0] * real_parts[1] < 0:
                label = "Saddle (unstable)"
            elif np.any(np.abs(real_parts) < tol):
                label = "Non-hyperbolic (linearization inconclusive)"
            elif np.all(real_parts < 0):
                label = "Stable sink"
            elif np.all(real_parts > 0):
                label = "Unstable source"
            else:
                label = "Non-hyperbolic"

            with st.expander(f"Equilibrium {idx}: ({ex:.6g}, {ey:.6g})", expanded=True):
                st.write(f"x* = {ex:.8g}, y* = {ey:.8g}")
                st.write("Jacobian:")
                st.latex(sp.latex(sp.Matrix(J)))
                st.write("Eigenvalues: " + ", ".join(
                    f"{v.real:.6g}{v.imag:+.6g}i" if abs(v.imag) > 1e-8
                    else f"{v.real:.6g}" for v in eigvals
                ))
                st.write(f"Classification: **{label}**")
        except Exception as err:
            st.warning(f"Could not classify equilibrium {idx}: {err}")

