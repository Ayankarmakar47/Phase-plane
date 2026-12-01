    ax.quiver(X, Y, Un, Vn, color="navy", pivot="mid",
              angles="xy", scale_units="xy", scale=2.0, width=0.003)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_title("2D Phase Portrait")

    if show_traj:
        ax.plot(x0, y0, "k*", markersize=11, label="Starting point")
        for direction, linestyle in [(1, "-"), (-1, "--")]:
            try:
                sol = solve_ivp(
                    ode, (0, direction * tmax), [x0, y0],
                    method="RK45", max_step=max(tmax / 250, 0.02),
                    rtol=1e-6, atol=1e-8
                )
                if sol.y.shape[1] > 1:
                    ax.plot(sol.y[0], sol.y[1], color="red",
                            linestyle=linestyle, linewidth=1.8)
            except Exception as exc:
                st.warning(f"Trajectory could not be integrated: {exc}")
        ax.legend()

    st.pyplot(fig, use_container_width=True)
    png = io.BytesIO()
    fig.savefig(png, format="png", dpi=250, bbox_inches="tight")
    png.seek(0)
    st.download_button("Download phase portrait PNG", png,
                       "phase_portrait.png", "image/png")
    plt.close(fig)

except Exception as exc:
    st.error(f"Plot error: {exc}")
    st.stop()

# ------------------------------------------------------------
# 2. Equilibrium search is optional and starts only on button.
# ------------------------------------------------------------
st.divider()
st.subheader("System Analysis")
st.write(f"**First equation affine-linear:** {linear_flag(f_expr)}")
st.write(f"**Second equation affine-linear:** {linear_flag(g_expr)}")
st.latex(r"f(x^*,y^*)=0,\qquad g(x^*,y^*)=0")

analyze = st.button("Analyze Equilibria", type="primary")

if analyze:
    def equilibrium_fun(z):
        return [scalar(f_num, z[0], z[1]), scalar(g_num, z[0], z[1])]

    found = []
    # Coarse, bounded multistart; no symbolic solve is used.
    starts_x = np.linspace(xmin, xmax, 5)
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
                        equilibrium_fun, [sx, sy],
                        options={"maxfev": 60}
                    )
                ex, ey = map(float, result.x)
                if not np.isfinite(ex + ey):
                    continue
                if not (xmin <= ex <= xmax and ymin <= ey <= ymax):
                    continue
                if np.linalg.norm(equilibrium_fun([ex, ey])) > 1e-6:
                    continue
                if not any(np.linalg.norm(np.array([ex, ey]) - np.array(q)) < 1e-4
                           for q in found):
                    found.append((ex, ey))
            except Exception:
                pass

    progress.empty()
    found.sort()

    st.write(f"**Distinct equilibria found:** {len(found)}")
    if not found:
        st.warning("No equilibria detected in this plot window. Try wider limits.")

    for i, (ex, ey) in enumerate(found, 1):
        try:
            J = np.asarray(jac_num(ex, ey), dtype=float).reshape(2, 2)
            eig = np.linalg.eigvals(J)
            re = eig.real
            tol = 1e-7
            if re[0] * re[1] < 0:
                nature = "Saddle (unstable)"
            elif np.any(np.abs(re) < tol):
                nature = "Non-hyperbolic (linearization inconclusive)"
            elif np.all(re < 0):
                nature = "Stable sink"
            elif np.all(re > 0):
                nature = "Unstable source"
            else:
                nature = "Non-hyperbolic"

            with st.expander(f"Fixed point {i}: ({ex:.6g}, {ey:.6g})", expanded=True):
                st.write(f"x* = {ex:.8g}, y* = {ey:.8g}")
                st.write("Jacobian matrix:")
                st.latex(sp.latex(sp.Matrix(J)))
                st.write("Eigenvalues:", ", ".join(
                    f"{v.real:.6g}{v.imag:+.6g}i" if abs(v.imag) > 1e-8
                    else f"{v.real:.6g}" for v in eig
                ))
                st.write("Local classification:", nature)
        except Exception as exc:
            st.warning(f"Could not classify fixed point {i}: {exc}")
