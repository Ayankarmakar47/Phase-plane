st.subheader("Phase Portrait")

try:
    xx = np.linspace(xmin, xmax, density)
    yy = np.linspace(ymin, ymax, density)

    X, Y = np.meshgrid(xx, yy)

    U = np.broadcast_to(
        np.asarray(f_num(X, Y), dtype=float),
        X.shape
    )

    V = np.broadcast_to(
        np.asarray(g_num(X, Y), dtype=float),
        Y.shape
    )

    speed = np.hypot(U, V)
    speed[speed == 0] = 1.0

    Un = U / speed
    Vn = V / speed

    # Compact plot size
    fig, ax = plt.subplots(figsize=(5.5, 4))

    ax.quiver(
        X, Y,
        Un, Vn,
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

    # Plot trajectory
    if show_traj:

        ax.plot(
            x0, y0,
            "k*",
            markersize=10,
            label="Starting point"
        )

        for direction, linestyle in [
            (1, "-"),
            (-1, "--")
        ]:

            solution = solve_ivp(
                ode,
                (0, direction * tmax),
                [x0, y0],
                method="RK45"
            )

            if solution.y.shape[1] > 1:

                ax.plot(
                    solution.y[0],
                    solution.y[1],
                    color="red",
                    linestyle=linestyle,
                    linewidth=1.5
                )

        ax.legend()

    # Display compact plot
    st.pyplot(
        fig,
        use_container_width=False
    )

    # Download plot
    buffer = io.BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=250,
        bbox_inches="tight"
    )

    buffer.seek(0)

    st.download_button(
        label="Download Phase Portrait",
        data=buffer,
        file_name="phase_portrait.png",
        mime="image/png"
    )

    plt.close(fig)

except Exception as e:
    st.error(f"Plotting error: {e}")
