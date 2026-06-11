import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline


funkcje = {
    "x2_minus_y2": lambda x, y: x**2 - y**2,
    "2xy": lambda x, y: 2 * x * y,
    "x3_minus_3xy2": lambda x, y: x**3 - 3 * x * y**2
}


def load_data(filename):
    data = np.genfromtxt(
        filename,
        delimiter=",",
        skip_header=1
    )

    x = data[:, 1]
    y = data[:, 2]
    z = data[:, 3]

    return x, y, z


def horizontal_section(x, y, z, y_value):
    mask = np.isclose(y, y_value)

    xs = x[mask]
    zs = z[mask]

    order = np.argsort(xs)

    return xs[order], zs[order]


def vertical_section(x, y, z, x_value):
    mask = np.isclose(x, x_value)

    ys = y[mask]
    zs = z[mask]

    order = np.argsort(ys)

    return ys[order], zs[order]


def spline_interpolation(nodes_x, nodes_z):

    if len(nodes_x) < 4:
        raise ValueError(
            "Za mało punktów do interpolacji spline."
        )

    spline = CubicSpline(
        nodes_x,
        nodes_z
    )

    x_dense = np.linspace(
        nodes_x.min(),
        nodes_x.max(),
        500
    )

    z_dense = spline(x_dense)

    return x_dense, z_dense


for nazwa, funkcja in funkcje.items():

    print("\n" + "=" * 60)
    print("FUNKCJA:", nazwa)
    print("=" * 60)

    for N in [20, 40, 80, 160]:

        x, y, z = load_data(
            f"wyniki_{nazwa}_N{N}.csv"
        )

        # PRZEKRÓJ POZIOMY y = 0

        xs, zs = horizontal_section(
            x,
            y,
            z,
            y_value=0.0
        )

        x_dense, z_dense = spline_interpolation(
            xs,
            zs
        )

        z_true = funkcja(
            x_dense,
            np.zeros_like(x_dense)
        )

        error = np.abs(
            z_dense - z_true
        )

        print(
            f"N={N}, horizontal, max error={np.max(error):.20e}"
        )

        plt.figure()

        plt.scatter(
            xs,
            zs,
            label="węzły"
        )

        plt.plot(
            x_dense,
            z_dense,
            label="spline"
        )

        plt.plot(
            x_dense,
            z_true,
            "--",
            label="dokładna"
        )

        plt.xlabel("x")
        plt.ylabel("z")

        plt.title(
            f"{nazwa}, y=0, N={N}"
        )

        plt.legend()
        plt.grid()

        plt.savefig(
            f"wykres_{nazwa}_horizontal_N{N}.png"
        )

        plt.close()

        # PRZEKRÓJ PIONOWY x = 0

        ys, zs = vertical_section(
            x,
            y,
            z,
            x_value=0.0
        )

        y_dense, z_dense = spline_interpolation(
            ys,
            zs
        )

        z_true = funkcja(
            np.zeros_like(y_dense),
            y_dense
        )

        error = np.abs(
            z_dense - z_true
        )

        print(
            f"N={N}, vertical, max error={np.max(error):.20e}"
        )

        plt.figure()

        plt.scatter(
            ys,
            zs,
            label="węzły"
        )

        plt.plot(
            y_dense,
            z_dense,
            label="spline"
        )

        plt.plot(
            y_dense,
            z_true,
            "--",
            label="dokładna"
        )

        plt.xlabel("y")
        plt.ylabel("z")

        plt.title(
            f"{nazwa}, x=0, N={N}"
        )

        plt.legend()
        plt.grid()

        plt.savefig(
            f"wykres_{nazwa}_vertical_N{N}.png"
        )

        plt.close()
