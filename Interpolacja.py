import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline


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

for N in [20, 40, 80, 160]:
    x, y, z = load_data(f"wyniki_N{N}.csv")

    xs, zs = horizontal_section(
        x,
        y,
        z,
        y_value=0.0
    )
    # print("Liczba punktów w przekroju:", len(xs))

    x_dense, z_dense = spline_interpolation(
        xs,
        zs
    )

    z_true = x_dense**2
    error = np.abs(z_dense - z_true)
    print(f"N={N}, horizontal, max error={np.max(error):.20f}")    
        

    plt.scatter(xs, zs, label="węzły")
    plt.plot(x_dense, z_dense, label="spline")
    plt.xlabel("x")
    plt.ylabel("z")
    plt.legend()
    plt.grid()
    plt.savefig(f"wykres_horizontal_N{N}.png")
    plt.close()


for N in [20, 40, 80, 160]:
    x, y, z = load_data(f"wyniki_N{N}.csv")

    ys, zs = vertical_section(
        x,
        y,
        z,
        x_value=0.0
    )
    # print("Liczba punktów w przekroju:", len(ys))

    y_dense, z_dense = spline_interpolation(
        ys,
        zs
    )

    z_true = -y_dense**2
    error = np.abs(z_dense - z_true)
    print(f"N={N}, vertical, max error={np.max(error):.20f}") 

    plt.scatter(ys, zs, label="węzyły")
    plt.plot(y_dense, z_dense, label="spline")
    plt.xlabel("y")
    plt.ylabel("z")
    plt.legend()
    plt.grid()
    plt.savefig(f"wykres_vertical_N{N}.png")
    plt.close()

    
