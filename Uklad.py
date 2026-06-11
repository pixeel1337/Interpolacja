import numpy as np
import csv
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve


funkcje = {
    "x2_minus_y2": lambda x, y: x**2 - y**2,
    "2xy": lambda x, y: 2 * x * y,
    "x3_minus_3xy2": lambda x, y: x**3 - 3 * x * y**2
}


def generuj_siatke_i_slowniki(N):
    h = 2.0 / N
    wspolrzedne_na_id = {}
    id_na_wspolrzedne = {}

    licznik_id = 0
    zakres = range(-N // 2, N // 2 + 1)

    for i in zakres:
        for j in zakres:
            x = i * h
            y = j * h

            if x**2 + y**2 < 1.0 - 1e-9:
                wspolrzedne_na_id[(i, j)] = licznik_id
                id_na_wspolrzedne[licznik_id] = (i, j)
                licznik_id += 1

    return wspolrzedne_na_id, id_na_wspolrzedne, h


def buduj_i_rozwiaz_uklad(wspolrzedne_na_id, id_na_wspolrzedne, h, funkcja):
    M = len(wspolrzedne_na_id)
    A = lil_matrix((M, M))
    B = np.zeros(M)

    for index in range(M):
        i, j = id_na_wspolrzedne[index]
        x0 = i * h
        y0 = j * h

        kierunki = [
            (1, 0, "x", 1),
            (-1, 0, "x", -1),
            (0, 1, "y", 1),
            (0, -1, "y", -1)
        ]

        suma_centralna = 0.0

        for di, dj, os, znak in kierunki:
            sasiad_ij = (i + di, j + dj)

            if sasiad_ij in wspolrzedne_na_id:
                sasiad_index = wspolrzedne_na_id[sasiad_ij]
                A[index, sasiad_index] = -1.0
                suma_centralna += 1.0
            else:
                if os == "x":
                    x_brzeg = znak * np.sqrt(1.0 - y0**2)
                    y_brzeg = y0
                else:
                    x_brzeg = x0
                    y_brzeg = znak * np.sqrt(1.0 - x0**2)

                h_prim = np.sqrt((x_brzeg - x0)**2 + (y_brzeg - y0)**2)

                if h_prim < 1e-10:
                    h_prim = h

                wsp = h / h_prim

                suma_centralna += wsp
                B[index] += wsp * funkcja(x_brzeg, y_brzeg)

        A[index, index] = suma_centralna

    Z = spsolve(A.tocsr(), B)

    errors = []

    for idx in range(len(Z)):
        i, j = id_na_wspolrzedne[idx]
        x = i * h
        y = j * h
        exact = funkcja(x, y)
        errors.append(abs(Z[idx] - exact))

    print(f"Maksymalny błąd na siatce: {np.max(errors):.2e}")
    print(f"Średni błąd na siatce:     {np.mean(errors):.2e}")

    return Z


def zapisz_wynik_do_csv(id_na_wspolrzedne, h, Z, nazwa_pliku):
    with open(nazwa_pliku, mode="w", newline="", encoding="utf-8") as plik:
        pisarz = csv.writer(plik)

        pisarz.writerow(["id", "x", "y", "z"])

        for index in range(len(Z)):
            i, j = id_na_wspolrzedne[index]
            x = i * h
            y = j * h
            z_val = Z[index]

            pisarz.writerow([index, f"{x:.6f}", f"{y:.6f}", f"{z_val:.10f}"])

    print(f"Zapisano dane do pliku: {nazwa_pliku}")


if __name__ == "__main__":
    for nazwa, funkcja in funkcje.items():
        print()
        print("#" * 60)
        print("FUNKCJA:", nazwa)
        print("#" * 60)

        for N in [20, 40, 80, 160]:
            wsp_na_id, id_na_wsp, h = generuj_siatke_i_slowniki(N)

            print()
            print("=" * 40)
            print("N =", N)

            Z = buduj_i_rozwiaz_uklad(
                wsp_na_id,
                id_na_wsp,
                h,
                funkcja
            )

            zapisz_wynik_do_csv(
                id_na_wsp,
                h,
                Z,
                f"wyniki_{nazwa}_N{N}.csv"
            )
