import os
import numpy as np
import pandas as pd

try:
    from oct2py import Oct2Py
    OCT2PY_AVAILABLE = True
except ImportError:
    OCT2PY_AVAILABLE = False


def executar_octave(dados_entrada: dict, pasta_scripts: str = "./octave_scripts") -> dict:
    if not OCT2PY_AVAILABLE:
        raise RuntimeError("Biblioteca 'oct2py' não instalada.")

    oc = Oct2Py()
    if os.path.exists(pasta_scripts):
        oc.addpath(os.path.abspath(pasta_scripts))

    f = float(dados_entrada["frequencia"])
    rho = float(dados_entrada["resistividade"])
    comprimento = float(dados_entrada["comprimento"])
    usar_pararaios = bool(dados_entrada["usar_pararaios"])
    transposta = bool(dados_entrada["transposta"])
    usar_carson = bool(dados_entrada["usar_carson"])

    fases = dados_entrada["fases"]
    pararaios = dados_entrada["pararaios"]

    mat_fases = fases[["X (m)", "Y (m)", "Raio (m)", "RMG (m)", "R_ca (Ω/km)"]].to_numpy(dtype=float)
    mat_pr = (
        pararaios[["X (m)", "Y (m)", "Raio (m)", "RMG (m)", "R_ca (Ω/km)"]].to_numpy(dtype=float)
        if (usar_pararaios and len(pararaios) > 0)
        else np.empty((0, 5))
    )

    Z_abc, Z_012, C_abc, C_012 = oc.calcular_parametros_anderson(
        mat_fases,
        mat_pr,
        f,
        rho,
        int(usar_pararaios),
        int(transposta),
        int(usar_carson),
        nout=4,
    )

    oc.exit()

    w = 2 * np.pi * f
    Z_abc = np.array(Z_abc, dtype=complex)
    Z_012 = np.array(Z_012, dtype=complex)
    C_abc = np.array(C_abc, dtype=float)
    C_012 = np.array(C_012, dtype=float)

    return {
        "Z_abc": Z_abc,
        "Z_012": Z_012,
        "C_abc": C_abc,
        "C_012": C_012,
        "Y_abc": 1j * w * C_abc,
        "Y_012": 1j * w * C_012,
        "comprimento": comprimento,
        "origem": "GNU Octave (calcular_parametros_anderson.m)",
    }


def executar_simulacao_fallback(dados_entrada: dict) -> dict:
    f = float(dados_entrada["frequencia"])
    rho = float(dados_entrada["resistividade"])
    comprimento = float(dados_entrada["comprimento"])
    usar_pararaios = bool(dados_entrada["usar_pararaios"])
    transposta = bool(dados_entrada["transposta"])
    usar_carson = bool(dados_entrada["usar_carson"])

    df_f = dados_entrada["fases"]
    df_p = dados_entrada["pararaios"]

    df_total = (
        pd.concat([df_f, df_p], ignore_index=True)
        if (usar_pararaios and len(df_p) > 0)
        else df_f.copy()
    )

    n = len(df_total)
    n_fases = len(df_f)
    w = 2 * np.pi * f
    mu0 = 4e-7 * np.pi
    eps0 = 8.854e-12  # Mesma constante do Exemplo 5.2

    x = df_total["X (m)"].to_numpy(dtype=float)
    y = df_total["Y (m)"].to_numpy(dtype=float)
    r_ext = df_total["Raio (m)"].to_numpy(dtype=float)
    rmg = df_total["RMG (m)"].to_numpy(dtype=float)
    r_ca_m = df_total["R_ca (Ω/km)"].to_numpy(dtype=float) / 1000.0

    Z_prim = np.zeros((n, n), dtype=complex)
    P_prim = np.zeros((n, n), dtype=float)

    De = 659.0 * np.sqrt(rho / f)
    rd = 9.869e-7 * f

    for i in range(n):
        for j in range(n):
            if i == j:
                if usar_carson:
                    X_ii = (w * mu0 / (2 * np.pi)) * np.log(De / rmg[i])
                    R_ii = r_ca_m[i] + rd
                else:
                    X_ii = (w * mu0 / (2 * np.pi)) * np.log((2 * y[i]) / rmg[i])
                    R_ii = r_ca_m[i]
                Z_prim[i, i] = R_ii + 1j * X_ii
                P_prim[i, i] = (1 / (2 * np.pi * eps0)) * np.log((2 * y[i]) / r_ext[i])
            else:
                D_ij = np.hypot(x[i] - x[j], y[i] - y[j])
                D_ij_img = np.hypot(x[i] - x[j], y[i] + y[j])

                if usar_carson:
                    X_ij = (w * mu0 / (2 * np.pi)) * np.log(De / D_ij)
                    R_ij = rd
                else:
                    X_ij = (w * mu0 / (2 * np.pi)) * np.log(D_ij_img / D_ij)
                    R_ij = 0.0
                Z_prim[i, j] = R_ij + 1j * X_ij
                P_prim[i, j] = (1 / (2 * np.pi * eps0)) * np.log(D_ij_img / D_ij)

    Z_prim *= 1000.0
    P_prim /= 1000.0

    if n > n_fases:
        Z_abc = Z_prim[:n_fases, :n_fases] - (
            Z_prim[:n_fases, n_fases:]
            @ np.linalg.inv(Z_prim[n_fases:, n_fases:])
            @ Z_prim[n_fases:, :n_fases]
        )
        P_abc = P_prim[:n_fases, :n_fases] - (
            P_prim[:n_fases, n_fases:]
            @ np.linalg.inv(P_prim[n_fases:, n_fases:])
            @ P_prim[n_fases:, :n_fases]
        )
    else:
        Z_abc = Z_prim
        P_abc = P_prim

    C_abc = np.linalg.inv(P_abc)

    if transposta and n_fases == 3:
        z_s = np.mean(np.diag(Z_abc))
        z_m = (np.sum(Z_abc) - np.trace(Z_abc)) / 6.0
        Z_abc = np.full((3, 3), z_m, dtype=complex)
        np.fill_diagonal(Z_abc, z_s)

        c_s = np.mean(np.diag(C_abc))
        c_m = (np.sum(C_abc) - np.trace(C_abc)) / 6.0
        C_abc = np.full((3, 3), c_m, dtype=float)
        np.fill_diagonal(C_abc, c_s)

    a = np.exp(1j * 2 * np.pi / 3)
    T = np.array([[1, 1, 1], [1, a**2, a], [1, a, a**2]], dtype=complex)
    T_inv = np.linalg.inv(T)

    Z_012 = T_inv @ Z_abc @ T
    Y_abc = 1j * w * C_abc
    Y_012 = T_inv @ Y_abc @ T
    C_012 = np.imag(Y_012) / w

    return {
        "Z_abc": Z_abc,
        "Z_012": Z_012,
        "C_abc": C_abc,
        "C_012": C_012,
        "Y_abc": Y_abc,
        "Y_012": Y_012,
        "comprimento": comprimento,
        "origem": "Motor NumPy (Equações Anderson)",
    }