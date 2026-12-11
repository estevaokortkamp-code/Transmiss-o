from pathlib import Path
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# =============================================================================
# CONSTANTES FÍSICAS, FATORES DE CONVERSÃO E IDENTIDADE VISUAL (PALETA UFCIRJ)
# =============================================================================
MU0 = 4.0e-7 * np.pi                 # Permeabilidade magnética do vácuo (H/m)
EPS0 = 8.854187817e-12               # Permissividade elétrica do vácuo (F/m)
FT_PARA_M = 0.3048                   # 1 pé internacional = 0,3048 m (exato)
MI_PARA_KM = 1.609344                # 1 milha internacional = 1,609344 km (exato)

TOL_ACOPLAMENTO = 1e-9               # Tolerância RELATIVA (fora da diagonal / maior termo da diagonal)
COND_MAX_MATRIZ = 1e12               # Limite de condicionamento numérico

# Identidade visual UFCIRJ + contraste funcional (Longitudinal vs. Transversal)
UFCIRJ_MARINHO = "#00467F"
UFCIRJ_PETROLEO = "#007F8B"
COR_LONG = UFCIRJ_MARINHO            # Diagonal das matrizes longitudinais [Z]
COR_TRANSV = UFCIRJ_PETROLEO              # Diagonal das matrizes transversais [P], [C], [Y]

COR_FASES = {0: "#D62828", 1: "#E09F00", 2: UFCIRJ_MARINHO}  # A, B, C
COR_PR = "#4A5568"
COR_SOLO = "#6E472B"
COR_TORRE = "#94A3B8"
COR_DESTAQUE = UFCIRJ_PETROLEO

UNID_SI = "Sistema Internacional (m / km)"
UNID_IMP = "Sistema Imperial — Anderson (ft / mi)"

OUT_KM = "Por km (Ω/km · nF/km)"
OUT_MI = "Por milha (Ω/mi · nF/mi)"
OUT_TOT = "Total da linha (Ω · μF · S)"

TRANSP_NAO = "Sem transposição"
TRANSP_IDEAL = "Transposição ideal (3 trechos iguais)"
TRANSP_NAO_IDEAL = "Transposição não ideal (trechos personalizados)"


# =============================================================================
# ETAPA 1: VALIDAÇÃO, CONVERSÃO DE UNIDADES E MOTOR MATEMÁTICO (EM SI)
# =============================================================================

def df_si_para_ui(df_si: pd.DataFrame, eh_si: bool) -> pd.DataFrame:
    """Converte DataFrame de condutores do SI (m, Ω/km) para a unidade selecionada na tela."""
    if eh_si:
        return df_si.copy()
    df_ui = pd.DataFrame(index=df_si.index)
    if "Fase" in df_si.columns:
        df_ui["Fase"] = df_si["Fase"]
    if "ID" in df_si.columns:
        df_ui["ID"] = df_si["ID"]
    df_ui["X (ft)"] = df_si["X (m)"] / FT_PARA_M
    df_ui["Y (ft)"] = df_si["Y (m)"] / FT_PARA_M
    df_ui["Raio (ft)"] = df_si["Raio (m)"] / FT_PARA_M
    df_ui["RMG (ft)"] = df_si["RMG (m)"] / FT_PARA_M
    df_ui["R_ca (Ω/mi)"] = df_si["R_ca (Ω/km)"] * MI_PARA_KM
    return df_ui


def df_ui_para_si(df_ui: pd.DataFrame, eh_si: bool) -> pd.DataFrame:
    """Converte DataFrame editado na tela para o padrão interno SI (m, Ω/km)."""
    if eh_si:
        return df_ui.copy()
    df_si = pd.DataFrame(index=df_ui.index)
    if "Fase" in df_ui.columns:
        df_si["Fase"] = df_ui["Fase"]
    if "ID" in df_ui.columns:
        df_si["ID"] = df_ui["ID"]
    df_si["X (m)"] = df_ui["X (ft)"] * FT_PARA_M
    df_si["Y (m)"] = df_ui["Y (ft)"] * FT_PARA_M
    df_si["Raio (m)"] = df_ui["Raio (ft)"] * FT_PARA_M
    df_si["RMG (m)"] = df_ui["RMG (ft)"] * FT_PARA_M
    df_si["R_ca (Ω/km)"] = df_ui["R_ca (Ω/mi)"] / MI_PARA_KM
    return df_si


def validar_entradas(cabos: pd.DataFrame, f: float, rho: float, comp_km: float, usar_carson: bool) -> list[str]:
    """Valida parâmetros físicos e geométricos (em SI) antes do cálculo matricial."""
    avisos: list[str] = []

    if not np.isfinite(f) or f <= 0.0:
        raise ValueError("A frequência f deve ser maior que zero (f > 0 Hz).")
    if not np.isfinite(rho) or rho <= 0.0:
        raise ValueError("A resistividade do solo ρ deve ser maior que zero (ρ > 0 Ω·m).")
    if not np.isfinite(comp_km) or comp_km <= 0.0:
        raise ValueError("O comprimento da linha L deve ser maior que zero.")

    colunas_num = ["X (m)", "Y (m)", "Raio (m)", "RMG (m)", "R_ca (Ω/km)"]
    dados = cabos[colunas_num].to_numpy(dtype=float)
    if np.isnan(dados).any() or not np.isfinite(dados).all():
        raise ValueError("Preencha todas as células das tabelas com valores numéricos válidos.")

    x = cabos["X (m)"].to_numpy(dtype=float)
    y = cabos["Y (m)"].to_numpy(dtype=float)
    raio = cabos["Raio (m)"].to_numpy(dtype=float)
    rmg = cabos["RMG (m)"].to_numpy(dtype=float)
    r_ca = cabos["R_ca (Ω/km)"].to_numpy(dtype=float)

    if (y <= 0.0).any():
        raise ValueError("Todos os condutores devem estar acima do solo (Y > 0).")
    if (raio <= 0.0).any() or (rmg <= 0.0).any():
        raise ValueError("Raio e RMG devem ser maiores que zero.")
    if (r_ca < 0.0).any():
        raise ValueError("A resistência CA não pode ser negativa.")
    if (raio >= y).any():
        raise ValueError("O raio do condutor não pode ser maior ou igual à altura Y.")
    if (rmg > raio).any():
        avisos.append("Há condutor com RMG maior que o raio físico (incomum para condutor singelo).")

    De = 659.0 * np.sqrt(rho / f)
    if usar_carson and (De <= rmg).any():
        raise ValueError("Profundidade equivalente de Carson (De) inválida para os valores informados.")

    n = len(cabos)
    for i in range(n):
        for j in range(i + 1, n):
            d_ij = float(np.hypot(x[i] - x[j], y[i] - y[j]))
            if d_ij <= (raio[i] + raio[j]):
                raise ValueError(f"Os condutores {i + 1} e {j + 1} estão sobrepostos ou na mesma posição.")
            if usar_carson and De <= d_ij:
                raise ValueError("Distância entre condutores excede o limite do modelo de Carson simplificado.")

    return avisos


def resolver_sistema_linear(A: np.ndarray, B: np.ndarray, nome: str) -> np.ndarray:
    """Resolve A · X = B via decomposição LU (np.linalg.solve) verificando condicionamento."""
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        raise ValueError(f"A matriz '{nome}' contém valores inválidos.")
    try:
        cond = float(np.linalg.cond(A))
        if not np.isfinite(cond) or cond > COND_MAX_MATRIZ:
            raise ValueError(f"A matriz '{nome}' é singular ou mal condicionada.")
        return np.linalg.solve(A, B)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"Não foi possível inverter a matriz '{nome}': {exc}") from exc


def montar_matrizes_primitivas(cabos: pd.DataFrame, f: float, rho: float, usar_carson: bool):
    """
    PASSO 1: Monta as matrizes primitivas (n x n) em SI:
    - Z_prim (Ω/km): Equações de Carson simplificadas (ou método das imagens).
    - P_prim (km/F): Coeficientes de potencial de Maxwell (método das imagens).
    """
    n = len(cabos)
    w = 2.0 * np.pi * f
    De = 659.0 * np.sqrt(rho / f)             # Profundidade equivalente de retorno pelo solo (m)
    rd = (w * MU0) / 8.0                      # Resistência de retorno pelo solo (Ω/m)
    fator_ind = (w * MU0) / (2.0 * np.pi)     # Ω/m
    fator_cap = 1.0 / (2.0 * np.pi * EPS0)    # m/F

    x = cabos["X (m)"].to_numpy(dtype=float)
    y = cabos["Y (m)"].to_numpy(dtype=float)
    raio = cabos["Raio (m)"].to_numpy(dtype=float)
    rmg = cabos["RMG (m)"].to_numpy(dtype=float)
    r_ca_m = cabos["R_ca (Ω/km)"].to_numpy(dtype=float) / 1000.0

    Z_prim = np.zeros((n, n), dtype=complex)
    P_prim = np.zeros((n, n), dtype=float)

    for i in range(n):
        if usar_carson:
            R_ii = r_ca_m[i] + rd
            X_ii = fator_ind * np.log(De / rmg[i])
        else:
            R_ii = r_ca_m[i]
            X_ii = fator_ind * np.log((2.0 * y[i]) / rmg[i])

        Z_prim[i, i] = (R_ii + 1j * X_ii) * 1000.0
        P_prim[i, i] = (fator_cap * np.log((2.0 * y[i]) / raio[i])) / 1000.0

        for j in range(i + 1, n):
            d_ij = np.hypot(x[i] - x[j], y[i] - y[j])
            D_ij_img = np.hypot(x[i] - x[j], y[i] + y[j])

            if usar_carson:
                R_ij = rd
                X_ij = fator_ind * np.log(De / d_ij)
            else:
                R_ij = 0.0
                X_ij = fator_ind * np.log(D_ij_img / d_ij)

            z_mut = (R_ij + 1j * X_ij) * 1000.0
            Z_prim[i, j] = z_mut
            Z_prim[j, i] = z_mut

            p_mut = (fator_cap * np.log(D_ij_img / d_ij)) / 1000.0
            P_prim[i, j] = p_mut
            P_prim[j, i] = p_mut

    return Z_prim, P_prim


def aplicar_reducao_kron(M_prim: np.ndarray, n_fases: int = 3, nome: str = "M_prim") -> np.ndarray:
    """PASSO 2: Redução de Kron para cabos para-raios continuamente aterrados (V_pr = 0)."""
    if M_prim.shape[0] <= n_fases:
        return M_prim.copy()

    M_aa = M_prim[:n_fases, :n_fases]
    M_ag = M_prim[:n_fases, n_fases:]
    M_ga = M_prim[n_fases:, :n_fases]
    M_gg = M_prim[n_fases:, n_fases:]

    return M_aa - M_ag @ resolver_sistema_linear(M_gg, M_ga, nome)


def permutacoes_transposicao(M_abc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retorna as 3 matrizes permutadas correspondentes às posições ABC (123), BCA (231) e CAB (312)."""
    M1 = M_abc.copy()
    M2 = np.array([
        [M_abc[1, 1], M_abc[1, 2], M_abc[1, 0]],
        [M_abc[2, 1], M_abc[2, 2], M_abc[2, 0]],
        [M_abc[0, 1], M_abc[0, 2], M_abc[0, 0]],
    ], dtype=M_abc.dtype)
    M3 = np.array([
        [M_abc[2, 2], M_abc[2, 0], M_abc[2, 1]],
        [M_abc[0, 2], M_abc[0, 0], M_abc[0, 1]],
        [M_abc[1, 2], M_abc[1, 0], M_abc[1, 1]],
    ], dtype=M_abc.dtype)
    return M1, M2, M3


def aplicar_transposicao(
    M_abc: np.ndarray,
    pesos: tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
) -> np.ndarray:
    """
    PASSO 3: Transposição (média ponderada das 3 permutações cíclicas nos trechos L1, L2, L3):
      M_eq = w1 * M1 (ABC) + w2 * M2 (BCA) + w3 * M3 (CAB)
    """
    w1, w2, w3 = pesos
    M1, M2, M3 = permutacoes_transposicao(M_abc)
    return w1 * M1 + w2 * M2 + w3 * M3


def transformar_fortescue(M_abc: np.ndarray) -> np.ndarray:
    """PASSO 4: Transformação de Fortescue M_012 = T⁻¹ · M_abc · T (ordem: 0, 1, 2)."""
    a = np.exp(1j * 2.0 * np.pi / 3.0)
    T = np.array([
        [1.0, 1.0, 1.0],
        [1.0, a**2, a],
        [1.0, a, a**2],
    ], dtype=complex)
    return resolver_sistema_linear(T, M_abc.astype(complex) @ T, "T (Fortescue)")


def tem_acoplamento(M: np.ndarray, tol: float = TOL_ACOPLAMENTO) -> bool:
    """Detecta termos fora da diagonal (tolerância relativa ao maior termo da diagonal)."""
    fora = float(np.max(np.abs(M[~np.eye(M.shape[0], dtype=bool)])))
    ref = float(np.max(np.abs(np.diag(M))))
    return fora > tol * ref


# =============================================================================
# ETAPA 2: FORMATAÇÃO VISUAL (LATEX, TABELAS E GRÁFICO DA TORRE)
# =============================================================================

def _formatar_numero(val: complex | float, casas: int, complexo: bool, compacto: bool, cientifico: bool) -> str:
    if not complexo:
        v = float(np.real(val))
        return f"{v:.3e}" if cientifico else f"{v:.{casas}f}"

    re, im = float(np.real(val)), float(np.imag(val))
    sinal = "+" if im >= 0 else "-"
    if cientifico:
        sep = "" if compacto else " "
        return f"{re:.2e}{sep}{sinal}{sep}j{abs(im):.2e}"
    if compacto:
        return f"{re:.{casas}f}{sinal}j{abs(im):.{casas}f}"
    return f"{re:.{casas}f} {sinal} j{abs(im):.{casas}f}"


def para_latex(
    mat: np.ndarray,
    escala: float = 1.0,
    complexo: bool = True,
    destacar_diagonal: bool = True,
    cor_diagonal: str = COR_LONG,
    cientifico: bool = False,
) -> str:
    """Formata matriz NumPy em bmatrix LaTeX adaptando fonte e casas decimais à ordem n."""
    M = mat * escala
    n = M.shape[0]
    if n >= 5 or cientifico:
        tam, casas, compacto = r"\scriptsize", 3, True
    elif n == 4:
        tam, casas, compacto = r"\small", 4, False
    else:
        tam, casas, compacto = "", 4, False

    linhas = []
    for i, linha in enumerate(M):
        cols = []
        for j, val in enumerate(linha):
            txt = _formatar_numero(val, casas, complexo, compacto, cientifico)
            if destacar_diagonal and i == j:
                txt = rf"\textcolor{{{cor_diagonal}}}{{\mathbf{{{txt}}}}}"
            cols.append(txt)
        linhas.append(" & ".join(cols))
    corpo = r"\begin{bmatrix} " + r" \\ ".join(linhas) + r" \end{bmatrix}"
    return "{" + tam + " " + corpo + "}"


def rotulos_cabos(df: pd.DataFrame) -> list[str]:
    fase = df["Fase"] if "Fase" in df.columns else pd.Series([None] * len(df), index=df.index)
    ident = df["ID"] if "ID" in df.columns else pd.Series([None] * len(df), index=df.index)
    rot = [str(a if pd.notna(a) else b).split()[-1] for a, b in zip(fase, ident)]
    vistos, unicos = {}, []
    for r in rot:
        vistos[r] = vistos.get(r, 0) + 1
        unicos.append(r if vistos[r] == 1 else f"{r}_{vistos[r]}")
    return unicos


def matriz_para_df(M: np.ndarray, rotulos: list[str], complexo: bool = True, cientifico: bool = False) -> pd.DataFrame:
    dados = [
        [_formatar_numero(v, casas=6 if cientifico else 4, complexo=complexo, compacto=False, cientifico=cientifico)
         for v in linha]
        for linha in M
    ]
    return pd.DataFrame(dados, index=rotulos, columns=rotulos)


def desenhar_torre(df_fases: pd.DataFrame, df_pr: pd.DataFrame, usar_pr: bool, ver_imagens: bool,
                   unid_geom: str, mostrar_cotas: bool = False):
    """Seção transversal da torre (escala 1:1) na unidade geométrica selecionada (m ou ft)."""
    col_x, col_y = f"X ({unid_geom})", f"Y ({unid_geom})"
    fig = go.Figure()
    hover = f"<b>%{{text}}</b><br>x = %{{x:.3f}} {unid_geom}<br>y = %{{y:.3f}} {unid_geom}<extra></extra>"

    pr_ok = usar_pr and len(df_pr) > 0
    xs_all = list(df_fases[col_x]) + (list(df_pr[col_x]) if pr_ok else [])
    ys_all = list(df_fases[col_y]) + (list(df_pr[col_y]) if pr_ok else [])

    max_x = max(abs(v) for v in xs_all)
    x_lim = max(max_x * 2.2, 6.0 if unid_geom == "m" else 20.0)
    y_max = max(ys_all)
    y_min = -y_max * 1.18 if ver_imagens else (-2.0 if unid_geom == "m" else -6.0)

    fig.add_hrect(y0=y_min, y1=0, fillcolor=COR_SOLO, opacity=0.10, line_width=0)
    fig.add_hline(y=0, line_width=3, line_color=COR_SOLO,
                  annotation_text=f"Solo (y = 0 {unid_geom})", annotation_position="top right")

    # Silhueta discreta da torre: mastro central + cruzetas até cada condutor
    sx, sy = [0, 0, None], [0, y_max, None]
    for x_c, y_c in zip(xs_all, ys_all):
        if x_c != 0:
            sx += [0, x_c, None]
            sy += [y_c, y_c, None]
    fig.add_trace(go.Scatter(
        x=sx, y=sy, mode="lines", line=dict(width=1.5, dash="dash", color=COR_TORRE),
        showlegend=False, hoverinfo="skip",
    ))

    if ver_imagens:
        for i, row in df_fases.reset_index(drop=True).iterrows():
            fig.add_trace(go.Scatter(
                x=[row[col_x], row[col_x]], y=[row[col_y], -row[col_y]],
                mode="lines", line=dict(width=1, dash="dot", color=COR_FASES.get(i, "#888")),
                showlegend=False, hoverinfo="skip",
            ))

    for i, row in df_fases.reset_index(drop=True).iterrows():
        cor = COR_FASES.get(i, "#888")
        nome = str(row["Fase"]).split()[-1]
        fig.add_trace(go.Scatter(
            x=[row[col_x]], y=[row[col_y]], text=[nome],
            mode="markers+text", textposition="top center",
            marker=dict(size=13, color=cor), name=f"Fase {nome}",
            legendgroup=nome, hovertemplate=hover,
        ))
        if ver_imagens:
            fig.add_trace(go.Scatter(
                x=[row[col_x]], y=[-row[col_y]], text=[f"{nome}'"],
                mode="markers+text", textposition="bottom center",
                marker=dict(size=11, color="rgba(0,0,0,0)", line=dict(width=2, color=cor)),
                name=f"Imagem {nome}'", legendgroup=nome, hovertemplate=hover,
            ))

    if pr_ok:
        fig.add_trace(go.Scatter(
            x=df_pr[col_x], y=df_pr[col_y],
            text=df_pr["ID"].astype(str).str.split().str[-1],
            mode="markers+text", textposition="top center",
            marker=dict(size=11, symbol="triangle-up", color=COR_PR),
            name="Para-raios", showlegend=True, hovertemplate=hover,
        ))

    if mostrar_cotas:
        fases = df_fases.reset_index(drop=True)
        xa, xb, y_ph = float(fases.loc[0, col_x]), float(fases.loc[1, col_x]), float(fases.loc[0, col_y])
        cota = dict(xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=2,
                    arrowside="end+start", arrowwidth=1, arrowcolor=COR_TORRE, text="")
        y_d = y_ph - 0.10 * y_max
        fig.add_annotation(x=xb, y=y_d, ax=xa, ay=y_d, **cota)
        fig.add_annotation(x=(xa + xb) / 2, y=y_d, text=f"{abs(xb - xa):.2f} {unid_geom}",
                           showarrow=False, yshift=9, font=dict(size=10, color=COR_TORRE))
        x_h = -0.75 * x_lim
        fig.add_annotation(x=x_h, y=y_ph, ax=x_h, ay=0.0, **cota)
        fig.add_annotation(x=x_h, y=y_ph / 2, text=f"h = {y_ph:.2f} {unid_geom}",
                           showarrow=False, xshift=-12, textangle=-90, font=dict(size=10, color=COR_TORRE))

    fig.update_layout(
        height=410,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="center", x=0.5,
                    font=dict(size=11)),
        xaxis=dict(title=f"X ({unid_geom})", range=[-x_lim, x_lim], zeroline=False),
        yaxis=dict(title=f"Altura Y ({unid_geom})", range=[y_min, y_max * 1.24],
                   scaleanchor="x", scaleratio=1, zeroline=False),
    )
    return fig


# =============================================================================
# ETAPA 3: CENÁRIOS PRÉ-CONFIGURADOS (PAUL M. ANDERSON — ARMAZENADOS EM SI)
# =============================================================================
PADRAO = "Padrão do app (exemplo base)"
_GEOM_FIG_4_6 = {
    "freq": 60.0,
    "rho": 100.0,
    "comp_km": 40.0 * MI_PARA_KM,
    "fases": {
        "x": [-10.0 * FT_PARA_M, 0.0, 10.0 * FT_PARA_M],
        "y": [45.0 * FT_PARA_M] * 3,
        "raio": [0.0220 * FT_PARA_M] * 3,
        "rmg": [0.01668 * FT_PARA_M] * 3,
        "rca": [0.278 / MI_PARA_KM] * 3,
    },
    "pr": {
        "x": [0.0],
        "y": [60.0 * FT_PARA_M],
        "raio": [0.015625 * FT_PARA_M],
        "rmg": [0.0010 * FT_PARA_M],
        "rca": [4.0 / MI_PARA_KM],
    },
}

_GEOM_FIG_5_2 = {
    "freq": 60.0,
    "rho": 100.0,
    "comp_km": 40.0 * MI_PARA_KM,
    "fases": {
        "x": [-14.0 * FT_PARA_M, 0.0, 14.0 * FT_PARA_M],
        "y": [40.0 * FT_PARA_M] * 3,
        "raio": [0.03575 * FT_PARA_M] * 3,
        "rmg": [0.0290 * FT_PARA_M] * 3,
        "rca": [0.216 / MI_PARA_KM] * 3,
    },
    "pr": _GEOM_FIG_4_6["pr"],
}

PRESETS = {
    PADRAO: {**_GEOM_FIG_4_6, "usar_pr": True, "transposta": True, "usar_carson": True},
    "Anderson — Ex. 4.1": {**_GEOM_FIG_4_6, "usar_pr": False, "transposta": False, "usar_carson": True},
    "Anderson — Ex. 4.2": {
        **_GEOM_FIG_4_6,
        "usar_pr": False,
        "transposta": False,
        "pesos_transp": (20.0, 30.0, 50.0),
        "usar_carson": True,
    },
    "Anderson — Ex. 4.9": {**_GEOM_FIG_4_6, "usar_pr": True, "transposta": False, "usar_carson": True},
    "Anderson — Ex. 5.2": {**_GEOM_FIG_5_2, "usar_pr": False, "transposta": False, "usar_carson": False},
}


# =============================================================================
# ETAPA 4: INTERFACE STREAMLIT
# =============================================================================

def main():
    st.set_page_config(
        page_title="Simulador de Linhas de Transmissão — UFCIRJ",
        page_icon="⚡",
        layout="wide",
    )

    st.markdown(
        f"""
        <style>
        .block-container {{ padding-top: 2.6rem; }}
        .titulo-app {{ font-size: clamp(1.45rem, 2.3vw, 2.1rem); font-weight: 750; line-height: 1.2;
                       color: {UFCIRJ_MARINHO}; margin: 0 0 .35rem 0;
                       overflow-wrap: anywhere; white-space: normal; }}
        .subtitulo-app {{ font-size: 1.02rem; color: {UFCIRJ_PETROLEO}; font-weight: 500;
                          margin: 0 0 1.4rem 0; }}
        .secao {{ font-size: 1.38rem; font-weight: 680; color: {UFCIRJ_MARINHO};
                  border-left: 5px solid {UFCIRJ_PETROLEO};
                  padding-left: .65rem; margin: 1.6rem 0 .8rem 0; }}
        .subsecao {{ font-size: 1.02rem; font-weight: 600; color: {UFCIRJ_MARINHO};
                     margin: .4rem 0 .3rem 0; }}
        .titulo-long {{ font-size: 1.12rem; font-weight: 680; color: {COR_LONG};
                        border-left: 4px solid {COR_LONG}; padding-left: .55rem; margin: 0 0 .4rem 0; }}
        .titulo-transv {{ font-size: 1.12rem; font-weight: 680; color: {COR_TRANSV};
                          border-left: 4px solid {COR_TRANSV}; padding-left: .55rem; margin: 0 0 .4rem 0; }}
        [data-testid="stSidebar"] h2 {{ color: {UFCIRJ_MARINHO}; }}
        .katex-display {{ overflow-x: auto; overflow-y: hidden; padding: .25rem 0;
                          text-align: left !important; }}
        .katex-display > .katex {{ text-align: left !important; }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    def secao(texto: str):
        st.markdown(f"<div class='secao'>{texto}</div>", unsafe_allow_html=True)

    def subsecao(texto: str):
        st.markdown(f"<div class='subsecao'>{texto}</div>", unsafe_allow_html=True)

    st.markdown(
        "<div class='titulo-app'>⚡ Cálculo Matricial de Parâmetros de Linhas de Transmissão</div>"
        "<div class='subtitulo-app'>Método das Imagens · Carson · Redução de Kron · Transposição · "
        "Componentes de Sequência</div>",
        unsafe_allow_html=True,
    )

    _base = PRESETS[PADRAO]
    st.session_state.setdefault("unidade_sis", UNID_SI)
    st.session_state.setdefault("unidade_ant", UNID_SI)
    st.session_state.setdefault("unidade_saida", OUT_KM)
    for _k in ("freq", "rho", "usar_pr", "usar_carson"):
        st.session_state.setdefault(_k, _base[_k])
    st.session_state.setdefault("comp_val", _base["comp_km"])
    st.session_state.setdefault("n_pr", len(_base["pr"]["x"]))
    st.session_state.setdefault("preset", PADRAO)
    st.session_state.setdefault("modo_transp", TRANSP_IDEAL if _base["transposta"] else TRANSP_NAO)
    st.session_state.setdefault("p_t1", 20.0)
    st.session_state.setdefault("p_t2", 30.0)
    st.session_state.setdefault("p_t3", 50.0)

    def ao_mudar_unidade():
        nova = st.session_state["unidade_sis"]
        ant = st.session_state["unidade_ant"]
        if nova == ant:
            return
        if nova == UNID_IMP:
            st.session_state["comp_val"] = float(st.session_state["comp_val"]) / MI_PARA_KM
            if st.session_state["unidade_saida"] == OUT_KM:
                st.session_state["unidade_saida"] = OUT_MI
        else:
            st.session_state["comp_val"] = float(st.session_state["comp_val"]) * MI_PARA_KM
            if st.session_state["unidade_saida"] == OUT_MI:
                st.session_state["unidade_saida"] = OUT_KM
        st.session_state["unidade_ant"] = nova

    def aplicar_preset():
        p = PRESETS.get(st.session_state["preset"])
        if p is None:
            return
        for k in ("freq", "rho", "usar_pr", "usar_carson"):
            st.session_state[k] = p[k]
        eh_si_atual = (st.session_state["unidade_sis"] == UNID_SI)
        st.session_state["comp_val"] = p["comp_km"] if eh_si_atual else (p["comp_km"] / MI_PARA_KM)
        st.session_state["n_pr"] = len(p["pr"]["x"])
        if "pesos_transp" in p:
            st.session_state["modo_transp"] = TRANSP_NAO_IDEAL
            st.session_state["p_t1"], st.session_state["p_t2"], st.session_state["p_t3"] = p["pesos_transp"]
        else:
            st.session_state["modo_transp"] = TRANSP_IDEAL if p["transposta"] else TRANSP_NAO

    with st.sidebar:
        base_dir = Path(__file__).parent
        logo_arquivo = next(
            (base_dir / f"logo_ufcirj.{ext}" for ext in ("jpg", "jpeg", "png")
             if (base_dir / f"logo_ufcirj.{ext}").exists()),
            None,
        )
        if logo_arquivo is not None:
            st.image(str(logo_arquivo), width="stretch")

        st.markdown("## Painel de controle")

        with st.container(border=True):
            st.markdown("**Unidades e cenário**")
            st.selectbox(
                "Sistema de unidades (entrada)",
                [UNID_SI, UNID_IMP],
                key="unidade_sis",
                on_change=ao_mudar_unidade,
                help="Define se os dados da torre e o comprimento da linha são inseridos em m/km ou ft/mi.",
            )
            st.selectbox(
                "Cenário (P. M. Anderson)", list(PRESETS), key="preset", on_change=aplicar_preset,
                help="Carrega os dados do cenário nos campos e tabelas na unidade selecionada.",
            )

        eh_si = (st.session_state["unidade_sis"] == UNID_SI)
        unid_geom = "m" if eh_si else "ft"
        unid_comp = "km" if eh_si else "mi"
        fator_dist_linha = 1.0 if eh_si else MI_PARA_KM

        with st.container(border=True):
            st.markdown("**Parâmetros do sistema**")
            freq = st.number_input("Frequência f (Hz)", key="freq", step=1.0, min_value=0.1, format="%.2f")
            rho = st.number_input("Resistividade do solo ρ (Ω·m)", key="rho", step=10.0,
                                  min_value=0.1, format="%.2f")
            comp_val = st.number_input(
                f"Comprimento da linha L ({unid_comp})",
                key="comp_val", step=5.0, min_value=0.01, format="%.4f",
            )

        with st.container(border=True):
            st.markdown("**Configuração da linha**")
            usar_pr = st.checkbox(
                "Cabo para-raios", key="usar_pr",
                help="Assume cabos para-raios continuamente aterrados (V_pr = 0) eliminados por Redução de Kron.",
            )
            n_pr = 1
            if usar_pr:
                n_pr = int(st.number_input(
                    "Quantidade de para-raios", key="n_pr", min_value=1, max_value=4, step=1,
                    help="Cada cabo para-raios é incluído na matriz primitiva e eliminado via Redução de Kron.",
                ))

            modo_transp = st.selectbox(
                "Transposição",
                [TRANSP_NAO, TRANSP_IDEAL, TRANSP_NAO_IDEAL],
                key="modo_transp",
                help="Ideal: 3 trechos iguais de L/3. Não ideal: o usuário define a participação (%) de cada trecho.",
            )
            if modo_transp == TRANSP_NAO_IDEAL:
                p1 = st.number_input("Trecho s₁ — pos. ABC (%)", key="p_t1", min_value=0.0, max_value=100.0, step=5.0, format="%.1f")
                p2 = st.number_input("Trecho s₂ — pos. BCA (%)", key="p_t2", min_value=0.0, max_value=100.0, step=5.0, format="%.1f")
                p3 = st.number_input("Trecho s₃ — pos. CAB (%)", key="p_t3", min_value=0.0, max_value=100.0, step=5.0, format="%.1f")
                st.caption(
                    f"Trechos: {comp_val * p1 / 100.0:.2f} {unid_comp} · "
                    f"{comp_val * p2 / 100.0:.2f} {unid_comp} · "
                    f"{comp_val * p3 / 100.0:.2f} {unid_comp}"
                )

            usar_carson = st.checkbox(
                "Correção de Carson", key="usar_carson",
                help="Equações de Carson simplificadas para retorno pelo solo. Desmarcado = Método das Imagens puro.",
            )

        with st.expander("Visualização", expanded=False):
            ver_imagens = st.checkbox("Mostrar imagens", value=True,
                                      help="Condutores-imagem espelhados em relação ao solo.")
            exibir_torre = st.checkbox("Exibir gráfico da torre", value=True,
                                       help="Mostra a seção transversal da torre.")
            mostrar_cotas = st.checkbox("Mostrar cotas no gráfico", value=False,
                                        help="Exibe o espaçamento entre fases e a altura dos condutores.")
            exibir_interm = st.checkbox("Exibir matrizes primitivas e de Kron", value=True,
                                        help="Mostra as matrizes [Z] e [P] antes e após a Redução de Kron.")

    nome_rot_geom = "metros" if eh_si else "pés"
    COLUNAS_NUM = {
        f"X ({unid_geom})": st.column_config.NumberColumn(
            f"X ({unid_geom})", format="%.3f", width="small", help=f"Posição horizontal, em {nome_rot_geom}"
        ),
        f"Y ({unid_geom})": st.column_config.NumberColumn(
            f"Y ({unid_geom})", format="%.3f", width="small", help=f"Altura em relação ao solo, em {nome_rot_geom}"
        ),
        f"Raio ({unid_geom})": st.column_config.NumberColumn(
            f"Raio ({unid_geom})", format="%.5f", width="small", help=f"Raio físico externo, em {nome_rot_geom}"
        ),
        f"RMG ({unid_geom})": st.column_config.NumberColumn(
            f"RMG ({unid_geom})", format="%.6f", width="small", help=f"Raio médio geométrico, em {nome_rot_geom}"
        ),
        f"R_ca (Ω/{unid_comp})": st.column_config.NumberColumn(
            f"Rca (Ω/{unid_comp})", format="%.4f", width="small", help=f"Resistência CA do condutor, em Ω/{unid_comp}"
        ),
    }

    preset_nome = st.session_state["preset"]
    preset_ativo = PRESETS[preset_nome]
    unid_tag = "si" if eh_si else "imp"

    secao("1 · Dados de entrada")

    if exibir_torre:
        col1, col2 = st.columns([1.45, 1])
    else:
        col1, col2 = st.container(), None

    with col1:
        subsecao("Condutores de fase")
        pf = preset_ativo["fases"]
        df_fases_base_si = pd.DataFrame({
            "Fase": ["🔴 A", "🟡 B", "🔵 C"],
            "X (m)": pf["x"],
            "Y (m)": pf["y"],
            "Raio (m)": pf["raio"],
            "RMG (m)": pf["rmg"],
            "R_ca (Ω/km)": pf["rca"],
        })
        df_fases_ui = st.data_editor(
            df_si_para_ui(df_fases_base_si, eh_si),
            hide_index=True, width="stretch", num_rows="fixed",
            column_config={"Fase": st.column_config.TextColumn("Fase", disabled=True, width="small",
                                                               help="Identificação e cor no gráfico"),
                           **COLUNAS_NUM},
            key=f"ed_fases_{preset_nome}_{unid_tag}",
        )
        df_fases_si = df_ui_para_si(df_fases_ui, eh_si)

        if usar_pr:
            subsecao("Cabo para-raios" if n_pr == 1 else f"Cabos para-raios ({n_pr})")
            pp = preset_ativo["pr"]
            if n_pr == len(pp["x"]):
                xs_pr, ys_pr = list(pp["x"]), list(pp["y"])
                raio_pr, rmg_pr, rca_pr = list(pp["raio"]), list(pp["rmg"]), list(pp["rca"])
            else:
                xs_pr = [0.0] if n_pr == 1 else [round(float(v), 4) for v in np.linspace(-3.048, 3.048, n_pr)]
                ys_pr = [pp["y"][0]] * n_pr
                raio_pr, rmg_pr, rca_pr = [pp["raio"][0]] * n_pr, [pp["rmg"][0]] * n_pr, [pp["rca"][0]] * n_pr
            df_pr_base_si = pd.DataFrame({
                "ID": [f"▲ PR{i + 1}" for i in range(n_pr)],
                "X (m)": xs_pr,
                "Y (m)": ys_pr,
                "Raio (m)": raio_pr,
                "RMG (m)": rmg_pr,
                "R_ca (Ω/km)": rca_pr,
            })
            df_pr_ui = st.data_editor(
                df_si_para_ui(df_pr_base_si, eh_si),
                num_rows="fixed", hide_index=True, width="stretch",
                column_config={"ID": st.column_config.TextColumn("ID", disabled=True, width="small",
                                                                 help="Identificação no gráfico"),
                               **COLUNAS_NUM},
                key=f"ed_pr_{preset_nome}_{n_pr}_{unid_tag}",
            )
            df_pr_ui = df_pr_ui.dropna(how="all").reset_index(drop=True)
            df_pr_si = df_ui_para_si(df_pr_ui, eh_si)
        else:
            df_pr_ui = pd.DataFrame()
            df_pr_si = pd.DataFrame(columns=["ID", "X (m)", "Y (m)", "Raio (m)", "RMG (m)", "R_ca (Ω/km)"])

    cabos_totais_si = pd.concat([df_fases_si, df_pr_si], ignore_index=True) if (usar_pr and len(df_pr_si) > 0) else df_fases_si
    comp_km = float(comp_val) * fator_dist_linha

    try:
        avisos = validar_entradas(cabos_totais_si, freq, rho, comp_km, usar_carson)
    except ValueError as err:
        st.error(str(err))
        st.stop()

    if modo_transp == TRANSP_NAO_IDEAL:
        soma_p = float(st.session_state["p_t1"] + st.session_state["p_t2"] + st.session_state["p_t3"])
        if abs(soma_p - 100.0) > 1e-3:
            st.error(f"Na transposição não ideal, a soma dos 3 trechos deve ser 100% (soma atual: {soma_p:.1f}%).")
            st.stop()

    for aviso in avisos:
        st.warning(aviso)

    if col2 is not None:
        with col2:
            subsecao("Geometria da torre e imagens")
            st.plotly_chart(
                desenhar_torre(df_fases_ui, df_pr_ui, usar_pr, ver_imagens, unid_geom, mostrar_cotas),
                width="stretch", config={"displayModeBar": False},
            )

    # =========================================================================
    # PIPELINE DE CÁLCULO (EXECUTADO INTEGRALMENTE EM SI: Ω/km e F/km)
    # =========================================================================
    try:
        Z_prim, P_prim = montar_matrizes_primitivas(cabos_totais_si, freq, rho, usar_carson)
        Z_kron = aplicar_reducao_kron(Z_prim, n_fases=3, nome="Z_prim")
        P_kron = aplicar_reducao_kron(P_prim, n_fases=3, nome="P_prim")

        Z_trechos: list[tuple[str, str, str, float, float, np.ndarray]] = []
        if modo_transp == TRANSP_IDEAL:
            pesos_transp = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
            desc_transp = "transposição ideal (3 × 33,3%)"
        elif modo_transp == TRANSP_NAO_IDEAL:
            w1 = float(st.session_state["p_t1"]) / 100.0
            w2 = float(st.session_state["p_t2"]) / 100.0
            w3 = float(st.session_state["p_t3"]) / 100.0
            pesos_transp = (w1, w2, w3)
            desc_transp = f"transposição não ideal ({w1*100:.1f}% / {w2*100:.1f}% / {w3*100:.1f}%)"
        else:
            pesos_transp = None
            desc_transp = "sem transposição"

        if pesos_transp is not None:
            Z_abc = aplicar_transposicao(Z_kron, pesos_transp)
            P_abc = aplicar_transposicao(P_kron, pesos_transp)
        else:
            Z_abc = Z_kron
            P_abc = P_kron
        C_abc = resolver_sistema_linear(P_abc, np.eye(3), "P_abc")

        if pesos_transp is not None:
            Z1, Z2, Z3 = permutacoes_transposicao(Z_kron)
            configs_trechos = [
                ("s₁", "123", "ABC", pesos_transp[0], Z1),
                ("s₂", "231", "BCA", pesos_transp[1], Z2),
                ("s₃", "312", "CAB", pesos_transp[2], Z3),
            ]
            for rot_s, idx_s, pos_s, w_k, Z_perm in configs_trechos:
                comp_k_exib = float(comp_val) * w_k
                Z_k_ohm = Z_perm * (comp_km * w_k)
                Z_trechos.append((rot_s, idx_s, pos_s, comp_k_exib, w_k, Z_k_ohm))

        w = 2.0 * np.pi * freq
        Z_012 = transformar_fortescue(Z_abc)
        C_012 = transformar_fortescue(C_abc)

        # Admitância transversal total concentrada (S)
        Y_abc_tot = 1j * w * (C_abc * comp_km)
        Y_012_tot = 1j * w * (C_012 * comp_km)
    except ValueError as err:
        st.error(str(err))
        st.stop()

    n_pr_ef = len(df_pr_si) if (usar_pr and len(df_pr_si) > 0) else 0
    acoplado = tem_acoplamento(Z_012) or tem_acoplamento(C_012)

    secao("2 · Resultados")
    st.caption(
        f"f = {freq:.2f} Hz · ρ = {rho:.2f} Ω·m · L = {comp_val:.2f} {unid_comp} "
        f"({comp_km:.2f} km / {comp_km / MI_PARA_KM:.2f} mi) · "
        f"{n_pr_ef} para-raios · {desc_transp} · "
        f"{'Z com Carson · C com Método das Imagens' if usar_carson else 'Z e C com Método das Imagens (solo ideal)'}"
    )

    unidade_saida = st.radio(
        "Unidade de exibição das matrizes",
        [OUT_KM, OUT_MI, OUT_TOT],
        key="unidade_saida",
        horizontal=True,
    )

    eh_total = (unidade_saida == OUT_TOT)
    if unidade_saida == OUT_KM:
        fator_saida, fator_p = 1.0, 1.0
        unid_z, unid_z_tex = "Ω/km", r"\Omega/\text{km}"
        unid_c, unid_c_tex = "nF/km", r"\text{nF/km}"
        unid_p, unid_p_tex = "km/μF", r"\text{km}/\mu\text{F}"
        escala_c, escala_p, tag_out = 1e9, 1e-6, "km"
    elif unidade_saida == OUT_MI:
        fator_saida, fator_p = MI_PARA_KM, 1.0 / MI_PARA_KM
        unid_z, unid_z_tex = "Ω/mi", r"\Omega/\text{mi}"
        unid_c, unid_c_tex = "nF/mi", r"\text{nF/mi}"
        unid_p, unid_p_tex = "mi/μF", r"\text{mi}/\mu\text{F}"
        escala_c, escala_p, tag_out = 1e9, 1e-6, "mi"
    else:
        fator_saida, fator_p = comp_km, 1.0 / comp_km
        unid_z, unid_z_tex = "Ω", r"\Omega"
        unid_c, unid_c_tex = "μF", r"\mu\text{F}"
        unid_p, unid_p_tex = "1/μF", r"\mu\text{F}^{-1}"
        escala_c, escala_p, tag_out = 1e6, 1e-6, "total"

    Z_prim_out = Z_prim * fator_saida
    Z_kron_out = Z_kron * fator_saida
    P_prim_out = P_prim * fator_p
    P_kron_out = P_kron * fator_p
    Z_abc_out = Z_abc * fator_saida
    Z_012_out = Z_012 * fator_saida
    C_abc_out = C_abc * fator_saida
    C_012_out = C_012 * fator_saida

    ROT_ABC = ["a", "b", "c"]
    ROT_012 = ["0", "1", "2"]
    ROT_PRIM = rotulos_cabos(cabos_totais_si)

    if exibir_interm:
        nomes_abas = ["1. Primitiva & Kron", "2. Fase [abc]", "3. Sequência [012]"]
    else:
        nomes_abas = ["1. Fase [abc]", "2. Sequência [012]"]
    abas = dict(zip(nomes_abas, st.tabs(nomes_abas)))

    # -------------------------------------------------------------------------
    # ABA 1: PRIMITIVA & KRON (IMPEDÂNCIA + POTENCIAIS DE MAXWELL / IMAGENS)
    # -------------------------------------------------------------------------
    if exibir_interm:
        with abas["1. Primitiva & Kron"]:
            n_prim = Z_prim_out.shape[0]
            if n_pr_ef == 0:
                sub_prim = f"Matriz primitiva ({n_prim}×{n_prim} — sem cabo para-raios)"
            elif n_pr_ef == 1:
                sub_prim = f"Matriz primitiva ({n_prim}×{n_prim} — antes de eliminar o cabo para-raios)"
            else:
                sub_prim = f"Matriz primitiva ({n_prim}×{n_prim} — antes de eliminar os {n_pr_ef} cabos para-raios)"

            with st.container(border=True):
                st.markdown(f"<div class='titulo-long'>Impedância longitudinal ({unid_z})</div>", unsafe_allow_html=True)
                st.caption(sub_prim)
                st.latex(rf"[Z_{{\text{{prim}}}}] = {para_latex(Z_prim_out, cor_diagonal=COR_LONG)}")
                if n_pr_ef > 0:
                    st.caption("Após Redução de Kron (3×3):")
                    st.latex(rf"[Z_{{\text{{kron}}}}] = {para_latex(Z_kron_out, cor_diagonal=COR_LONG)}")

            with st.container(border=True):
                st.markdown(f"<div class='titulo-transv'>Potencial de Maxwell — Método das Imagens ({unid_p})</div>", unsafe_allow_html=True)
                st.caption(sub_prim)
                st.latex(rf"[P_{{\text{{prim}}}}] = {para_latex(P_prim_out, escala=escala_p, complexo=False, cor_diagonal=COR_TRANSV)}")
                if n_pr_ef > 0:
                    st.caption("Após Redução de Kron (3×3):")
                    st.latex(rf"[P_{{\text{{kron}}}}] = {para_latex(P_kron_out, escala=escala_p, complexo=False, cor_diagonal=COR_TRANSV)}")

            with st.expander("Ver fórmulas (Método das Imagens, Carson e Redução de Kron)"):
                st.latex(r"P_{ii} = \frac{1}{2\pi\varepsilon_0}\ln\!\left(\frac{2y_i}{r_i}\right), \qquad "
                         r"P_{ij} = \frac{1}{2\pi\varepsilon_0}\ln\!\left(\frac{D'_{ij}}{d_{ij}}\right)")
                st.latex(r"[M_{\text{kron}}] = [M_{aa}] - [M_{ag}]\,[M_{gg}]^{-1}\,[M_{ga}]")
                st.caption(
                    "Condutores-imagem espelhados em y' = -y (solo em potencial nulo; "
                    "para capacitância, o solo atua como superfície equipotencial mesmo quando Carson está ativo)."
                )

    # -------------------------------------------------------------------------
    # ABA: COORDENADAS DE FASE [abc]
    # -------------------------------------------------------------------------
    aba_fase = "2. Fase [abc]" if exibir_interm else "1. Fase [abc]"
    with abas[aba_fase]:
        with st.container(border=True):
            st.markdown(f"<div class='titulo-long'>Impedância longitudinal ({unid_z})</div>", unsafe_allow_html=True)
            st.latex(rf"[Z_{{abc}}] = {para_latex(Z_abc_out, cor_diagonal=COR_LONG)}")
            if Z_trechos:
                with st.expander("Impedância por trecho de transposição (s₁, s₂, s₃)"):
                    st.latex(r"[Z_{abc,\text{total}}] = [Z_{123}] + [Z_{231}] + [Z_{312}]")
                    for rot_s, idx_s, pos_s, comp_k_exib, w_k, Z_k_ohm in Z_trechos:
                        st.markdown(f"**Trecho {rot_s} = {comp_k_exib:.2f} {unid_comp}** ({w_k * 100:.1f}% · {pos_s}):")
                        st.latex(rf"[Z_{{{idx_s}}}] = {para_latex(Z_k_ohm, cor_diagonal=COR_LONG)} \ \Omega")

        with st.container(border=True):
            st.markdown(f"<div class='titulo-transv'>Capacitância transversal ({unid_c})</div>", unsafe_allow_html=True)
            st.latex(rf"[C_{{abc}}] = {para_latex(C_abc_out, escala=escala_c, complexo=False, cor_diagonal=COR_TRANSV)}")

            c_ag = float(np.real(np.sum(C_abc_out[0, :]))) * escala_c
            c_bg = float(np.real(np.sum(C_abc_out[1, :]))) * escala_c
            c_cg = float(np.real(np.sum(C_abc_out[2, :]))) * escala_c
            c_g0 = (c_ag + c_bg + c_cg) / 3.0
            c_ab_m = float(-np.real(C_abc_out[0, 1])) * escala_c
            c_bc_m = float(-np.real(C_abc_out[1, 2])) * escala_c
            c_ac_m = float(-np.real(C_abc_out[0, 2])) * escala_c
            c_m0 = (c_ab_m + c_bc_m + c_ac_m) / 3.0
            u = unid_c_tex

            if modo_transp == TRANSP_NAO:
                linhas_cap = [
                    "**Capacitâncias equivalentes (Anderson — sem transposição):**",
                    rf"- **Para a terra por fase:** $c_{{ag}} = {c_ag:.4f}$, $c_{{bg}} = {c_bg:.4f}$, $c_{{cg}} = {c_cg:.4f}\ {u}$",
                    rf"- **Mútuas entre fases:** $c_{{ab}} = c_{{bc}} = {c_ab_m:.4f}$, $c_{{ac}} = {c_ac_m:.4f}\ {u}$",
                    rf"- **Médias equivalentes (linha transposta):** $c_{{g0}} = {c_g0:.4f}\ {u}$ · $c_{{M0}} = {c_m0:.4f}\ {u}$",
                ]
            else:
                linhas_cap = [
                    "**Capacitâncias equivalentes (Anderson):**",
                    rf"- **Para a terra:** $c_g = {c_g0:.4f}\ {u}$",
                    rf"- **Mútua entre fases:** $c_m = {c_m0:.4f}\ {u}$",
                ]
            st.markdown("\n".join(linhas_cap))

            if eh_total:
                st.markdown("---")
                st.markdown("<div class='titulo-transv'>Admitância transversal total (S)</div>", unsafe_allow_html=True)
                st.latex(rf"[Y_{{abc,\text{{total}}}}] = {para_latex(Y_abc_tot, complexo=True, cor_diagonal=COR_TRANSV, cientifico=True)} \ \text{{S}}")

        with st.expander("Ver fórmulas (Transposição e capacitâncias equivalentes)"):
            st.latex(r"[M_{abc}] = w_1 [M_1] + w_2 [M_2] + w_3 [M_3]")
            st.latex(r"[C_{abc}] = [P_{abc}]^{-1}, \qquad [P_{abc}] = w_1 [P_1] + w_2 [P_2] + w_3 [P_3]")
            st.latex(r"c_{ig} = \sum_{j=a,b,c} C_{ij}, \qquad c_{ij} = -C_{ij} \ (i \neq j)")

    # -------------------------------------------------------------------------
    # ABA: COMPONENTES DE SEQUÊNCIA [012]
    # -------------------------------------------------------------------------
    aba_seq = "3. Sequência [012]" if exibir_interm else "2. Sequência [012]"
    with abas[aba_seq]:
        if acoplado:
            st.caption(
                "Nota: como a linha não está idealmente transposta, permanecem termos de acoplamento "
                "fora da diagonal nas matrizes [Z₀₁₂] e [C₀₁₂]."
            )

        with st.container(border=True):
            st.markdown(f"<div class='titulo-long'>Impedância de sequência ({unid_z})</div>", unsafe_allow_html=True)
            st.latex(rf"[Z_{{012}}] = {para_latex(Z_012_out, cor_diagonal=COR_LONG)}")

        with st.container(border=True):
            st.markdown(f"<div class='titulo-transv'>Capacitância de sequência ({unid_c})</div>", unsafe_allow_html=True)
            st.latex(rf"[C_{{012}}] = {para_latex(C_012_out, escala=escala_c, complexo=acoplado, cor_diagonal=COR_TRANSV)}")

            if eh_total:
                st.markdown("---")
                st.markdown("<div class='titulo-transv'>Admitância de sequência total (S)</div>", unsafe_allow_html=True)
                st.latex(rf"[Y_{{012,\text{{total}}}}] = {para_latex(Y_012_tot, complexo=True, cor_diagonal=COR_TRANSV, cientifico=True)} \ \text{{S}}")

        with st.expander("Ver fórmulas (Transformação de Fortescue)"):
            st.latex(r"[M_{012}] = [T]^{-1}\,[M_{abc}]\,[T], \quad a = 1\angle 120^\circ, \quad "
                     r"[T] = \begin{bmatrix} 1 & 1 & 1 \\ 1 & a^2 & a \\ 1 & a & a^2 \end{bmatrix}")

    # -------------------------------------------------------------------------
    # EXPORTAÇÃO UNIFICADA EM CSV
    # -------------------------------------------------------------------------
    opcoes_export: dict[str, tuple[np.ndarray, list[str], bool, bool, str]] = {
        f"Z_abc ({unid_z})": (Z_abc_out, ROT_ABC, True, False, f"Z_abc_{tag_out}.csv"),
        f"C_abc ({unid_c})": (C_abc_out * escala_c, ROT_ABC, False, False, f"C_abc_{tag_out}.csv"),
        f"Z_012 ({unid_z})": (Z_012_out, ROT_012, True, False, f"Z_012_{tag_out}.csv"),
        f"C_012 ({unid_c})": (C_012_out * escala_c, ROT_012, acoplado, False, f"C_012_{tag_out}.csv"),
        f"Z_prim ({unid_z})": (Z_prim_out, ROT_PRIM, True, False, f"Z_primitiva_{tag_out}.csv"),
        f"P_prim ({unid_p})": (P_prim_out * escala_p, ROT_PRIM, False, False, f"P_primitiva_{tag_out}.csv"),
    }
    if n_pr_ef > 0:
        opcoes_export[f"Z_kron ({unid_z})"] = (Z_kron_out, ROT_ABC, True, False, f"Z_kron_{tag_out}.csv")
        opcoes_export[f"P_kron ({unid_p})"] = (P_kron_out * escala_p, ROT_ABC, False, False, f"P_kron_{tag_out}.csv")
    if eh_total:
        opcoes_export["Y_abc_total (S)"] = (Y_abc_tot, ROT_ABC, True, True, "Y_abc_total.csv")
        opcoes_export["Y_012_total (S)"] = (Y_012_tot, ROT_012, True, True, "Y_012_total.csv")

    with st.expander("📥 Visualizar tabela e exportar CSV"):
        escolha_exp = st.selectbox("Selecione a matriz", list(opcoes_export), key="sel_export_mat")
        mat_sel, rot_sel, comp_sel, cien_sel, arq_sel = opcoes_export[escolha_exp]
        df_exp = matriz_para_df(mat_sel, rot_sel, complexo=comp_sel, cientifico=cien_sel)
        st.dataframe(df_exp, width="stretch")
        st.download_button(
            f"⬇️ Baixar {arq_sel}",
            df_exp.to_csv().encode("utf-8"),
            file_name=arq_sel,
            mime="text/csv",
            key=f"dl_unificado_{arq_sel}",
        )


if __name__ == "__main__":
    main()