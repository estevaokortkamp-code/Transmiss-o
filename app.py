import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# =============================================================================
# ETAPA 0: CONFIGURAÇÃO DA INTERFACE WEB (STREAMLIT)
# =============================================================================
st.set_page_config(
    page_title="Simulador de Linhas de Transmissão",
    page_icon="⚡",
    layout="wide",
)

st.title("Cálculo Matricial de Parâmetros de Linhas de Transmissão")
st.markdown(
    "**Método das Imagens**, **Carson**, **Redução de Kron**, **Transposição** e **Componentes de Sequência**."
)

COR_FASES = {0: "#D62828", 1: "#F4A300", 2: "#1C83E1"}  # A, B, C
COR_PR = "#4A4A4A"
COR_SOLO = "#6E472B"
COR_DESTAQUE = "#1C83E1"

# =============================================================================
# ETAPA 1: FUNÇÕES DO MOTOR MATEMÁTICO (PASSO A PASSO DA TEORIA)
# =============================================================================

def montar_matrizes_primitivas(cabos: pd.DataFrame, f: float, rho: float, usar_carson: bool):
    """
    PASSO 1: Monta as matrizes primitivas (n x n), incluindo fases + para-raios.
    - Impedância Série Z_prim (Ohm/km): Método de Carson ou Imagens.
    - Potencial de Maxwell P_prim (km/F): Método das Imagens Eletrostáticas.
    """
    n = len(cabos)
    w = 2 * np.pi * f
    mu0 = 4e-7 * np.pi          # Permeabilidade magnética do vácuo (H/m)
    eps0 = 8.854e-12            # Permissividade elétrica do vácuo (F/m)

    # Constantes de retorno pelo solo (Equações de Carson / Anderson)
    De = 659.0 * np.sqrt(rho / f)   # Profundidade equivalente de retorno (m)
    rd = 9.869e-7 * f               # Resistência de retorno pelo solo (Ohm/m)

    x = cabos["X (m)"].to_numpy(dtype=float)
    y = cabos["Y (m)"].to_numpy(dtype=float)
    raio = cabos["Raio (m)"].to_numpy(dtype=float)
    rmg = cabos["RMG (m)"].to_numpy(dtype=float)
    r_ca_m = cabos["R_ca (Ω/km)"].to_numpy(dtype=float) / 1000.0  # Ohm/m

    Z_prim = np.zeros((n, n), dtype=complex)
    P_prim = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(n):
            if i == j:
                # --- ELEMENTOS PRÓPRIOS (Diagonal) ---
                if usar_carson:
                    R_ii = r_ca_m[i] + rd
                    X_ii = (w * mu0 / (2 * np.pi)) * np.log(De / rmg[i])
                else:
                    R_ii = r_ca_m[i]
                    X_ii = (w * mu0 / (2 * np.pi)) * np.log((2 * y[i]) / rmg[i])
                Z_prim[i, i] = (R_ii + 1j * X_ii) * 1000.0  # Ohm/km

                P_prim[i, i] = ((1 / (2 * np.pi * eps0)) * np.log((2 * y[i]) / raio[i])) / 1000.0
            else:
                # --- ELEMENTOS MÚTUOS (Fora da diagonal) ---
                d_ij = np.hypot(x[i] - x[j], y[i] - y[j])       # Distância real entre cabos
                D_ij_img = np.hypot(x[i] - x[j], y[i] + y[j])   # Distância até o cabo-imagem

                if usar_carson:
                    R_ij = rd
                    X_ij = (w * mu0 / (2 * np.pi)) * np.log(De / d_ij)
                else:
                    R_ij = 0.0
                    X_ij = (w * mu0 / (2 * np.pi)) * np.log(D_ij_img / d_ij)
                Z_prim[i, j] = (R_ij + 1j * X_ij) * 1000.0  # Ohm/km

                P_prim[i, j] = ((1 / (2 * np.pi * eps0)) * np.log(D_ij_img / d_ij)) / 1000.0

    return Z_prim, P_prim


def aplicar_reducao_kron(M_prim: np.ndarray, n_fases: int = 3) -> np.ndarray:
    """
    PASSO 2: Redução de Kron.
    M_abc = M_aa - M_ag * inv(M_gg) * M_ga (para-raios aterrados, V_pr = 0).
    """
    if M_prim.shape[0] <= n_fases:
        return M_prim

    M_aa = M_prim[:n_fases, :n_fases]
    M_ag = M_prim[:n_fases, n_fases:]
    M_ga = M_prim[n_fases:, :n_fases]
    M_gg = M_prim[n_fases:, n_fases:]

    return M_aa - M_ag @ np.linalg.inv(M_gg) @ M_ga


def aplicar_transposicao(M_abc: np.ndarray) -> np.ndarray:
    """
    PASSO 3: Transposição Ideal (média das 3 permutações cíclicas).
    """
    M1 = M_abc
    M2 = np.array([
        [M_abc[1, 1], M_abc[1, 2], M_abc[1, 0]],
        [M_abc[2, 1], M_abc[2, 2], M_abc[2, 0]],
        [M_abc[0, 1], M_abc[0, 2], M_abc[0, 0]],
    ])
    M3 = np.array([
        [M_abc[2, 2], M_abc[2, 0], M_abc[2, 1]],
        [M_abc[0, 2], M_abc[0, 0], M_abc[0, 1]],
        [M_abc[1, 2], M_abc[1, 0], M_abc[1, 1]],
    ])
    return (M1 + M2 + M3) / 3.0


def transformar_fortescue(M_abc: np.ndarray) -> np.ndarray:
    """
    PASSO 4: Componentes Simétricas: M_012 = inv(T) * M_abc * T, a = 1∠120°.
    """
    a = np.exp(1j * 2 * np.pi / 3)
    T = np.array([
        [1, 1, 1],
        [1, a**2, a],
        [1, a, a**2],
    ], dtype=complex)
    return np.linalg.inv(T) @ M_abc @ T


# =============================================================================
# ETAPA 2: FORMATAÇÃO VISUAL (LATEX, TABELAS, CARTÕES E GRÁFICO DA TORRE)
# =============================================================================

def para_latex(mat: np.ndarray, escala: float = 1.0, complexo: bool = True,
               destacar_diagonal: bool = True) -> str:
    """Formata matriz NumPy em bmatrix LaTeX, com a diagonal (termos próprios) em destaque."""
    M = mat * escala
    linhas = []
    for i, linha in enumerate(M):
        cols = []
        for j, val in enumerate(linha):
            if not complexo:
                txt = f"{np.real(val):.4f}"
            else:
                re, im = np.real(val), np.imag(val)
                sinal = "+" if im >= 0 else "-"
                txt = f"{re:.4f} {sinal} j{abs(im):.4f}"
            if destacar_diagonal and i == j:
                txt = rf"\textcolor{{{COR_DESTAQUE}}}{{\mathbf{{{txt}}}}}"
            cols.append(txt)
        linhas.append(" & ".join(cols))
    return r"\begin{bmatrix} " + r" \\ ".join(linhas) + r" \end{bmatrix}"


def matriz_para_df(M: np.ndarray, rotulos: list[str], complexo: bool = True) -> pd.DataFrame:
    """Converte matriz em DataFrame legível (para exibição tabular e CSV)."""
    def fmt(v):
        if not complexo:
            return f"{np.real(v):.4f}"
        return f"{v.real:.4f} {'+' if v.imag >= 0 else '-'} j{abs(v.imag):.4f}"
    dados = [[fmt(v) for v in linha] for linha in M]
    return pd.DataFrame(dados, index=rotulos, columns=rotulos)


def mostrar_tabular(titulo: str, M: np.ndarray, rotulos: list[str], arquivo: str,
                    complexo: bool = True, chave: str = ""):
    """Expander com a matriz em formato tabular + botão de download CSV."""
    with st.expander(f"Ver {titulo} em formato tabular"):
        df = matriz_para_df(M, rotulos, complexo)
        st.dataframe(df, use_container_width=True)
        st.download_button(
            "⬇️ Baixar CSV",
            df.to_csv().encode("utf-8"),
            file_name=arquivo,
            mime="text/csv",
            key=f"dl_{chave or arquivo}",
        )


def cartao_impedancia(coluna, titulo: str, z: complex, unidade: str = "Ω/km"):
    """Cartão de impedância sem truncar: valor em R + jX e módulo ∠ ângulo abaixo."""
    sinal = "+" if z.imag >= 0 else "-"
    with coluna.container(border=True):
        st.caption(titulo)
        st.markdown(
            f"<div style='font-size:1.35rem; font-weight:600; white-space:nowrap'>"
            f"{z.real:.4f} {sinal} j{abs(z.imag):.4f}</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"|Z| = {abs(z):.4f} ∠ {np.degrees(np.angle(z)):.2f}°  ·  {unidade}")


def cartao_capacitancia(coluna, titulo: str, c_nf: float):
    with coluna.container(border=True):
        st.metric(titulo, f"{c_nf:.4f} nF/km")


def desenhar_torre(df_fases: pd.DataFrame, df_pr: pd.DataFrame, usar_pr: bool, ver_imagens: bool):
    """Seção transversal da torre com escala 1:1, cores por fase e condutores-imagem."""
    fig = go.Figure()
    hover = "<b>%{text}</b><br>x = %{x:.3f} m<br>y = %{y:.3f} m<extra></extra>"

    pr_ok = usar_pr and len(df_pr) > 0
    x_lim = max(df_fases["X (m)"].abs().max() * 2.0, 8.0)
    y_max = max(df_fases["Y (m)"].max(), df_pr["Y (m)"].max() if pr_ok else 0)
    y_min = -y_max * 1.15 if ver_imagens else -2

    # Região do solo sombreada + linha do solo
    fig.add_hrect(y0=y_min, y1=0, fillcolor=COR_SOLO, opacity=0.10, line_width=0)
    fig.add_hline(y=0, line_width=3, line_color=COR_SOLO,
                  annotation_text="Solo (y = 0 m)", annotation_position="top right")

    # Linhas tracejadas fase ↔ imagem
    if ver_imagens:
        for i, row in df_fases.reset_index(drop=True).iterrows():
            fig.add_trace(go.Scatter(
                x=[row["X (m)"], row["X (m)"]], y=[row["Y (m)"], -row["Y (m)"]],
                mode="lines", line=dict(width=1, dash="dot", color=COR_FASES.get(i, "#888")),
                showlegend=False, hoverinfo="skip",
            ))

    # Fases reais e imagens (uma cor por fase)
    for i, row in df_fases.reset_index(drop=True).iterrows():
        cor = COR_FASES.get(i, "#888")
        nome = str(row["Fase"])
        fig.add_trace(go.Scatter(
            x=[row["X (m)"]], y=[row["Y (m)"]], text=[nome],
            mode="markers+text", textposition="top center",
            marker=dict(size=14, color=cor), name=f"Fase {nome}",
            legendgroup=nome, hovertemplate=hover,
        ))
        if ver_imagens:
            fig.add_trace(go.Scatter(
                x=[row["X (m)"]], y=[-row["Y (m)"]], text=[f"{nome}'"],
                mode="markers+text", textposition="bottom center",
                marker=dict(size=12, color="rgba(0,0,0,0)", line=dict(width=2, color=cor)),
                name=f"Imagem {nome}'", legendgroup=nome, hovertemplate=hover,
            ))

    # Para-raios
    if pr_ok:
        fig.add_trace(go.Scatter(
            x=df_pr["X (m)"], y=df_pr["Y (m)"], text=df_pr["ID"],
            mode="markers+text", textposition="top center",
            marker=dict(size=12, symbol="triangle-up", color=COR_PR), name="Para-raios",
            hovertemplate=hover,
        ))

    fig.update_layout(
        height=430,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title="X (m)", range=[-x_lim, x_lim], zeroline=False),
        # Escala 1:1 entre X e Y para não distorcer a geometria da torre
        yaxis=dict(title="Altura Y (m)", range=[y_min, y_max * 1.2],
                   scaleanchor="x", scaleratio=1, zeroline=False),
    )
    return fig


# =============================================================================
# ETAPA 3: ENTRADA DE DADOS (BARRA LATERAL E TABELAS)
# =============================================================================
with st.sidebar:
    st.header("Dados")

    st.subheader("Parâmetros do sistema")
    freq = st.number_input("Frequência f (Hz)", value=60.0, step=1.0, min_value=1.0, format="%.2f")
    rho = st.number_input("Resistividade do Solo ρ (Ω·m)", value=100.0, step=10.0,
                          min_value=0.1, format="%.2f")
    comp_km = st.number_input("Comprimento da Linha (km)", value=64.3736, step=5.0,
                              min_value=0.1, format="%.4f")

    st.divider()

    st.subheader("Opções de cálculo")
    usar_pr = st.checkbox(
        "Incluir Cabo Para-raios (Kron)", value=True,
        help="Inclui o para-raios na matriz primitiva e o elimina por Redução de Kron (aterrado nas torres).",
    )
    transposta = st.checkbox(
        "Linha Transposta", value=True,
        help="Média das 3 permutações cíclicas das fases: equilibra a matriz e zera os acoplamentos entre sequências.",
    )
    usar_carson = st.checkbox(
        "Correção de Carson (Solo)", value=True,
        help="Considera o retorno pelo solo real (profundidade equivalente De). Desmarcado = solo ideal (método das imagens).",
    )
    ver_imagens = st.checkbox(
        "Mostrar Imagens no Gráfico", value=True,
        help="Mostra os condutores-imagem espelhados em relação ao solo.",
    )

COLUNAS_NUM = {
    "X (m)": st.column_config.NumberColumn("X", format="%.3f", width="small"),
    "Y (m)": st.column_config.NumberColumn("Y", format="%.3f", width="small"),
    "Raio (m)": st.column_config.NumberColumn("Raio", format="%.4f", width="small"),
    "RMG (m)": st.column_config.NumberColumn("RMG", format="%.6f", width="small"),
    "R_ca (Ω/km)": st.column_config.NumberColumn("R_ca", format="%.4f", width="small"),
}

col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("Dados Geométricos e Elétricos")
    st.caption("Unidades: X, Y, Raio e RMG em **m** · R_ca em **Ω/km**")
    df_fases = st.data_editor(
        pd.DataFrame({
            "Fase": ["A", "B", "C"],
            "X (m)": [-3.048, 0.0, 3.048],
            "Y (m)": [12.192, 12.192, 12.192],
            "Raio (m)": [0.0065, 0.0065, 0.0065],
            "RMG (m)": [0.005084, 0.005084, 0.005084],
            "R_ca (Ω/km)": [0.172742, 0.172742, 0.172742],
        }),
        hide_index=True, use_container_width=True, num_rows="fixed",
        column_config={"Fase": st.column_config.TextColumn("Fase", disabled=True, width="small"),
                       **COLUNAS_NUM},
        key="ed_fases",
    )

    if usar_pr:
        st.caption("Cabo para-raios")
        df_pr = st.data_editor(
            pd.DataFrame({
                "ID": ["PR1"],
                "X (m)": [0.0],
                "Y (m)": [16.764],
                "Raio (m)": [0.0004],
                "RMG (m)": [0.000305],
                "R_ca (Ω/km)": [2.485491],
            }),
            num_rows="fixed", hide_index=True, use_container_width=True,
            column_config={"ID": st.column_config.TextColumn("ID", disabled=True, width="small"), **COLUNAS_NUM},
            key="ed_pr",
        )
        df_pr = df_pr.dropna(how="all").reset_index(drop=True)  # remove linhas vazias
    else:
        df_pr = pd.DataFrame(columns=["ID", "X (m)", "Y (m)", "Raio (m)", "RMG (m)", "R_ca (Ω/km)"])

# --- Validação das entradas ---
cabos_check = pd.concat([df_fases, df_pr], ignore_index=True) if (usar_pr and len(df_pr) > 0) else df_fases
if cabos_check.drop(columns=["Fase", "ID"], errors="ignore").isna().any().any():
    st.error("Há células vazias nas tabelas de dados. Preencha todos os valores para calcular.")
    st.stop()
if (cabos_check["Y (m)"] <= 0).any():
    st.error("Todos os condutores precisam estar acima do solo (Y > 0).")
    st.stop()
if (cabos_check["Raio (m)"] <= 0).any() or (cabos_check["RMG (m)"] <= 0).any():
    st.error("Raio e RMG devem ser maiores que zero.")
    st.stop()
if (cabos_check["RMG (m)"] > cabos_check["Raio (m)"]).any():
    st.warning("Há condutor com RMG maior que o raio, o que é fisicamente incomum. Confira os dados.")
if (cabos_check["Raio (m)"] >= cabos_check["Y (m)"]).any():
    st.warning("Há condutor com raio maior ou igual à altura. Confira os dados.")

with col2:
    st.subheader("Geometria da Torre e Imagens")
    st.plotly_chart(desenhar_torre(df_fases, df_pr, usar_pr, ver_imagens), use_container_width=True)

# =============================================================================
# ETAPA 4: EXECUÇÃO DO PIPELINE E EXIBIÇÃO DIDÁTICA POR ETAPAS
# =============================================================================
st.divider()

cabos_totais = cabos_check

# 1. Matrizes Primitivas (n x n)
Z_prim, P_prim = montar_matrizes_primitivas(cabos_totais, freq, rho, usar_carson)

# 2. Redução de Kron (3 x 3)
Z_kron = aplicar_reducao_kron(Z_prim, n_fases=3)
P_kron = aplicar_reducao_kron(P_prim, n_fases=3)
C_kron = np.linalg.inv(P_kron)  # F/km

# 3. Transposição (se marcada)
Z_abc = aplicar_transposicao(Z_kron) if transposta else Z_kron
C_abc = aplicar_transposicao(C_kron) if transposta else C_kron

# 4. Componentes de Sequência (Fortescue)
w = 2 * np.pi * freq
Z_012 = transformar_fortescue(Z_abc)
Y_abc = 1j * w * C_abc
Y_012 = transformar_fortescue(Y_abc)
C_012 = np.imag(Y_012) / w

# Cartões de Resumo (sem truncar)
c1, c2, c3, c4 = st.columns(4)
cartao_impedancia(c1, "Z₁ (Seq. Positiva)", Z_012[1, 1])
cartao_impedancia(c2, "Z₀ (Seq. Zero)", Z_012[0, 0])
cartao_capacitancia(c3, "C₁ (Seq. Positiva)", np.real(C_012[1, 1]) * 1e9)
cartao_capacitancia(c4, "C₀ (Seq. Zero)", np.real(C_012[0, 0]) * 1e9)

ROT_ABC = ["a", "b", "c"]
ROT_012 = ["0", "1", "2"]
ROT_PRIM = list(cabos_totais.iloc[:, 0].astype(str))

aba1, aba2, aba3 = st.tabs([
    "🧱 Kron",
    "🔄 Sequência 012",
    "📏 Totais (L km)",
])

with aba1:
    n_prim = Z_prim.shape[0]
    st.markdown(
        rf"**Matriz Primitiva $[Z_{{\text{{prim}}}}]$ ({n_prim}×{n_prim})** — antes de eliminar o para-raio:"
    )
    st.latex(rf"[Z_{{\text{{prim}}}}] = {para_latex(Z_prim)} \ \Omega/\text{{km}}")
    mostrar_tabular("Z primitiva", Z_prim, ROT_PRIM, "Z_primitiva.csv", chave="zprim")

    st.markdown(r"**Após Redução de Kron $[Z_{\text{kron}}]$ (3×3):**")
    st.latex(rf"[Z_{{\text{{kron}}}}] = {para_latex(Z_kron)} \ \Omega/\text{{km}}")
    mostrar_tabular("Z Kron", Z_kron, ROT_ABC, "Z_kron.csv", chave="zkron")

    with st.expander("Ver fórmula"):
        st.latex(r"[Z_{abc}] = [Z_{aa}] - [Z_{ag}]\,[Z_{gg}]^{-1}\,[Z_{ga}]")

with aba2:
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(r"#### Impedância Longitudinal ($\Omega/\text{km}$)")
        st.latex(rf"[Z_{{abc}}] = {para_latex(Z_abc)}")
        st.latex(rf"[Z_{{012}}] = {para_latex(Z_012)}")
        mostrar_tabular("Z abc", Z_abc, ROT_ABC, "Z_abc.csv", chave="zabc")
        mostrar_tabular("Z 012", Z_012, ROT_012, "Z_012.csv", chave="z012")
    with col_b:
        st.markdown(r"#### Capacitância Transversal ($\text{nF/km}$)")
        st.latex(rf"[C_{{abc}}] = {para_latex(C_abc, escala=1e9, complexo=False)}")
        st.latex(rf"[C_{{012}}] = {para_latex(C_012, escala=1e9, complexo=False)}")
        mostrar_tabular("C abc (nF/km)", C_abc * 1e9, ROT_ABC, "C_abc.csv", complexo=False, chave="cabc")
        mostrar_tabular("C 012 (nF/km)", C_012 * 1e9, ROT_012, "C_012.csv", complexo=False, chave="c012")

    with st.expander("Ver fórmula"):
        st.latex(r"[Z_{012}] = [T]^{-1}\,[Z_{abc}]\,[T], \quad a = 1\angle 120^\circ")
        st.latex(r"[T] = \begin{bmatrix} 1 & 1 & 1 \\ 1 & a^2 & a \\ 1 & a & a^2 \end{bmatrix}")

with aba3:
    st.markdown(rf"Resultados multiplicados pelo comprimento total **$L = {comp_km:.2f}\text{{ km}}$**:")
    st.latex(rf"[Z_{{abc,\text{{total}}}}] = {para_latex(Z_abc * comp_km)} \ \Omega")
    st.latex(rf"[Z_{{012,\text{{total}}}}] = {para_latex(Z_012 * comp_km)} \ \Omega")
    mostrar_tabular("Z abc total", Z_abc * comp_km, ROT_ABC, "Z_abc_total.csv", chave="zabct")
    mostrar_tabular("Z 012 total", Z_012 * comp_km, ROT_012, "Z_012_total.csv", chave="z012t")
