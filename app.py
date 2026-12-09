import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# =============================================================================
# ETAPA 0: CONFIGURAÇÃO DA INTERFACE WEB (STREAMLIT)
# =============================================================================
st.set_page_config(
    page_title="Simulador Didático de Linhas de Transmissão",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Cálculo Matricial de Parâmetros de Linhas de Transmissão")
st.markdown(
    "Desenvolvido para o Seminário de Transmissão — **Método das Imagens**, **Carson**, **Redução de Kron**, **Transposição** e **Componentes de Sequência**."
)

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
                # 1) Impedância própria (Carson vs. Solo Ideal)
                if usar_carson:
                    R_ii = r_ca_m[i] + rd
                    X_ii = (w * mu0 / (2 * np.pi)) * np.log(De / rmg[i])
                else:
                    R_ii = r_ca_m[i]
                    X_ii = (w * mu0 / (2 * np.pi)) * np.log((2 * y[i]) / rmg[i])
                Z_prim[i, i] = (R_ii + 1j * X_ii) * 1000.0  # Converte para Ohm/km

                # 2) Coeficiente de potencial próprio de Maxwell (distância até imagem = 2*y)
                P_prim[i, i] = ((1 / (2 * np.pi * eps0)) * np.log((2 * y[i]) / raio[i])) / 1000.0
            else:
                # --- ELEMENTOS MÚTUOS (Fora da diagonal) ---
                d_ij = np.hypot(x[i] - x[j], y[i] - y[j])       # Distância real entre cabos
                D_ij_img = np.hypot(x[i] - x[j], y[i] + y[j])   # Distância até o cabo-imagem

                # 1) Impedância mútua
                if usar_carson:
                    R_ij = rd
                    X_ij = (w * mu0 / (2 * np.pi)) * np.log(De / d_ij)
                else:
                    R_ij = 0.0
                    X_ij = (w * mu0 / (2 * np.pi)) * np.log(D_ij_img / d_ij)
                Z_prim[i, j] = (R_ij + 1j * X_ij) * 1000.0  # Ohm/km

                # 2) Coeficiente de potencial mútuo de Maxwell
                P_prim[i, j] = ((1 / (2 * np.pi * eps0)) * np.log(D_ij_img / d_ij)) / 1000.0

    return Z_prim, P_prim


def aplicar_reducao_kron(M_prim: np.ndarray, n_fases: int = 3) -> np.ndarray:
    """
    PASSO 2: Redução de Kron.
    Particiona a matriz [M_aa, M_ag; M_ga, M_gg] e elimina os cabos para-raios
    impondo V_pr = 0 (aterrados nas torres): M_abc = M_aa - M_ag * inv(M_gg) * M_ga.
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
    PASSO 3: Transposição Ideal.
    Permuta ciclicamente as posições das 3 fases ao longo de 3 trechos iguais
    da linha e calcula a média matricial: M_transp = (M1 + M2 + M3) / 3.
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
    PASSO 4: Componentes Simétricas (Transformação de Fortescue).
    Converte grandezas de fase (a, b, c) para sequência (0, 1, 2):
    M_012 = inv(T) * M_abc * T, com operador a = 1∠120°.
    """
    a = np.exp(1j * 2 * np.pi / 3)
    T = np.array([
        [1, 1, 1],
        [1, a**2, a],
        [1, a, a**2],
    ], dtype=complex)
    return np.linalg.inv(T) @ M_abc @ T


# =============================================================================
# ETAPA 2: FORMATAÇÃO VISUAL (LATEX E GRÁFICO DA TORRE)
# =============================================================================

def para_latex(mat: np.ndarray, escala: float = 1.0, complexo: bool = True) -> str:
    """Formata matriz NumPy em código LaTeX bmatrix para exibição limpa."""
    M = mat * escala
    linhas = []
    for linha in M:
        cols = []
        for val in linha:
            if not complexo:
                cols.append(f"{np.real(val):.4f}")
            else:
                re, im = np.real(val), np.imag(val)
                sinal = "+" if im >= 0 else "-"
                cols.append(f"{re:.4f} {sinal} j{abs(im):.4f}")
        linhas.append(" & ".join(cols))
    return r"\begin{bmatrix} " + r" \\ ".join(linhas) + r" \end{bmatrix}"


def desenhar_torre(df_fases: pd.DataFrame, df_pr: pd.DataFrame, usar_pr: bool, ver_imagens: bool):
    """Desenha a seção transversal da torre e os condutores-imagem no solo."""
    fig = go.Figure()
    x_lim = max(df_fases["X (m)"].abs().max(), 8.0) * 1.5
    y_max = max(df_fases["Y (m)"].max(), df_pr["Y (m)"].max() if (usar_pr and len(df_pr) > 0) else 0)

    # Plano do solo (y = 0)
    fig.add_hline(y=0, line_width=2.5, line_color="#6E472B", annotation_text="Solo (y = 0 m)")

    # Fases reais
    fig.add_trace(go.Scatter(
        x=df_fases["X (m)"], y=df_fases["Y (m)"],
        mode="markers+text", text=df_fases["Fase"], textposition="top center",
        marker=dict(size=14, color="#1C83E1"), name="Fases (a, b, c)"
    ))

    # Para-raios reais
    if usar_pr and len(df_pr) > 0:
        fig.add_trace(go.Scatter(
            x=df_pr["X (m)"], y=df_pr["Y (m)"],
            mode="markers+text", text=df_pr["ID"], textposition="top center",
            marker=dict(size=12, symbol="triangle-up", color="#E63946"), name="Para-raios"
        ))

    # Condutores-imagem (espelhados em y -> -y)
    if ver_imagens:
        fig.add_trace(go.Scatter(
            x=df_fases["X (m)"], y=-df_fases["Y (m)"],
            mode="markers+text", text=[f"{f}'" for f in df_fases["Fase"]], textposition="bottom center",
            marker=dict(size=12, color="rgba(28, 131, 225, 0.3)", line=dict(width=2, color="#1C83E1")),
            name="Imagens (-y)"
        ))

    fig.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(title="X (m)", range=[-x_lim, x_lim]),
        yaxis=dict(title="Altura Y (m)", range=[-y_max * 1.2 if ver_imagens else -2, y_max * 1.25]),
    )
    return fig


# =============================================================================
# ETAPA 3: ENTRADA DE DADOS (BARRA LATERAL E TABELAS)
# =============================================================================
with st.sidebar:
    st.header("⚙️ Configurações")
    freq = st.number_input("Frequência f (Hz)", value=60.0, step=1.0)
    rho = st.number_input("Resistividade do Solo ρ (Ω·m)", value=100.0, step=10.0)
    comp_km = st.number_input("Comprimento da Linha (km)", value=64.3736, step=5.0)

    st.divider()
    usar_pr = st.checkbox("Incluir Cabo Para-raios (Kron)", value=True)
    transposta = st.checkbox("Linha Transposta", value=True)
    usar_carson = st.checkbox("Correção de Carson (Solo)", value=True)
    ver_imagens = st.checkbox("Mostrar Imagens no Gráfico", value=True)

col1, col2 = st.columns([1.1, 1.1])

with col1:
    st.subheader("1️⃣ Dados Geométricos e Elétricos")
    df_fases = st.data_editor(
        pd.DataFrame({
            "Fase": ["A", "B", "C"],
            "X (m)": [-3.048, 0.0, 3.048],
            "Y (m)": [12.192, 12.192, 12.192],
            "Raio (m)": [0.0065, 0.0065, 0.0065],
            "RMG (m)": [0.005084, 0.005084, 0.005084],
            "R_ca (Ω/km)": [0.172742, 0.172742, 0.172742],
        }),
        hide_index=True, use_container_width=True
    )

    if usar_pr:
        df_pr = st.data_editor(
            pd.DataFrame({
                "ID": ["PR1"],
                "X (m)": [0.0],
                "Y (m)": [16.764],
                "Raio (m)": [0.0004],
                "RMG (m)": [0.000305],
                "R_ca (Ω/km)": [2.485491],
            }),
            num_rows="dynamic", hide_index=True, use_container_width=True
        )
    else:
        df_pr = pd.DataFrame(columns=["ID", "X (m)", "Y (m)", "Raio (m)", "RMG (m)", "R_ca (Ω/km)"])

with col2:
    st.subheader("2️⃣ Geometria da Torre e Imagens")
    st.plotly_chart(desenhar_torre(df_fases, df_pr, usar_pr, ver_imagens), use_container_width=True)

# =============================================================================
# ETAPA 4: EXECUÇÃO DO PIPELINE E EXIBIÇÃO DIDÁTICA POR ETAPAS
# =============================================================================
st.divider()

# Junta fases e para-raios em uma única tabela para montar as matrizes primitivas
cabos_totais = pd.concat([df_fases, df_pr], ignore_index=True) if (usar_pr and len(df_pr) > 0) else df_fases

# 1. Matrizes Primitivas (n x n)
Z_prim, P_prim = montar_matrizes_primitivas(cabos_totais, freq, rho, usar_carson)

# 2. Redução de Kron (3 x 3)
Z_kron = aplicar_reducao_kron(Z_prim, n_fases=3)
P_kron = aplicar_reducao_kron(P_prim, n_fases=3)
C_kron = np.linalg.inv(P_kron)  # Capacitância C = inv(P) (F/km)

# 3. Transposição (se marcada)
Z_abc = aplicar_transposicao(Z_kron) if transposta else Z_kron
C_abc = aplicar_transposicao(C_kron) if transposta else C_kron

# 4. Componentes de Sequência (Fortescue)
w = 2 * np.pi * freq
Z_012 = transformar_fortescue(Z_abc)
Y_abc = 1j * w * C_abc
Y_012 = transformar_fortescue(Y_abc)
C_012 = np.imag(Y_012) / w

# Cartões de Resumo
c1, c2, c3, c4 = st.columns(4)
c1.metric("Z₁ (Seq. Positiva)", f"{Z_012[1,1].real:.4f} + j{Z_012[1,1].imag:.4f} Ω/km")
c2.metric("Z₀ (Seq. Zero)", f"{Z_012[0,0].real:.4f} + j{Z_012[0,0].imag:.4f} Ω/km")
c3.metric("C₁ (Seq. Positiva)", f"{np.real(C_012[1,1])*1e9:.3f} nF/km")
c4.metric("C₀ (Seq. Zero)", f"{np.real(C_012[0,0])*1e9:.3f} nF/km")

# Abas mostrando a evolução matemática passo a passo para a banca
aba1, aba2, aba3 = st.tabs([
    "Passo 1 e 2: Primitiva → Redução de Kron",
    "Passo 3 e 4: Fase [abc] → Sequência [012]",
    "Valores Totais da Linha (L km)"
])

with aba1:
    st.markdown(f"**Matriz Primitiva $[Z_{{\\text{{prim}}}}]$ ({Z_prim.shape[0]}×{Z_prim.shape[0]})** — Antes de eliminar o para-raio:")
    st.latex(rf"[Z_{{\text{{prim}}}}] = {para_latex(Z_prim)}")
    st.markdown("**Após Redução de Kron $[Z_{\\text{kron}}]$ (3×3):**")
    st.latex(rf"[Z_{{\text{{kron}}}}] = {para_latex(Z_kron)}")

with aba2:
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Impedância Longitudinal ($\Omega/\text{km}$)")
        st.latex(rf"[Z_{{abc}}] = {para_latex(Z_abc)}")
        st.latex(rf"[Z_{{012}}] = {para_latex(Z_012)}")
    with col_b:
        st.markdown("#### Capacitância Transversal ($\text{nF/km}$)")
        st.latex(rf"[C_{{abc}}] = {para_latex(C_abc, escala=1e9, complexo=False)}")
        st.latex(rf"[C_{{012}}] = {para_latex(C_012, escala=1e9, complexo=False)}")

with aba3:
    st.markdown(f"Resultados multiplicados pelo comprimento total **$L = {comp_km:.2f}\\text{{ km}}$**:")
    st.latex(rf"[Z_{{abc,\text{{total}}}}] = {para_latex(Z_abc * comp_km)} \ \Omega")
    st.latex(rf"[Z_{{012,\text{{total}}}}] = {para_latex(Z_012 * comp_km)} \ \Omega")
