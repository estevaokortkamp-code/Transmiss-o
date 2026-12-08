import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from octave_bridge import executar_octave, executar_simulacao_fallback

# -----------------------------------------------------------------------------
# Configuração da Página
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Simulador de Parâmetros de Linhas de Transmissão",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilo CSS fino para cartões e cabeçalhos
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetric"] {
        background-color: rgba(28, 131, 225, 0.08);
        border: 1px solid rgba(28, 131, 225, 0.25);
        padding: 12px 16px;
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Presets de Torres Reais (Exemplos do Paul M. Anderson)
# -----------------------------------------------------------------------------
PRESETS = {
    "Anderson Ex. 4.9 — Linha 40 mi c/ 1 Cabo Para-raios (Kron)": {
        "freq": 60.0,
        "rho": 100.0,
        "comp": round(40 * 1.60934, 4),
        "pr": True,
        "transp": False,
        "carson": True,
        "fases": pd.DataFrame(
            {
                "Fase": ["A", "B", "C"],
                "X (m)": [-3.048, 0.0, 3.048],
                "Y (m)": [12.192, 12.192, 12.192],
                "Raio (m)": [0.0065, 0.0065, 0.0065],
                "RMG (m)": [0.005084, 0.005084, 0.005084],
                "R_ca (Ω/km)": [0.172742, 0.172742, 0.172742],
            }
        ),
        "pararaios": pd.DataFrame(
            {
                "ID": ["PR1"],
                "X (m)": [0.0],
                "Y (m)": [16.764],
                "Raio (m)": [0.0004],
                "RMG (m)": [0.000305],
                "R_ca (Ω/km)": [2.485491],
            }
        ),
    },
    "Anderson Ex. 4.1 — Linha 40 mi Não-Transposta sem Para-raios": {
        "freq": 60.0,
        "rho": 100.0,
        "comp": round(40 * 1.60934, 4),
        "pr": False,
        "transp": False,
        "carson": True,
        "fases": pd.DataFrame(
            {
                "Fase": ["A", "B", "C"],
                "X (m)": [-3.048, 0.0, 3.048],
                "Y (m)": [12.192, 12.192, 12.192],
                "Raio (m)": [0.0065, 0.0065, 0.0065],
                "RMG (m)": [0.005084, 0.005084, 0.005084],
                "R_ca (Ω/km)": [0.172742, 0.172742, 0.172742],
            }
        ),
        "pararaios": pd.DataFrame(
            columns=["ID", "X (m)", "Y (m)", "Raio (m)", "RMG (m)", "R_ca (Ω/km)"]
        ),
    },
    "Anderson Ex. 4.2 — Linha 39.9 mi Idealmente Transposta": {
        "freq": 60.0,
        "rho": 100.0,
        "comp": round(39.9 * 1.60934, 4),
        "pr": False,
        "transp": True,
        "carson": True,
        "fases": pd.DataFrame(
            {
                "Fase": ["A", "B", "C"],
                "X (m)": [-3.048, 0.0, 3.048],
                "Y (m)": [12.192, 12.192, 12.192],
                "Raio (m)": [0.0065, 0.0065, 0.0065],
                "RMG (m)": [0.005084, 0.005084, 0.005084],
                "R_ca (Ω/km)": [0.172742, 0.172742, 0.172742],
            }
        ),
        "pararaios": pd.DataFrame(
            columns=["ID", "X (m)", "Y (m)", "Raio (m)", "RMG (m)", "R_ca (Ω/km)"]
        ),
    },
    "Anderson Ex. 5.2 — Capacitância pelo Método das Imagens": {
        "freq": 60.0,
        "rho": 100.0,
        "comp": 1.60934,
        "pr": False,
        "transp": False,
        "carson": False,
        "fases": pd.DataFrame(
            {
                "Fase": ["A", "B", "C"],
                "X (m)": [-4.2672, 0.0, 4.2672],
                "Y (m)": [12.192, 12.192, 12.192],
                "Raio (m)": [0.010881, 0.010881, 0.010881],
                "RMG (m)": [0.0085, 0.0085, 0.0085],
                "R_ca (Ω/km)": [0.10, 0.10, 0.10],
            }
        ),
        "pararaios": pd.DataFrame(
            columns=["ID", "X (m)", "Y (m)", "Raio (m)", "RMG (m)", "R_ca (Ω/km)"]
        ),
    },
}


# -----------------------------------------------------------------------------
# Funções Auxiliares de Formatação LaTeX e Gráfico
# -----------------------------------------------------------------------------
def matriz_complexa_para_latex(mat: np.ndarray, escala: float = 1.0, decimais: int = 4) -> str:
    """Converte uma matriz numpy complexa em string LaTeX bmatrix."""
    M = mat * escala
    linhas = []
    for row in M:
        itens = []
        for val in row:
            re = np.real(val)
            im = np.imag(val)
            if abs(im) < 1e-12:
                itens.append(f"{re:.{decimais}f}")
            else:
                sinal = "+" if im >= 0 else "-"
                itens.append(f"{re:.{decimais}f} {sinal} j{abs(im):.{decimais}f}")
        linhas.append(" & ".join(itens))
    corpo = r" \\ ".join(linhas)
    return rf"\begin{{bmatrix}} {corpo} \end{{bmatrix}}"


def matriz_real_para_latex(mat: np.ndarray, escala: float = 1.0, decimais: int = 4) -> str:
    """Converte uma matriz numpy real em string LaTeX bmatrix."""
    M = np.real(mat) * escala
    linhas = [" & ".join(f"{val:.{decimais}f}" for val in row) for row in M]
    corpo = r" \\ ".join(linhas)
    return rf"\begin{{bmatrix}} {corpo} \end{{bmatrix}}"


def plotar_geometria_torre(
    df_fases: pd.DataFrame,
    df_pr: pd.DataFrame,
    usar_pr: bool,
    mostrar_imagens: bool,
) -> go.Figure:
    """Gera o diagrama 2D interativo da seção transversal da linha e suas imagens."""
    fig = go.Figure()

    x_vals = list(df_fases["X (m)"]) + (list(df_pr["X (m)"]) if usar_pr and len(df_pr) > 0 else [])
    x_lim = max([abs(v) for v in x_vals] + [10.0]) * 1.45

    fig.add_shape(
        type="rect",
        x0=-x_lim,
        y0=-max(df_fases["Y (m)"].max() * 1.15, 35) if mostrar_imagens else -3,
        x1=x_lim,
        y1=0,
        fillcolor="rgba(139, 90, 43, 0.12)",
        line_width=0,
        layer="below",
    )
    fig.add_hline(
        y=0,
        line_width=2.5,
        line_color="#6E472B",
        annotation_text="Plano do Solo (y = 0 m)",
        annotation_position="bottom right",
    )

    y_topo = max(
        df_fases["Y (m)"].max(),
        df_pr["Y (m)"].max() if (usar_pr and len(df_pr) > 0) else 0,
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 0],
            y=[0, y_topo],
            mode="lines",
            line=dict(color="rgba(150, 150, 150, 0.35)", width=4, dash="dot"),
            name="Eixo da Torre",
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=df_fases["X (m)"],
            y=df_fases["Y (m)"],
            mode="markers+text",
            text=df_fases["Fase"],
            textposition="top center",
            textfont=dict(size=13, color="#1C83E1"),
            marker=dict(size=14, color="#1C83E1", line=dict(width=2, color="white")),
            name="Condutores de Fase",
            customdata=np.stack((df_fases["Raio (m)"], df_fases["RMG (m)"]), axis=-1),
            hovertemplate="<b>Fase %{text}</b><br>X: %{x:.2f} m<br>Y: %{y:.2f} m<br>Raio: %{customdata[0]:.4f} m<br>RMG: %{customdata[1]:.4f} m<extra></extra>",
        )
    )

    if usar_pr and len(df_pr) > 0:
        fig.add_trace(
            go.Scatter(
                x=df_pr["X (m)"],
                y=df_pr["Y (m)"],
                mode="markers+text",
                text=df_pr["ID"],
                textposition="top center",
                textfont=dict(size=12, color="#E63946"),
                marker=dict(
                    size=12,
                    symbol="triangle-up",
                    color="#E63946",
                    line=dict(width=1.5, color="white"),
                ),
                name="Cabos Para-raios",
                hovertemplate="<b>%{text}</b><br>X: %{x:.2f} m<br>Y: %{y:.2f} m<extra></extra>",
            )
        )

    if mostrar_imagens:
        fig.add_trace(
            go.Scatter(
                x=df_fases["X (m)"],
                y=-df_fases["Y (m)"],
                mode="markers+text",
                text=[f"{f}'" for f in df_fases["Fase"]],
                textposition="bottom center",
                marker=dict(
                    size=12,
                    color="rgba(28, 131, 225, 0.25)",
                    line=dict(width=2, color="#1C83E1"),
                ),
                name="Imagens das Fases (-y)",
                hovertemplate="<b>Imagem %{text}</b><br>X: %{x:.2f} m<br>Y: %{y:.2f} m<extra></extra>",
            )
        )
        if usar_pr and len(df_pr) > 0:
            fig.add_trace(
                go.Scatter(
                    x=df_pr["X (m)"],
                    y=-df_pr["Y (m)"],
                    mode="markers+text",
                    text=[f"{p}'" for p in df_pr["ID"]],
                    textposition="bottom center",
                    marker=dict(
                        size=10,
                        symbol="triangle-down",
                        color="rgba(230, 57, 70, 0.25)",
                        line=dict(width=1.5, color="#E63946"),
                    ),
                    name="Imagens Para-raios (-y)",
                    hovertemplate="<b>Imagem %{text}</b><br>X: %{x:.2f} m<br>Y: %{y:.2f} m<extra></extra>",
                )
            )

    y_min = -y_topo * 1.15 if mostrar_imagens else -3.0
    fig.update_layout(
        height=390,
        margin=dict(l=20, r=20, t=35, b=20),
        xaxis=dict(
            title="Distância Horizontal X (m)",
            range=[-x_lim, x_lim],
            zeroline=False,
            gridcolor="rgba(128,128,128,0.15)",
        ),
        yaxis=dict(
            title="Altura Y (m)",
            range=[y_min, y_topo * 1.2],
            zeroline=False,
            gridcolor="rgba(128,128,128,0.15)",
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# -----------------------------------------------------------------------------
# Barra Lateral (Configurações do Sistema e Motor de Cálculo)
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("⚡ Parâmetros de LT")
    st.caption("Cálculo Longitudinal e Transversal")

    preset_escolhido = st.selectbox("📂 Carregar Configuração Padrão", list(PRESETS.keys()))
    cfg = PRESETS[preset_escolhido]

    st.divider()
    st.subheader("1. Dados Elétricos e Solo")
    freq = st.number_input("Frequência (Hz)", min_value=1.0, max_value=1000.0, value=cfg["freq"], step=1.0)
    rho = st.number_input("Resistividade do Solo ρ (Ω·m)", min_value=1.0, max_value=10000.0, value=cfg["rho"], step=10.0)
    comprimento = st.number_input("Comprimento da Linha (km)", min_value=0.1, max_value=2000.0, value=cfg["comp"], step=5.0)

    st.subheader("2. Modelagem Matemática")
    usar_pararaios = st.checkbox("Considerar Cabos Para-raios (Kron)", value=cfg["pr"])
    transposta = st.checkbox("Linha Idealmente Transposta", value=cfg["transp"])
    usar_carson = st.checkbox("Correção de Retorno pelo Solo (Carson)", value=cfg["carson"])
    mostrar_imagens = st.checkbox("Exibir Condutores-Imagem no Gráfico", value=True)

    st.divider()
    st.subheader("3. Motor de Execução")
    usar_octave = st.toggle("Conectar ao GNU Octave (.m)", value=False)
    pasta_octave = st.text_input("Pasta dos scripts .m", value="./octave_scripts", disabled=not usar_octave)


# -----------------------------------------------------------------------------
# Cabeçalho Principal
# -----------------------------------------------------------------------------
st.title("Análise de Parâmetros de Linhas de Transmissão")
st.markdown(
    "Modelagem matricial pelo **Método das Imagens**, **Equações de Carson**, **Redução de Kron**, **Transposição** e **Componentes de Sequência ($0, 1, 2$)**."
)

col_esq, col_dir = st.columns([1.05, 1.25], gap="large")

# -----------------------------------------------------------------------------
# Coluna Esquerda: Tabelas Editáveis de Geometria e Condutores
# -----------------------------------------------------------------------------
with col_esq:
    st.subheader("📐 Geometria e Dados dos Cabos")

    st.markdown("**Condutores de Fase**")
    df_fases_editado = st.data_editor(
        cfg["fases"],
        num_rows="fixed",
        use_container_width=True,
        hide_index=True,
        key=f"editor_fases_{preset_escolhido}",
    )

    if usar_pararaios:
        st.markdown("**Cabos Para-raios**")
        df_pr_base = (
            cfg["pararaios"]
            if len(cfg["pararaios"]) > 0
            else pd.DataFrame(
                {
                    "ID": ["PR1"],
                    "X (m)": [0.0],
                    "Y (m)": [28.0],
                    "Raio (m)": [0.0048],
                    "RMG (m)": [0.0015],
                    "R_ca (Ω/km)": [3.5],
                }
            )
        )
        df_pr_editado = st.data_editor(
            df_pr_base,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key=f"editor_pr_{preset_escolhido}",
        )
    else:
        df_pr_editado = pd.DataFrame(
            columns=["ID", "X (m)", "Y (m)", "Raio (m)", "RMG (m)", "R_ca (Ω/km)"]
        )

    btn_calcular = st.button("🚀 Calcular Parâmetros da Linha", type="primary", use_container_width=True)

# -----------------------------------------------------------------------------
# Coluna Direita: Diagrama Interativo da Torre
# -----------------------------------------------------------------------------
with col_dir:
    st.subheader("🗼 Seção Transversal da Torre (Método das Imagens)")
    fig_torre = plotar_geometria_torre(
        df_fases_editado, df_pr_editado, usar_pararaios, mostrar_imagens
    )
    st.plotly_chart(fig_torre, use_container_width=True)

# -----------------------------------------------------------------------------
# Execução do Cálculo e Exibição dos Resultados
# -----------------------------------------------------------------------------
st.divider()

dados_entrada = {
    "frequencia": freq,
    "resistividade": rho,
    "comprimento": comprimento,
    "usar_pararaios": usar_pararaios,
    "transposta": transposta,
    "usar_carson": usar_carson,
    "fases": df_fases_editado,
    "pararaios": df_pr_editado,
}

try:
    if usar_octave:
        res = executar_octave(dados_entrada, pasta_scripts=pasta_octave)
    else:
        res = executar_simulacao_fallback(dados_entrada)
except Exception as erro:
    st.error(f"Erro na execução do GNU Octave: {erro}")
    st.info("Exibindo resultados da simulação interna de contingência.")
    res = executar_simulacao_fallback(dados_entrada)

st.caption(f"Motor ativo: **{res['origem']}** | Comprimento total: **{comprimento:.1f} km**")

Z1 = res["Z_012"][1, 1]
Z0 = res["Z_012"][0, 0]
C1_nF = np.real(res["C_012"][1, 1]) * 1e9
C0_nF = np.real(res["C_012"][0, 0]) * 1e9

m1, m2, m3, m4 = st.columns(4)
m1.metric("Impedância Seq. Positiva (Z₁)", f"{Z1.real:.4f} + j{Z1.imag:.4f} Ω/km")
m2.metric("Impedância Seq. Zero (Z₀)", f"{Z0.real:.4f} + j{Z0.imag:.4f} Ω/km")
m3.metric("Capacitância Seq. Positiva (C₁)", f"{C1_nF:.3f} nF/km")
m4.metric("Capacitância Seq. Zero (C₀)", f"{C0_nF:.3f} nF/km")

tab_long, tab_trans, tab_total, tab_export = st.tabs(
    [
        "📊 Parâmetros Longitudinais [Z]",
        "⚡ Parâmetros Transversais [C] e [Y]",
        "📏 Valores Totais da Linha (L km)",
        "💾 Exportar Resultados",
    ]
)

with tab_long:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Matriz de Impedância de Fase $[Z_{abc}]$ ($\Omega/\text{km}$)")
        st.latex(rf"[Z_{{abc}}] = {matriz_complexa_para_latex(res['Z_abc'])}")
    with c2:
        st.markdown("#### Matriz de Sequência $[Z_{012}]$ ($\Omega/\text{km}$)")
        st.latex(rf"[Z_{{012}}] = {matriz_complexa_para_latex(res['Z_012'])}")

with tab_trans:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Matriz de Capacitância de Fase $[C_{abc}]$ ($\text{nF/km}$)")
        st.latex(rf"[C_{{abc}}] = {matriz_real_para_latex(res['C_abc'], escala=1e9)}")

        st.markdown("#### Matriz de Admitância Shunt $[Y_{abc}]$ ($\mu\text{S/km}$)")
        st.latex(rf"[Y_{{abc}}] = {matriz_complexa_para_latex(res['Y_abc'], escala=1e6)}")

    with c2:
        st.markdown("#### Capacitância de Sequência $[C_{012}]$ ($\text{nF/km}$)")
        st.latex(rf"[C_{{012}}] = {matriz_real_para_latex(res['C_012'], escala=1e9)}")

        st.markdown("#### Admitância Shunt de Sequência $[Y_{012}]$ ($\mu\text{S/km}$)")
        st.latex(rf"[Y_{{012}}] = {matriz_complexa_para_latex(res['Y_012'], escala=1e6)}")

with tab_total:
    st.markdown(f"Valores concentrados multiplicados pelo comprimento **$L = {comprimento:.1f}\text{{ km}}$**:")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Impedância Total $[Z_{012,\text{total}}]$ ($\Omega$)")
        st.latex(rf"[Z_{{012,\text{{total}}}}] = {matriz_complexa_para_latex(res['Z_012'] * comprimento, decimais=3)}")
    with c2:
        st.markdown("#### Admitância Shunt Total $[Y_{012,\text{total}}]$ ($\text{mS}$)")
        st.latex(rf"[Y_{{012,\text{{total}}}}] = {matriz_complexa_para_latex(res['Y_012'] * comprimento * 1e3, decimais=4)}")

with tab_export:
    df_resumo = pd.DataFrame(
        {
            "Parâmetro": ["R1 (Ω/km)", "X1 (Ω/km)", "R0 (Ω/km)", "X0 (Ω/km)", "C1 (nF/km)", "C0 (nF/km)"],
            "Valor por km": [Z1.real, Z1.imag, Z0.real, Z0.imag, C1_nF, C0_nF],
            f"Valor Total ({comprimento} km)": [
                Z1.real * comprimento,
                Z1.imag * comprimento,
                Z0.real * comprimento,
                Z0.imag * comprimento,
                C1_nF * comprimento,
                C0_nF * comprimento,
            ],
        }
    )
    st.dataframe(df_resumo, use_container_width=True, hide_index=True)
    csv_bytes = df_resumo.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Baixar Tabela de Resultados (.CSV)",
        data=csv_bytes,
        file_name="parametros_linha_transmissao.csv",
        mime="text/csv",
    )