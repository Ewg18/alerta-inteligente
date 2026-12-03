"""ALERTA INTELIGENTE – previsão e monitoramento de enchentes com IA (Streamlit)."""
from __future__ import annotations

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from floodai import config, model as M, pipeline as P, regions as R, sensors as S, viz
from floodai.weather import fetch_weather

st.set_page_config(page_title="ALERTA INTELIGENTE", page_icon="🌧️", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------- estilo
st.markdown("""
<style>
.block-container{padding-top:1.2rem;max-width:1500px}
.hero{background:linear-gradient(120deg,#0B1730 0%,#1D4ED8 130%);border:1px solid #1E3A8A;
      border-radius:16px;padding:18px 24px;margin-bottom:12px}
.hero h1{margin:0;font-size:2rem;letter-spacing:.5px;color:#fff}
.hero p{margin:4px 0 0;color:#BFD4FF;font-size:1rem}
.kpi{background:#12224A;border:1px solid #1E3A8A;border-left:6px solid var(--c,#3B82F6);
     border-radius:12px;padding:12px 16px}
.kpi .l{color:#9FB6E8;font-size:.85rem}.kpi .v{font-size:2rem;font-weight:700;color:#fff;line-height:1.1}
.alert{background:#1B1230;border:1px solid #7F1D1D;border-left:6px solid #EF4444;border-radius:12px;
       padding:10px 14px;margin-bottom:10px;font-size:.88rem}
.alert.amarelo{background:#2A2210;border-color:#78560F;border-left-color:#F59E0B}
.alert b.t{font-size:1rem}
.badge{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.75rem;margin:2px 4px 2px 0;
       border:1px solid #3B82F6;color:#BFD4FF;background:#0F1D40}
.badge.sim{border-color:#F59E0B;color:#FCD34D;background:#2A2210}
@media (max-width:768px){.hero h1{font-size:1.4rem}.kpi .v{font-size:1.5rem}}
</style>
""", unsafe_allow_html=True)


def show_df(df, **kw):
    """Compatível com versões novas e antigas do Streamlit."""
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def kpi(col, label, value, color="#3B82F6"):
    col.markdown(f'<div class="kpi" style="--c:{color}"><div class="l">{label}</div>'
                 f'<div class="v">{value}</div></div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- estado
ss = st.session_state
ss.setdefault("refresh_n", 0)
ss.setdefault("alert_history", P.load_alert_history())
ss.setdefault("alert_key", None)


@st.cache_resource(show_spinner="Treinando o modelo de IA…")
def get_model() -> M.TrainedModel:
    df, origin = M.load_training_data()
    return M.train(df, origin)


@st.cache_data(ttl=600, show_spinner="Consultando dados meteorológicos…")
def get_weather(names, lats, lons, use_real, refresh_n):
    seed = refresh_n + int(pd.Timestamp.now().strftime("%Y%m%d"))
    return fetch_weather(names, lats, lons, use_real, seed)


tm = get_model()
regions = R.load_regions()

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🌧️ ALERTA INTELIGENTE")
    st.caption(config.CITY_NAME)
    fonte = st.radio("Fonte dos dados de chuva",
                     ["Open-Meteo (dados reais)", "Simulação (demonstração)"], index=0)
    if st.button("🔄 Atualizar previsões", type="primary"):
        ss.refresh_n += 1
        get_weather.clear()
    busca = st.text_input("🔎 Buscar bairro", placeholder="Ex.: Pinheiros")
    filtro = st.multiselect("Mostrar níveis", P.LEVELS, default=P.LEVELS)
    with st.expander("⚙️ Limiares de classificação"):
        t_amarelo = st.slider("Amarelo a partir de (%)", 5, 60, int(config.LIMIAR_AMARELO))
        t_vermelho = st.slider("Vermelho a partir de (%)", 20, 95, int(config.LIMIAR_VERMELHO))
        if t_vermelho <= t_amarelo:
            st.warning("O limiar vermelho deve ser maior que o amarelo.")
            t_vermelho = min(t_amarelo + 5, 100)

# ----------------------------------------------------------------------------- dados
use_real = fonte.startswith("Open-Meteo")
wr = get_weather(tuple(regions["bairro"]), tuple(regions["lat"]), tuple(regions["lon"]),
                 use_real, ss.refresh_n)
levels = S.read_levels(regions, wr.features, seed=ss.refresh_n)
frame = P.assemble_frame(regions, wr.features, levels)
scored = P.score(frame, tm, t_amarelo, t_vermelho)
cnt = P.counts(scored)

origem = f"chuva: {wr.source} | rio: {', '.join(sorted(scored['fonte_rio'].unique()))}"
akey = (ss.refresh_n, use_real, len(regions))
new_alerts = 0
if ss.alert_key != akey:
    ss.alert_history, new_alerts = P.register_alerts(ss.alert_history, scored, origem)
    ss.alert_key = akey

# ----------------------------------------------------------------------------- cabeçalho
st.markdown("""<div class="hero"><h1>🌧️ ALERTA INTELIGENTE</h1>
<p>Sistema de previsão e monitoramento de enchentes com Inteligência Artificial.</p></div>""",
            unsafe_allow_html=True)

b_chuva = "sim" if wr.simulated else ""
b_rio = "sim" if (scored["fonte_rio"].str.contains("SIMULADO")).any() else ""
b_mod = "sim" if tm.data_origin == "simulado" else ""
st.markdown(
    f'<span class="badge {b_chuva}">🌦️ Chuva: {wr.source}</span>'
    f'<span class="badge {b_rio}">🌊 Nível dos rios: {"SIMULADO" if b_rio else "sensores"}</span>'
    f'<span class="badge {b_mod}">🧠 Modelo treinado com histórico {tm.data_origin.upper()}</span>'
    f'<span class="badge">🕒 Atualizado: {wr.fetched_at}</span>', unsafe_allow_html=True)
if wr.warning:
    st.warning(wr.warning)
if tm.data_origin == "simulado" or wr.simulated:
    st.info("⚠️ **Protótipo de demonstração.** As probabilidades vêm de um modelo treinado com um "
            "histórico **simulado** (não há dados reais de enchentes carregados) e/ou usam dados "
            "simulados. **Não são previsões oficiais.** Em emergências siga a Defesa Civil (199).")
if new_alerts:
    st.toast(f"{new_alerts} novo(s) alerta(s) vermelho(s) registrado(s).", icon="🚨")

# ----------------------------------------------------------------------------- KPIs
k = st.columns(4)
kpi(k[0], "📍 Regiões monitoradas", cnt["total"])
kpi(k[1], "🔴 Alto risco", cnt["VERMELHO"], "#EF4444")
kpi(k[2], "🟡 Risco moderado", cnt["AMARELO"], "#F59E0B")
kpi(k[3], "🟢 Baixo risco", cnt["VERDE"], "#22C55E")
st.write("")

# ----------------------------------------------------------------------------- busca/filtros
view = scored[scored["nivel"].isin(filtro)] if filtro else scored.iloc[0:0]
focus = None
if busca.strip():
    q = P.normalize(busca)
    hits = scored[scored["bairro"].map(lambda n: q in P.normalize(n))]
    if hits.empty:
        st.sidebar.warning("Nenhum bairro encontrado.")
    else:
        focus = hits.iloc[0]["bairro"]
        st.sidebar.success(f"{len(hits)} encontrado(s): " + ", ".join(hits["bairro"].head(5)))
        view = pd.concat([view, hits]).drop_duplicates("bairro")

# ----------------------------------------------------------------------------- mapa + alertas
c_map, c_alert = st.columns([2.3, 1])
with c_map:
    st.subheader("🗺️ Mapa de risco")
    if view.empty:
        st.info("Nenhuma região para mostrar com os filtros atuais.")
    else:
        _mapa = viz.risk_map(view, focus)
        _key = f"mapa_{ss.refresh_n}_{busca}_{len(view)}_{t_amarelo}_{t_vermelho}"
        try:
            st_folium(_mapa, height=560, use_container_width=True, returned_objects=[], key=_key)
        except TypeError:  # versões do streamlit-folium sem use_container_width
            st_folium(_mapa, height=560, width=1100, returned_objects=[], key=_key)
    st.caption("Círculos representam a área aproximada de cada região (não são limites oficiais). "
               "Clique em uma região para ver detalhes.")

with c_alert:
    st.subheader("🚨 Alertas")
    box = st.container(height=560)
    with box:
        urgent = scored[scored["nivel"].isin(["VERMELHO", "AMARELO"])]
        if urgent.empty:
            st.success("Nenhuma região em risco no momento.")
        for _, r in urgent.head(12).iterrows():
            cls = "alert" if r["nivel"] == "VERMELHO" else "alert amarelo"
            meta = P.LEVEL_META[r["nivel"]]
            st.markdown(
                f'<div class="{cls}"><b class="t">{meta["emoji"]} {r["bairro"]}</b><br>'
                f'<b>Nível:</b> {r["nivel"]} · <b>Prob. estimada:</b> {r["prob"]:.0f}%<br>'
                f'<b>Chuva prevista (6 h):</b> {r["previsao_6h"]:.0f} mm<br>'
                f'<b>Recomendação:</b> {P.recommendation(r["nivel"])}</div>',
                unsafe_allow_html=True)

# ----------------------------------------------------------------------------- abas
tabs = st.tabs(["📊 Gráficos", "🌦️ Simulador de chuva", "🧐 Por que está em risco?",
                "📜 Histórico de alertas", "➕ Cadastrar região", "🧠 Modelo e dados"])

# ---- gráficos
with tabs[0]:
    st.plotly_chart(viz.fig_hourly(wr.hourly_mean, wr.now, wr.simulated))
    a, b = st.columns(2)
    a.plotly_chart(viz.fig_donut(scored))
    b.plotly_chart(viz.fig_rain_bars(scored))
    a, b = st.columns(2)
    a.plotly_chart(viz.fig_prob_bars(scored))
    b.plotly_chart(viz.fig_scatter(scored))
    st.markdown("##### Tabela de regiões")
    t = scored[["bairro", "nivel", "prob", "chuva_1h", "chuva_24h", "previsao_6h", "nivel_rio", "fonte_rio"]]
    t = t.rename(columns={"bairro": "Região", "nivel": "Nível", "prob": "Prob. (%)",
                          "chuva_1h": "Chuva 1 h (mm)", "chuva_24h": "Chuva 24 h (mm)",
                          "previsao_6h": "Previsão 6 h (mm)", "nivel_rio": "Rio (fração da cota)",
                          "fonte_rio": "Fonte do rio"}).round(2)
    show_df(t)

# ---- simulador
with tabs[1]:
    st.markdown("Defina uma chuva hipotética e veja como a IA reage em **todas** as regiões. "
                "*(Cenário fictício — não altera o painel principal nem o histórico.)*")
    s1, s2, s3, s4 = st.columns(4)
    inten = s1.slider("Intensidade (mm/h)", 0, 120, 20, help="10 = forte · 50 = muito forte · 100 = extrema")
    dura = s2.slider("Duração (horas)", 1, 24, 3)
    previa = s3.slider("Chuva já acumulada (24 h, mm)", 0, 200, 10)
    extra = s4.slider("Rio acima do normal (+%)", 0, 50, 0) / 100
    sc_frame = P.scenario_frame(regions, inten, dura, previa, extra)
    sc = P.score(sc_frame, tm, t_amarelo, t_vermelho)
    c = P.counts(sc)
    m = st.columns(3)
    kpi(m[0], "🔴 Alto risco (cenário)", c["VERMELHO"], "#EF4444")
    kpi(m[1], "🟡 Moderado (cenário)", c["AMARELO"], "#F59E0B")
    kpi(m[2], "🟢 Baixo (cenário)", c["VERDE"], "#22C55E")
    st.write("")
    l, r = st.columns(2)
    l.plotly_chart(viz.fig_prob_bars(sc, "Probabilidade por região neste cenário"))
    alvo = r.selectbox("Região para a curva de sensibilidade", list(regions["bairro"]))
    row = regions[regions["bairro"] == alvo].iloc[0]
    r.plotly_chart(viz.fig_curve(P.sensitivity_curve(tm, row, dura, previa), alvo, t_amarelo, t_vermelho))
    cmp = sc[["bairro", "prob", "nivel"]].merge(scored[["bairro", "prob", "nivel"]], on="bairro",
                                                 suffixes=(" (cenário)", " (agora)"))
    show_df(cmp.round(1).rename(columns={"bairro": "Região"}))

# ---- explicação
with tabs[2]:
    names = list(scored["bairro"])
    default = names.index(focus) if focus in names else 0
    alvo = st.selectbox("Escolha a região", names, index=default)
    row = scored[scored["bairro"] == alvo].iloc[0]
    meta = P.LEVEL_META[row["nivel"]]
    st.markdown(f"### {meta['emoji']} {alvo}: **{row['nivel']}** — {row['prob']:.0f}% de probabilidade estimada")
    expl = M.explain(tm, row)
    l, r = st.columns([1.3, 1])
    l.plotly_chart(viz.fig_explain(expl, alvo))
    with r:
        st.markdown("**Principais fatores**")
        up = expl[expl["contribuicao_pp"] > 0.5].head(4)
        if up.empty:
            st.write("Nenhum fator eleva o risco de forma relevante agora.")
        for _, e in up.iterrows():
            st.markdown(f"- 🔺 **{e['fator']}**: {e['descricao']} (+{e['contribuicao_pp']:.0f} p.p.)")
        down = expl[expl["contribuicao_pp"] < -0.5].tail(2)
        for _, e in down.iterrows():
            st.markdown(f"- 🔻 **{e['fator']}**: {e['descricao']} ({e['contribuicao_pp']:.0f} p.p.)")
        st.caption("Contribuição aproximada: compara cada fator com uma condição neutra "
                   "(tempo seco, rio normal, características medianas).")
        st.markdown(f"💡 **Recomendação:** {P.recommendation(row['nivel'])}")

# ---- histórico
with tabs[3]:
    hist = ss.alert_history
    if hist.empty:
        st.info("Nenhum alerta vermelho gerado ainda. Eles aparecem aqui quando uma região atinge alto risco.")
    else:
        show_df(hist.iloc[::-1])
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Baixar histórico (CSV)", hist.to_csv(index=False).encode("utf-8"),
                           "historico_alertas.csv", "text/csv")
        if d2.button("🗑️ Limpar histórico"):
            ss.alert_history = pd.DataFrame(columns=P.ALERT_COLUMNS)
            P.save_alert_history(ss.alert_history)
            st.rerun()
    st.caption("Atenção: na nuvem gratuita o disco é temporário; para guardar histórico por muito tempo "
               "use um banco de dados (veja o README).")

# ---- cadastro
with tabs[4]:
    st.markdown("Cadastre uma nova região. Ela passa a ser monitorada imediatamente.")
    with st.form("nova_regiao", clear_on_submit=False):
        n1, n2, n3 = st.columns(3)
        nome = n1.text_input("Nome da região")
        lat = n2.number_input("Latitude", value=float(config.CITY_CENTER[0]), format="%.5f")
        lon = n3.number_input("Longitude", value=float(config.CITY_CENTER[1]), format="%.5f")
        g1, g2, g3 = st.columns(3)
        raio = g1.number_input("Raio aproximado (m)", 300, 5000, 1000, step=100)
        elev = g2.number_input("Altitude (m)", 0, 3000, 740)
        dist = g3.number_input("Distância do rio/córrego (km)", 0.0, 30.0, 1.0, step=0.1)
        h1, h2, h3 = st.columns(3)
        dren = h1.slider("Drenagem (0 ruim – 1 boa)", 0.0, 1.0, 0.5, 0.05)
        imp = h2.slider("Solo impermeabilizado (0–1)", 0.0, 1.0, 0.7, 0.05)
        hist_n = h3.number_input("Enchentes nos últimos 10 anos", 0, 50, 0)
        if st.form_submit_button("Cadastrar região", type="primary"):
            ok, msg = R.add_region(nome, lat, lon, raio, elev, dren, imp, dist, hist_n)
            (st.success if ok else st.error)(msg)
            if ok:
                get_weather.clear()
                st.rerun()
    custom = R.custom_region_names()
    if custom:
        rm = st.selectbox("Remover região cadastrada", ["—"] + custom)
        if rm != "—" and st.button("Remover"):
            ok, msg = R.remove_custom_region(rm)
            (st.success if ok else st.error)(msg)
            get_weather.clear()
            st.rerun()

# ---- modelo
with tabs[5]:
    st.markdown(f"**Algoritmo:** HistGradientBoostingClassifier (scikit-learn) com restrições monotônicas "
                f"— mais chuva ou rio mais alto nunca reduzem o risco.  \n"
                f"**Treinado com:** {tm.n_samples:,} registros de histórico "
                f"**{tm.data_origin.upper()}** (taxa de alagamento: {tm.base_rate * 100:.0f}%).")
    if tm.data_origin == "simulado":
        st.warning("O histórico de treino é **simulado** (gerado por uma regra hidrológica simplificada + "
                   "ruído). As métricas abaixo medem apenas se o modelo aprende essa regra — **não** "
                   "a qualidade de previsões reais. Para usar dados reais, coloque "
                   "`data/historico_enchentes.csv` (veja o README).")
    mc = st.columns(4)
    for col, (name, val) in zip(mc, list(tm.metrics.items())[:4]):
        kpi(col, name, f"{val:.2f}")
    st.plotly_chart(viz.fig_importance(tm.importances, M.FEATURE_LABELS))
    st.markdown("**Atributos geográficos das regiões:**")
    show_df(regions.rename(columns={"fonte": "Origem dos dados"}))
