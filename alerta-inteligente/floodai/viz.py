"""Mapa (Folium) e gráficos (Plotly)."""
from __future__ import annotations

import folium
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from . import config
from .pipeline import LEVEL_META, LEVELS, recommendation

COLORS = {k: v["cor"] for k, v in LEVEL_META.items()}
BLUE = "#3B82F6"


def _style(fig, height=340, title=None):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=45 if title else 15, b=10), height=height,
        title=dict(text=title, font=dict(size=15)) if title else None,
        font=dict(color="#E8EEF9"), legend=dict(orientation="h", y=-0.2),
    )
    return fig


# ------------------------------------------------------------------ mapa
def _popup(r) -> str:
    meta = LEVEL_META[r["nivel"]]
    return f"""
    <div style="font-family:Arial,sans-serif;min-width:230px;color:#111">
      <div style="font-size:15px;font-weight:700">{r['bairro']}</div>
      <div style="margin:4px 0;padding:3px 8px;border-radius:6px;color:#fff;
           background:{meta['cor']};display:inline-block;font-weight:700">
           {meta['emoji']} {r['nivel']} – {meta['texto']}</div>
      <table style="font-size:12px;margin-top:6px;width:100%">
        <tr><td>Prob. estimada de alagamento</td><td><b>{r['prob']:.0f}%</b></td></tr>
        <tr><td>Chuva na última hora</td><td>{r['chuva_1h']:.1f} mm</td></tr>
        <tr><td>Chuva acumulada 24 h</td><td>{r['chuva_24h']:.0f} mm</td></tr>
        <tr><td>Previsão próximas 6 h</td><td>{r['previsao_6h']:.0f} mm</td></tr>
        <tr><td>Nível do rio ({r['fonte_rio']})</td><td>{r['nivel_rio'] * 100:.0f}% da cota</td></tr>
      </table>
      <div style="font-size:11px;margin-top:6px;color:#444">💡 {recommendation(r['nivel'])}</div>
      <div style="font-size:10px;margin-top:4px;color:#888">Estimativa de modelo de IA – não é alerta oficial.</div>
    </div>"""


def risk_map(scored: pd.DataFrame, focus: str | None = None, zoom: int | None = None) -> folium.Map:
    center, z = config.CITY_CENTER, zoom or config.DEFAULT_ZOOM
    if focus is not None and focus in scored["bairro"].values:
        r = scored[scored["bairro"] == focus].iloc[0]
        center, z = (r["lat"], r["lon"]), 14
    elif len(scored):
        center = (scored["lat"].mean(), scored["lon"].mean())

    m = folium.Map(location=center, zoom_start=z, tiles="CartoDB dark_matter", control_scale=True)
    folium.TileLayer("OpenStreetMap", name="Ruas (OSM)").add_to(m)
    for _, r in scored.iterrows():
        faded = focus is not None and r["bairro"] != focus
        folium.Circle(
            location=(r["lat"], r["lon"]), radius=float(r["raio_m"]), color=r["cor"],
            weight=3 if not faded else 1, fill=True, fill_color=r["cor"],
            fill_opacity=0.18 if faded else 0.45,
            tooltip=f"{r['bairro']} – {r['prob']:.0f}% ({r['nivel']})",
            popup=folium.Popup(_popup(r), max_width=320),
        ).add_to(m)
        folium.Marker(
            (r["lat"], r["lon"]),
            icon=folium.DivIcon(html=(
                f'<div style="font:600 10px Arial;color:#fff;text-shadow:0 0 3px #000,0 0 3px #000;'
                f'white-space:nowrap;transform:translate(-50%,-50%);text-align:center">'
                f'{r["bairro"]}<br>{r["prob"]:.0f}%</div>'), icon_size=(0, 0)),
        ).add_to(m)
    legend = """
    <div style="position:fixed;bottom:22px;left:12px;z-index:9999;background:rgba(11,23,48,.92);
         padding:8px 12px;border-radius:10px;color:#fff;font:12px Arial;border:1px solid #3B82F6">
      <b>Risco de alagamento</b><br>
      <span style="color:#22C55E">●</span> Verde – baixo<br>
      <span style="color:#F59E0B">●</span> Amarelo – moderado<br>
      <span style="color:#EF4444">●</span> Vermelho – alto</div>"""
    m.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl(collapsed=True).add_to(m)
    return m


# ------------------------------------------------------------------ gráficos
def fig_hourly(hourly: pd.DataFrame, now: pd.Timestamp, simulated: bool):
    fig = px.bar(hourly, x="hora", y="mm", color="tipo",
                 color_discrete_map={"Passado": "#64748B", "Previsão": BLUE},
                 labels={"hora": "Hora (UTC)", "mm": "Chuva média (mm/h)", "tipo": ""})
    x = now.to_pydatetime()
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper",
                  line=dict(color="#F8FAFC", dash="dash", width=1))
    fig.add_annotation(x=x, y=1, yref="paper", text="agora", showarrow=False, yshift=10)
    suffix = " — SIMULADO" if simulated else ""
    return _style(fig, 330, f"Chuva média na cidade: últimas 24 h e próximas 36 h{suffix}")


def fig_donut(scored: pd.DataFrame):
    cnt = scored["nivel"].value_counts().reindex(LEVELS).fillna(0).reset_index()
    cnt.columns = ["nivel", "n"]
    fig = px.pie(cnt, names="nivel", values="n", hole=0.62, color="nivel", color_discrete_map=COLORS)
    fig.update_traces(textinfo="value+label")
    return _style(fig, 320, "Distribuição dos níveis de risco")


def fig_prob_bars(scored: pd.DataFrame, title="Probabilidade estimada por região"):
    d = scored.sort_values("prob")
    fig = px.bar(d, x="prob", y="bairro", orientation="h", color="nivel", color_discrete_map=COLORS,
                 labels={"prob": "Probabilidade (%)", "bairro": ""}, range_x=[0, 100])
    return _style(fig, max(320, 22 * len(d) + 80), title)


def fig_rain_bars(scored: pd.DataFrame):
    d = scored.sort_values("chuva_24h", ascending=False)
    fig = go.Figure()
    fig.add_bar(x=d["bairro"], y=d["chuva_24h"], name="Acumulado 24 h (mm)", marker_color="#64748B")
    fig.add_bar(x=d["bairro"], y=d["previsao_6h"], name="Previsão 6 h (mm)", marker_color=BLUE)
    fig.update_layout(barmode="group")
    return _style(fig, 340, "Chuva por região")


def fig_scatter(scored: pd.DataFrame):
    fig = px.scatter(scored, x="chuva_24h", y="prob", color="nivel", color_discrete_map=COLORS,
                     hover_name="bairro", size="raio_m", size_max=18,
                     labels={"chuva_24h": "Chuva 24 h (mm)", "prob": "Probabilidade (%)"})
    return _style(fig, 320, "Chuva acumulada × risco")


def fig_explain(expl: pd.DataFrame, bairro: str):
    d = expl.sort_values("contribuicao_pp")
    colors = [("#EF4444" if v > 0 else "#22C55E") for v in d["contribuicao_pp"]]
    fig = go.Figure(go.Bar(x=d["contribuicao_pp"], y=d["fator"], orientation="h",
                           marker_color=colors, hovertext=d["descricao"]))
    fig.update_xaxes(title="Contribuição ao risco (pontos percentuais)")
    return _style(fig, 380, f"Por que {bairro} está nesse nível?")


def fig_importance(imp: pd.Series, labels: dict):
    d = imp.sort_values()
    fig = px.bar(x=d.values * 100, y=[labels[i] for i in d.index], orientation="h",
                 labels={"x": "Importância (%)", "y": ""}, color_discrete_sequence=[BLUE])
    return _style(fig, 340, "O que o modelo mais usa para decidir (importância global)")


def fig_curve(curve: pd.DataFrame, bairro: str, t_amarelo: float, t_vermelho: float):
    fig = go.Figure(go.Scatter(x=curve["intensidade"], y=curve["prob"], mode="lines",
                               line=dict(color=BLUE, width=3), fill="tozeroy",
                               fillcolor="rgba(59,130,246,.15)"))
    fig.add_hline(y=t_amarelo, line_dash="dot", line_color=COLORS["AMARELO"])
    fig.add_hline(y=t_vermelho, line_dash="dot", line_color=COLORS["VERMELHO"])
    fig.update_xaxes(title="Intensidade da chuva (mm/h)")
    fig.update_yaxes(title="Probabilidade (%)", range=[0, 100])
    return _style(fig, 320, f"Como a IA reage à intensidade da chuva – {bairro}")
