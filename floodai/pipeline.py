"""Une dados + modelo: montagem do quadro, classificação, alertas e simulador de chuva."""
from __future__ import annotations

import unicodedata
from datetime import datetime

import numpy as np
import pandas as pd

from . import config
from .model import FEATURES, TrainedModel, predict_proba
from .sensors import simulate_river_level

LEVELS = ["VERMELHO", "AMARELO", "VERDE"]
LEVEL_META = {
    "VERMELHO": {"cor": "#EF4444", "emoji": "🔴", "texto": "Alto risco"},
    "AMARELO": {"cor": "#F59E0B", "emoji": "🟡", "texto": "Risco moderado"},
    "VERDE": {"cor": "#22C55E", "emoji": "🟢", "texto": "Baixo risco"},
}
ALERT_COLUMNS = ["data_hora", "bairro", "nivel", "probabilidade_pct", "chuva_prevista_6h_mm",
                 "chuva_24h_mm", "recomendacao", "origem_dados"]


def normalize(text: str) -> str:
    """Minúsculas e sem acentos (para busca de bairros)."""
    nfkd = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in nfkd if not unicodedata.combining(c)).lower().strip()


def now_local() -> datetime:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo(config.TIMEZONE))
    except Exception:
        return datetime.utcnow()


def classify(prob_pct, t_amarelo: float, t_vermelho: float):
    prob = np.asarray(prob_pct, dtype=float)
    return np.select([prob >= t_vermelho, prob >= t_amarelo], ["VERMELHO", "AMARELO"], "VERDE")


def assemble_frame(regions: pd.DataFrame, weather: pd.DataFrame, levels: pd.DataFrame) -> pd.DataFrame:
    frame = regions.merge(weather.reset_index(), on="bairro", how="left")
    frame = frame.merge(levels, on="bairro", how="left")
    for col in ["chuva_1h", "chuva_24h", "previsao_6h"]:
        frame[col] = frame[col].fillna(0.0)
    frame["nivel_rio"] = frame["nivel_rio"].fillna(0.25)
    frame["fonte_rio"] = frame["fonte_rio"].fillna("SIMULADO")
    return frame


def score(frame: pd.DataFrame, tm: TrainedModel, t_amarelo: float, t_vermelho: float) -> pd.DataFrame:
    out = frame.copy()
    out["prob"] = predict_proba(tm, out)
    out["nivel"] = classify(out["prob"], t_amarelo, t_vermelho)
    out["cor"] = out["nivel"].map(lambda n: LEVEL_META[n]["cor"])
    return out.sort_values("prob", ascending=False).reset_index(drop=True)


def recommendation(nivel: str) -> str:
    return {
        "VERMELHO": ("Evite deslocamentos pela região, não atravesse ruas alagadas, afaste-se de "
                     "córregos e encostas, suba objetos e documentos para locais altos e siga "
                     "as orientações da Defesa Civil (199) e dos Bombeiros (193)."),
        "AMARELO": ("Atenção: evite áreas baixas e margens de córregos, redobre o cuidado ao "
                    "dirigir, mantenha celular carregado e acompanhe os avisos oficiais."),
        "VERDE": "Sem ação especial. Continue acompanhando as atualizações.",
    }[nivel]


def counts(scored: pd.DataFrame) -> dict:
    vc = scored["nivel"].value_counts()
    return {"total": len(scored), **{lv: int(vc.get(lv, 0)) for lv in LEVELS}}


# ---------------------------------------------------------------- alertas
def load_alert_history() -> pd.DataFrame:
    if config.ALERTAS_CSV.exists():
        try:
            df = pd.read_csv(config.ALERTAS_CSV)
            if set(ALERT_COLUMNS).issubset(df.columns):
                return df[ALERT_COLUMNS]
        except Exception:
            pass
    return pd.DataFrame(columns=ALERT_COLUMNS)


def save_alert_history(df: pd.DataFrame) -> None:
    try:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.ALERTAS_CSV, index=False)
    except OSError:
        pass  # sistemas de arquivo somente-leitura: histórico fica só na sessão


def register_alerts(history: pd.DataFrame, scored: pd.DataFrame, origem: str,
                    min_gap_min: int = 30) -> tuple[pd.DataFrame, int]:
    """Acrescenta ao histórico um alerta por região VERMELHA (evita repetir em <30 min)."""
    now = now_local()
    new_rows = []
    for _, r in scored[scored["nivel"] == "VERMELHO"].iterrows():
        prev = history[history["bairro"] == r["bairro"]]
        if not prev.empty:
            last = pd.to_datetime(prev["data_hora"].iloc[-1], errors="coerce")
            if pd.notna(last):
                last = last.tz_localize(None) if last.tzinfo else last
                if (now.replace(tzinfo=None) - last).total_seconds() < min_gap_min * 60:
                    continue
        new_rows.append({
            "data_hora": now.strftime("%Y-%m-%d %H:%M:%S"), "bairro": r["bairro"],
            "nivel": r["nivel"], "probabilidade_pct": round(float(r["prob"]), 1),
            "chuva_prevista_6h_mm": round(float(r["previsao_6h"]), 1),
            "chuva_24h_mm": round(float(r["chuva_24h"]), 1),
            "recomendacao": recommendation("VERMELHO"), "origem_dados": origem,
        })
    if not new_rows:
        return history, 0
    out = pd.concat([history, pd.DataFrame(new_rows)], ignore_index=True)
    save_alert_history(out)
    return out, len(new_rows)


# ---------------------------------------------------------------- simulador
def scenario_frame(regions: pd.DataFrame, intensidade_mm_h: float, duracao_h: float,
                   chuva_previa_24h: float = 0.0, extra_rio: float = 0.0) -> pd.DataFrame:
    """Cenário: chuva constante de 'intensidade' mm/h durante 'duracao' horas."""
    f = regions.copy()
    f["chuva_1h"] = float(intensidade_mm_h)
    f["chuva_24h"] = min(chuva_previa_24h + intensidade_mm_h * duracao_h, 400.0)
    f["previsao_6h"] = float(intensidade_mm_h) * min(duracao_h, 6)
    f["nivel_rio"] = np.clip(
        simulate_river_level(f["chuva_1h"], f["chuva_24h"], f["dist_rio_km"], 0.0) + extra_rio,
        0, 1.4)
    f["fonte_rio"] = "SIMULADO (cenário)"
    return f


def sensitivity_curve(tm: TrainedModel, region_row: pd.Series, duracao_h: float,
                      chuva_previa_24h: float, max_mm_h: int = 100) -> pd.DataFrame:
    """Probabilidade de uma região para intensidades de 0 a max_mm_h."""
    xs = np.arange(0, max_mm_h + 1, 2)
    rows = pd.DataFrame([region_row] * len(xs)).reset_index(drop=True)
    f = scenario_frame(rows.assign(), 0, duracao_h, chuva_previa_24h)
    f["chuva_1h"] = xs.astype(float)
    f["chuva_24h"] = np.minimum(chuva_previa_24h + xs * duracao_h, 400.0)
    f["previsao_6h"] = xs * min(duracao_h, 6)
    f["nivel_rio"] = np.clip(simulate_river_level(f["chuva_1h"], f["chuva_24h"], f["dist_rio_km"], 0.0), 0, 1.4)
    return pd.DataFrame({"intensidade": xs, "prob": predict_proba(tm, f)})
