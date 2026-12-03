"""Coleta de dados meteorológicos.

* Fonte real: API Open-Meteo (gratuita, sem chave) – https://open-meteo.com
* Fallback / modo demonstração: chuva SIMULADA (sempre identificada como tal).

Gera, para cada região: chuva_1h, chuva_24h (acumulado passado) e previsao_6h.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
CHUNK = 40  # máx. de coordenadas por requisição


@dataclass
class WeatherResult:
    features: pd.DataFrame        # índice = bairro; colunas chuva_1h, chuva_24h, previsao_6h
    hourly_mean: pd.DataFrame     # colunas: hora, mm, tipo ("Passado" | "Previsão")
    now: pd.Timestamp             # hora de referência (UTC, sem fuso)
    source: str
    simulated: bool
    fetched_at: str
    warning: str | None = None


def _now_utc_hour() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None).floor("h")


def features_from_series(times: pd.DatetimeIndex, values: np.ndarray, now: pd.Timestamp):
    """values: (n_locais, n_horas) em mm/h. Retorna (features[n,3], hourly_mean DataFrame)."""
    values = np.clip(np.nan_to_num(np.asarray(values, dtype=float)), 0, None)
    i0 = int(times.searchsorted(now, side="right")) - 1
    i0 = min(max(i0, 0), values.shape[1] - 1)
    r1 = values[:, i0]
    r24 = values[:, max(0, i0 - 23): i0 + 1].sum(axis=1)
    f6 = values[:, i0 + 1: i0 + 7].sum(axis=1)
    feats = np.column_stack([r1, r24, f6])

    lo, hi = max(0, i0 - 23), min(values.shape[1], i0 + 37)
    hourly = pd.DataFrame({
        "hora": times[lo:hi],
        "mm": values[:, lo:hi].mean(axis=0),
    })
    hourly["tipo"] = np.where(hourly["hora"] <= now, "Passado", "Previsão")
    return feats, hourly


def parse_open_meteo(payload, now: pd.Timestamp):
    """Converte a resposta JSON (dict ou lista de dicts) em arrays."""
    items = payload if isinstance(payload, list) else [payload]
    times = pd.to_datetime(items[0]["hourly"]["time"])
    values = np.array([
        [np.nan if v is None else v for v in it["hourly"]["precipitation"]] for it in items
    ], dtype=float)
    return times, values


def fetch_open_meteo(lats, lons, timeout: int = 15):
    all_items = []
    for i in range(0, len(lats), CHUNK):
        params = {
            "latitude": ",".join(f"{x:.4f}" for x in lats[i:i + CHUNK]),
            "longitude": ",".join(f"{x:.4f}" for x in lons[i:i + CHUNK]),
            "hourly": "precipitation",
            "past_days": 1,
            "forecast_days": 2,
            "timezone": "GMT",
        }
        resp = requests.get(OPEN_METEO_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        all_items.extend(data if isinstance(data, list) else [data])
    return all_items


def simulate_weather(names, seed: int = 0, warning: str | None = None) -> WeatherResult:
    """Chuva SIMULADA (tempestade com pico aleatório) para demonstração."""
    rng = np.random.default_rng(seed)
    now = _now_utc_hour()
    n = len(names)
    times = pd.date_range(now - pd.Timedelta(hours=47), periods=96, freq="h")
    t = np.arange(96) - 47
    peak = rng.choice([0, 2, 6, 15, 30, 50], p=[.20, .20, .20, .20, .12, .08])
    center = rng.uniform(-8, 12)
    width = rng.uniform(2.5, 6.0)
    city = peak * np.exp(-(((t - center) / width) ** 2))
    local = rng.lognormal(0, 0.25, n)[:, None]
    texture = rng.uniform(0.7, 1.3, (n, 96))
    values = city[None, :] * local * texture
    values[values < 0.1] = 0.0
    feats, hourly = features_from_series(times, values, now)
    df = pd.DataFrame(feats, columns=["chuva_1h", "chuva_24h", "previsao_6h"], index=list(names))
    df.index.name = "bairro"
    return WeatherResult(df, hourly, now, "SIMULADO (chuva fictícia)", True,
                         pd.Timestamp.now().strftime("%d/%m/%Y %H:%M"), warning)


def fetch_weather(names, lats, lons, use_real: bool = True, seed: int = 0) -> WeatherResult:
    """Tenta a Open-Meteo; se falhar (ou use_real=False) usa simulação identificada."""
    warning = None
    if use_real:
        try:
            now = _now_utc_hour()
            items = fetch_open_meteo(list(lats), list(lons))
            if len(items) != len(names):
                raise ValueError("resposta da API com número de locais inesperado")
            times, values = parse_open_meteo(items, now)
            feats, hourly = features_from_series(times, values, now)
            df = pd.DataFrame(feats, columns=["chuva_1h", "chuva_24h", "previsao_6h"],
                              index=list(names))
            df.index.name = "bairro"
            return WeatherResult(df, hourly, now, "Open-Meteo (modelo meteorológico real)",
                                 False, pd.Timestamp.now().strftime("%d/%m/%Y %H:%M"))
        except Exception as exc:  # rede, limite de uso, formato...
            warning = (f"Não foi possível consultar a Open-Meteo ({type(exc).__name__}). "
                       "Usando chuva SIMULADA no lugar.")
    return simulate_weather(names, seed, warning)
