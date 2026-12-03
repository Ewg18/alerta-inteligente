"""Nível dos rios/córregos: interface pronta para sensores físicos.

Valor padrão do nível = (nível atual) / (cota de transbordamento):
0.0 = rio seco, 1.0 = no limite de transbordar, >1.0 = transbordando.

Hoje: usa data/sensores.csv se existir (bairro,nivel_rio); caso contrário, SIMULA.
Para conectar sensores reais, implemente HTTPSensorProvider.read().
"""
from __future__ import annotations

import zlib
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from . import config


def simulate_river_level(chuva_1h, chuva_24h, dist_rio_km, noise=0.0):
    """Modelo SIMULADO simples: rio sobe com a chuva e é mais sensível perto do rio."""
    chuva_1h = np.asarray(chuva_1h, dtype=float)
    chuva_24h = np.asarray(chuva_24h, dtype=float)
    dist = np.asarray(dist_rio_km, dtype=float)
    base = 0.18 + 0.0028 * chuva_24h + 0.006 * chuva_1h
    proximidade = np.clip(1.1 - 0.12 * dist, 0.6, 1.1)
    return np.clip(base * proximidade + noise, 0.0, 1.4)


class SensorProvider(ABC):
    name: str = "base"

    @abstractmethod
    def read(self, regions: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
        """Retorna DataFrame com colunas: bairro, nivel_rio, fonte_rio."""


class SimulatedSensorProvider(SensorProvider):
    name = "SIMULADO"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def read(self, regions, weather):
        rows = []
        for _, r in regions.iterrows():
            rng = np.random.default_rng(self.seed + zlib.crc32(r["bairro"].encode()) % 10_000)
            w = weather.loc[r["bairro"]]
            level = float(simulate_river_level(
                w["chuva_1h"], w["chuva_24h"], r["dist_rio_km"], rng.normal(0, 0.04)))
            rows.append({"bairro": r["bairro"], "nivel_rio": level, "fonte_rio": "SIMULADO"})
        return pd.DataFrame(rows)


class CSVSensorProvider(SensorProvider):
    """Lê data/sensores.csv com colunas: bairro, nivel_rio."""
    name = "CSV de sensores"

    def __init__(self, path=config.SENSORES_CSV):
        self.path = path

    def available(self) -> bool:
        return self.path.exists()

    def read(self, regions, weather):
        df = pd.read_csv(self.path)
        if not {"bairro", "nivel_rio"}.issubset(df.columns):
            raise ValueError("sensores.csv precisa das colunas: bairro, nivel_rio")
        df = df[["bairro", "nivel_rio"]].dropna().drop_duplicates("bairro", keep="last")
        df["fonte_rio"] = "SENSOR (CSV)"
        return df


class HTTPSensorProvider(SensorProvider):
    """GANCHO para sensores reais (API de telemetria, CEMADEN, etc.).

    Implemente read() chamando sua API e devolvendo bairro, nivel_rio, fonte_rio.
    """
    name = "API de sensores"

    def __init__(self, url: str, token: str | None = None):
        self.url, self.token = url, token

    def read(self, regions, weather):  # pragma: no cover
        raise NotImplementedError("Implemente a chamada à API do seu sensor aqui.")


def read_levels(regions: pd.DataFrame, weather: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Sensores reais (quando houver) têm prioridade; o restante é simulado."""
    levels = SimulatedSensorProvider(seed).read(regions, weather).set_index("bairro")
    csv = CSVSensorProvider()
    if csv.available():
        try:
            real = csv.read(regions, weather).set_index("bairro")
            real = real[real.index.isin(levels.index)]
            levels.loc[real.index, "nivel_rio"] = real["nivel_rio"]
            levels.loc[real.index, "fonte_rio"] = real["fonte_rio"]
        except Exception:
            pass
    return levels.reset_index()
