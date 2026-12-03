"""Carregamento, cadastro e remoção de regiões (bairros)."""
from __future__ import annotations

import pandas as pd

from . import config

REGION_COLUMNS = [
    "bairro", "lat", "lon", "raio_m", "elevacao_m", "drenagem",
    "impermeabilizacao", "dist_rio_km", "enchentes_hist", "fonte",
]
NUMERIC = ["lat", "lon", "raio_m", "elevacao_m", "drenagem",
           "impermeabilizacao", "dist_rio_km", "enchentes_hist"]


def _read(path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=REGION_COLUMNS)
    try:
        df = pd.read_csv(path)
    except Exception:
        return pd.DataFrame(columns=REGION_COLUMNS)
    for col in REGION_COLUMNS:
        if col not in df.columns:
            df[col] = "" if col in ("bairro", "fonte") else 0
    return df[REGION_COLUMNS]


def load_regions() -> pd.DataFrame:
    """Regiões de exemplo + regiões cadastradas pelo usuário."""
    base = _read(config.BAIRROS_BASE)
    custom = _read(config.BAIRROS_CUSTOM)
    df = pd.concat([base, custom], ignore_index=True)
    df = df.drop_duplicates(subset="bairro", keep="last").reset_index(drop=True)
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["lat", "lon"]).reset_index(drop=True)


def add_region(nome, lat, lon, raio_m, elevacao_m, drenagem, impermeabilizacao,
               dist_rio_km, enchentes_hist) -> tuple[bool, str]:
    """Valida e salva uma nova região. Retorna (ok, mensagem)."""
    nome = (nome or "").strip()
    if not nome:
        return False, "Informe o nome da região."
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return False, "Latitude/longitude inválidas."
    existing = load_regions()
    if nome.lower() in existing["bairro"].str.lower().tolist():
        return False, f"Já existe uma região chamada “{nome}”."
    row = pd.DataFrame([{
        "bairro": nome, "lat": lat, "lon": lon, "raio_m": raio_m,
        "elevacao_m": elevacao_m, "drenagem": drenagem,
        "impermeabilizacao": impermeabilizacao, "dist_rio_km": dist_rio_km,
        "enchentes_hist": int(enchentes_hist), "fonte": "CADASTRADA pelo usuário",
    }])
    custom = pd.concat([_read(config.BAIRROS_CUSTOM), row], ignore_index=True)
    try:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        custom.to_csv(config.BAIRROS_CUSTOM, index=False)
    except OSError as exc:
        return False, f"Não foi possível salvar: {exc}"
    return True, f"Região “{nome}” cadastrada."


def remove_custom_region(nome: str) -> tuple[bool, str]:
    custom = _read(config.BAIRROS_CUSTOM)
    if nome not in custom["bairro"].tolist():
        return False, "Região não encontrada entre as cadastradas."
    custom = custom[custom["bairro"] != nome]
    custom.to_csv(config.BAIRROS_CUSTOM, index=False)
    return True, f"Região “{nome}” removida."


def custom_region_names() -> list[str]:
    return _read(config.BAIRROS_CUSTOM)["bairro"].tolist()
