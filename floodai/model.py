"""Modelo de Machine Learning (scikit-learn) para probabilidade de alagamento.

* Se existir data/historico_enchentes.csv (colunas FEATURES + "alagou"), treina com DADOS REAIS.
* Caso contrário treina com um histórico SIMULADO – sempre identificado como tal.

Usa HistGradientBoostingClassifier com restrições monotônicas: mais chuva / rio mais alto /
pior drenagem nunca diminuem o risco (comportamento coerente no simulador de chuva).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, brier_score_loss, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

from . import config
from .sensors import simulate_river_level

FEATURES = ["chuva_1h", "chuva_24h", "previsao_6h", "nivel_rio", "elevacao_m",
            "drenagem", "impermeabilizacao", "dist_rio_km", "enchentes_hist"]
#            +          +             +              +           -           -
#            +                    -            +
MONOTONIC = [1, 1, 1, 1, -1, -1, 1, -1, 1]

FEATURE_LABELS = {
    "chuva_1h": "Chuva na última hora",
    "chuva_24h": "Chuva acumulada (24 h)",
    "previsao_6h": "Previsão de chuva (6 h)",
    "nivel_rio": "Nível do rio/córrego",
    "elevacao_m": "Altitude",
    "drenagem": "Capacidade de drenagem",
    "impermeabilizacao": "Solo impermeabilizado",
    "dist_rio_km": "Distância do rio",
    "enchentes_hist": "Histórico de enchentes",
}


@dataclass
class TrainedModel:
    model: HistGradientBoostingClassifier
    metrics: dict
    importances: pd.Series
    reference: dict
    data_origin: str          # "simulado" | "real"
    n_samples: int
    base_rate: float


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def generate_synthetic_history(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    """HISTÓRICO SIMULADO: eventos de chuva fictícios + regra hidrológica simplificada + ruído.

    Serve apenas para demonstrar o pipeline de ML. NÃO representa enchentes reais.
    """
    rng = np.random.default_rng(seed)
    heavy = rng.random(n) < 0.30
    r1 = np.where(heavy, rng.gamma(2.0, 9.0, n), rng.exponential(3.0, n)).clip(0, 110)
    r24 = (r1 * rng.uniform(1, 6, n) + rng.exponential(12, n)).clip(0, 350)
    f6 = (r1 * rng.uniform(0, 4, n) + rng.exponential(4, n)).clip(0, 200)
    elev = rng.uniform(715, 800, n)
    drain = rng.uniform(0.25, 0.95, n)
    imp = rng.uniform(0.25, 0.95, n)
    dist = rng.uniform(0.2, 5.0, n)
    hist = np.clip(rng.poisson(1.0 + 4.0 * (1 - drain) * (1 - dist / 6)), 0, 10)
    rio = simulate_river_level(r1, r24, dist, rng.normal(0, 0.05, n))

    z = (-5.5 + 0.06 * r1 + 0.02 * r24 + 0.035 * f6 + 2.5 * rio
         - 0.015 * (elev - 750) + 2.2 * (1 - drain) + 1.6 * imp
         - 0.35 * dist + 0.12 * hist)
    alagou = (rng.random(n) < _sigmoid(z)).astype(int)
    return pd.DataFrame({
        "chuva_1h": r1, "chuva_24h": r24, "previsao_6h": f6, "nivel_rio": rio,
        "elevacao_m": elev, "drenagem": drain, "impermeabilizacao": imp,
        "dist_rio_km": dist, "enchentes_hist": hist, "alagou": alagou,
    })


def load_training_data() -> tuple[pd.DataFrame, str]:
    """Usa histórico REAL se o arquivo existir e for válido; senão, SIMULADO."""
    path = config.HISTORICO_REAL_CSV
    if path.exists():
        try:
            df = pd.read_csv(path)
            missing = [c for c in FEATURES + ["alagou"] if c not in df.columns]
            if not missing and len(df) >= 200 and df["alagou"].nunique() == 2:
                return df[FEATURES + ["alagou"]].dropna(), "real"
        except Exception:
            pass
    return generate_synthetic_history(), "simulado"


def train(df: pd.DataFrame, origin: str, seed: int = 7) -> TrainedModel:
    X, y = df[FEATURES], df["alagou"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    model = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.06, max_iter=250, l2_regularization=1.0,
        monotonic_cst=MONOTONIC, random_state=seed)
    model.fit(X_tr, y_tr)

    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = {
        "AUC (ROC)": float(roc_auc_score(y_te, proba)),
        "Acurácia": float(accuracy_score(y_te, pred)),
        "Recall (enchentes detectadas)": float(recall_score(y_te, pred)),
        "Brier (menor = melhor)": float(brier_score_loss(y_te, proba)),
        "Amostras de teste": int(len(y_te)),
    }
    imp = permutation_importance(model, X_te, y_te, scoring="roc_auc",
                                 n_repeats=3, random_state=seed)
    importances = pd.Series(imp.importances_mean, index=FEATURES).clip(lower=0)
    importances = (importances / importances.sum()).sort_values(ascending=False)

    reference = X.median().to_dict()
    reference.update({"chuva_1h": 0.0, "chuva_24h": 0.0, "previsao_6h": 0.0, "nivel_rio": 0.25})
    return TrainedModel(model, metrics, importances, reference, origin, len(df), float(y.mean()))


def predict_proba(tm: TrainedModel, frame: pd.DataFrame) -> np.ndarray:
    """Probabilidade de alagamento em % (0–100)."""
    return tm.model.predict_proba(frame[FEATURES].astype(float))[:, 1] * 100.0


def describe_factor(feature: str, v: float) -> str:
    return {
        "chuva_1h": f"{v:.1f} mm de chuva na última hora",
        "chuva_24h": f"{v:.0f} mm acumulados nas últimas 24 h",
        "previsao_6h": f"{v:.0f} mm previstos para as próximas 6 h",
        "nivel_rio": f"rio/córrego a {v * 100:.0f}% da cota de transbordamento",
        "elevacao_m": f"altitude de {v:.0f} m",
        "drenagem": f"índice de drenagem {v * 100:.0f}% (maior = melhor)",
        "impermeabilizacao": f"{v * 100:.0f}% do solo impermeabilizado",
        "dist_rio_km": f"{v:.1f} km do rio/córrego mais próximo",
        "enchentes_hist": f"{int(round(v))} enchentes registradas em 10 anos",
    }[feature]


def explain(tm: TrainedModel, row: pd.Series) -> pd.DataFrame:
    """Contribuição de cada fator para o risco, em pontos percentuais.

    Média de dois efeitos: (a) quanto o risco cairia se o fator fosse "neutro" e
    (b) quanto ele subiria se só esse fator saísse da condição neutra. Neutro = tempo seco,
    rio normal e características medianas. Valor positivo = o fator AUMENTA o risco.
    (A média evita que as contribuições "sumam" quando o risco já está saturado em ~100%.)
    """
    x = row[FEATURES].astype(float)
    ref = pd.Series({f: tm.reference[f] for f in FEATURES}, dtype=float)
    rows = [x, ref]
    for f in FEATURES:
        v = x.copy()
        v[f] = ref[f]                 # tira o fator da situação atual
        rows.append(v)
    for f in FEATURES:
        v = ref.copy()
        v[f] = x[f]                   # coloca só o fator na situação neutra
        rows.append(v)
    p = tm.model.predict_proba(pd.DataFrame(rows, columns=FEATURES))[:, 1] * 100
    n = len(FEATURES)
    p_x, p_ref = p[0], p[1]
    drop = p_x - p[2:2 + n]
    add = p[2 + n:] - p_ref
    out = pd.DataFrame({
        "fator": [FEATURE_LABELS[f] for f in FEATURES],
        "feature": FEATURES,
        "valor": [x[f] for f in FEATURES],
        "contribuicao_pp": (drop + add) / 2.0,
    })
    out["descricao"] = [describe_factor(f, v) for f, v in zip(out["feature"], out["valor"])]
    return out.sort_values("contribuicao_pp", ascending=False).reset_index(drop=True)
