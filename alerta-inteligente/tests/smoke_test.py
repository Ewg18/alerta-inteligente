"""Teste rápido do núcleo (sem Streamlit): python tests/smoke_test.py"""
import pathlib, sys, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
from floodai import config, model as M, pipeline as P, regions as R, sensors as S, weather as W

tmp = pathlib.Path(tempfile.mkdtemp())
config.DATA_DIR, config.BAIRROS_CUSTOM, config.ALERTAS_CSV = tmp, tmp / "c.csv", tmp / "a.csv"

regs = R.load_regions(); assert len(regs) >= 10
tm = M.train(*M.load_training_data()); assert tm.metrics["AUC (ROC)"] > 0.8

wr = W.simulate_weather(list(regs.bairro), seed=4)
fr = P.assemble_frame(regs, wr.features, S.read_levels(regs, wr.features, 4))
sc = P.score(fr, tm, 30, 60); assert sc["prob"].between(0, 100).all()

# mais chuva nunca reduz o risco (restrição monotônica)
p = [P.score(P.scenario_frame(regs, i, 3, 10), tm, 30, 60)["prob"].mean() for i in (0, 10, 30, 60)]
assert p == sorted(p), p

# parser Open-Meteo com resposta fictícia
now = pd.Timestamp("2026-01-10 12:00"); idx = pd.date_range("2026-01-09", periods=72, freq="h")
v = np.zeros(72); v[36] = 7
t, vals = W.parse_open_meteo([{"hourly": {"time": [x.isoformat() for x in idx], "precipitation": list(v)}}], now)
assert W.features_from_series(t, vals, now)[0][0][0] == 7

hist, n = P.register_alerts(P.load_alert_history(), sc, "teste"); assert n == (sc.nivel == "VERMELHO").sum()
assert P.register_alerts(hist, sc, "teste")[1] == 0   # sem repetição em 30 min
assert R.add_region("Região Teste", -23.5, -46.6, 900, 740, .5, .6, 1, 2)[0]
assert not R.add_region("Região Teste", -23.5, -46.6, 900, 740, .5, .6, 1, 2)[0]
assert R.remove_custom_region("Região Teste")[0]
print("✅ Todos os testes do núcleo passaram. AUC =", round(tm.metrics["AUC (ROC)"], 3))
