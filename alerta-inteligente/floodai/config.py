"""Configurações centrais do projeto. Edite aqui para adaptar a outra cidade."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

BAIRROS_BASE = DATA_DIR / "bairros_exemplo.csv"          # regiões iniciais (EXEMPLO)
BAIRROS_CUSTOM = DATA_DIR / "bairros_cadastrados.csv"    # regiões cadastradas no app
SENSORES_CSV = DATA_DIR / "sensores.csv"                 # (opcional) leituras reais de sensores
HISTORICO_REAL_CSV = DATA_DIR / "historico_enchentes.csv"  # (opcional) histórico real p/ treino
ALERTAS_CSV = DATA_DIR / "historico_alertas.csv"         # histórico de alertas gerados

CITY_NAME = "São Paulo (dados de exemplo)"
CITY_CENTER = (-23.5900, -46.6400)
DEFAULT_ZOOM = 11
TIMEZONE = "America/Sao_Paulo"

# Limiares de classificação (em % de probabilidade estimada pelo modelo)
LIMIAR_AMARELO = 30.0
LIMIAR_VERMELHO = 60.0
