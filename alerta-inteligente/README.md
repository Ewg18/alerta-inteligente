# 🌧️ ALERTA INTELIGENTE
Sistema de previsão e monitoramento de enchentes com Inteligência Artificial (Python + Streamlit).

> ⚠️ **Protótipo educacional.** Sem dados reais de enchentes carregados, o modelo é treinado com um
> **histórico simulado** e o nível dos rios é **simulado**. Tudo que for simulado aparece identificado
> no painel. Não use como alerta oficial; em emergências siga a **Defesa Civil (199)** e os **Bombeiros (193)**.
> Os atributos dos bairros em `data/bairros_exemplo.csv` são **valores ilustrativos**: substitua por dados oficiais.

## O que o sistema faz
| Etapa | Implementação |
|---|---|
| 1. Coleta | `floodai/weather.py` (API **Open-Meteo**, sem chave; fallback simulado), `floodai/sensors.py` (rio: CSV/API/simulado), `floodai/regions.py` |
| 2. Análise | `floodai/model.py` – `HistGradientBoostingClassifier` (scikit-learn), treinado ao abrir o app |
| 3. Risco | VERDE / AMARELO / VERMELHO + % (limiares ajustáveis na barra lateral) |
| 4. Mapa | Folium: círculos coloridos, nome do bairro, popup com detalhes |
| 5. Alertas | Painel de alertas + histórico (CSV baixável) com bairro, nível, %, chuva prevista e recomendação |

Extras: busca de bairro, botão de atualizar, previsão de chuva, simulador de chuva (com curva de
sensibilidade), explicação "por que está em risco?", cadastro/remoção de regiões, painel do modelo.

## Executar localmente
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python tests/smoke_test.py                              # teste rápido do núcleo
streamlit run app.py
```

## Publicar online (Streamlit Community Cloud – gratuito)
1. Crie um repositório no GitHub e envie **todos** os arquivos desta pasta (`app.py`, `requirements.txt`, `floodai/`, `data/`, `.streamlit/`).
2. Acesse https://share.streamlit.io e entre com o GitHub.
3. **Create app** → escolha o repositório, branch `main` e *Main file path* = `app.py`.
4. Clique em **Deploy**. Em poucos minutos você recebe um link público (funciona no celular).

Alternativas: Hugging Face Spaces (SDK Streamlit) ou Render/Railway (`streamlit run app.py --server.port $PORT --server.address 0.0.0.0`).

## Conectar dados reais (já preparado)
* **Histórico para treino:** crie `data/historico_enchentes.csv` (modelo em `data/modelos/`). Colunas:
  `chuva_1h, chuva_24h, previsao_6h, nivel_rio, elevacao_m, drenagem, impermeabilizacao, dist_rio_km, enchentes_hist, alagou (0/1)`.
  Com ≥200 linhas e as duas classes, o app passa a treinar com **dados reais** e o selo muda sozinho.
* **Sensores de rio:** crie `data/sensores.csv` (`bairro,nivel_rio`, onde 1.0 = cota de transbordamento) ou implemente `HTTPSensorProvider.read()` em `floodai/sensors.py`. Regiões sem leitura continuam simuladas (e rotuladas).
* **Outras APIs de clima:** troque/adicione funções em `floodai/weather.py` mantendo as colunas `chuva_1h`, `chuva_24h`, `previsao_6h`.
* **Polígonos reais dos bairros:** em `floodai/viz.py`, substitua `folium.Circle` por `folium.GeoJson`.
* **Outra cidade:** edite `floodai/config.py` e `data/bairros_exemplo.csv`.

## Limitações
* Regiões cadastradas e histórico de alertas ficam em arquivos CSV; no Streamlit Cloud o disco é **temporário** (zera ao reiniciar). Para persistência use Supabase, Google Sheets ou outro banco.
* Open-Meteo é um modelo meteorológico (não pluviômetro local) e é gratuito para uso não comercial, com atribuição (CC BY 4.0).
* As métricas do modelo (AUC etc.) com histórico simulado só mostram que ele aprendeu a regra simulada, **não** a qualidade em enchentes reais.
