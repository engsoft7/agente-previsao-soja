"""Núcleo testável do sistema de previsão de produtividade da soja.

A lógica de coleta e de modelagem foi extraída do notebook para funções puras,
sem dependência do Google ADK, de modo que possam ser importadas e testadas.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LinearRegression

FEATURES = ["chuva_media", "temp_media"]
ALVO = "produtividade_soja"  # em t/ha
KG_POR_SACA = 60


def dados_exemplo() -> pd.DataFrame:
    """Conjunto de exemplo usado no notebook."""
    return pd.DataFrame(
        {
            "municipio": ["Santarem", "Santarem", "Paragominas", "Paragominas"],
            "ano_safra": [2023, 2024, 2023, 2024],
            "chuva_media": [1500, 1400, 1600, 1700],
            "temp_media": [27, 28, 26, 27],
            "tipo_solo": ["argiloso", "argiloso", "arenoso", "arenoso"],
            "produtividade_soja": [3.2, 3.0, 2.8, 3.1],
        }
    )


def coletar(df: pd.DataFrame, municipio: str, ano_safra: int) -> pd.DataFrame:
    """Filtra o município e a safra; se a safra não existir, usa os 2 últimos
    registros daquele município."""
    subset = df[(df["municipio"] == municipio) & (df["ano_safra"] == ano_safra)]
    if subset.empty:
        subset = df[df["municipio"] == municipio].tail(2)
    return subset


def prever(df: pd.DataFrame, treino: pd.DataFrame | None = None) -> float:
    """Treina uma regressão linear (chuva + temperatura) e prevê, em t/ha, a
    última linha de ``df``.

    ``treino`` são os registros usados no ajuste. Sem ele, usa o próprio ``df``;
    se ``df`` tiver uma linha só, isso apenas devolve o valor já observado.
    """
    treino = df if treino is None else treino
    if df.empty or treino.empty:
        raise ValueError("Sem dados para treinar o modelo")
    modelo = LinearRegression()
    modelo.fit(treino[FEATURES], treino[ALVO])
    return float(modelo.predict(df[FEATURES].iloc[-1:])[0])


def formatar_relatorio(municipio: str, ano_safra: int, pred: float) -> str:
    """``pred`` em t/ha; o relatório mostra também em sacas de 60 kg."""
    sacas = pred * 1000 / KG_POR_SACA
    return (
        f"Produtividade para {municipio}/{ano_safra}: "
        f"{pred:.2f} t/ha ({sacas:.1f} sc/ha)"
    )
