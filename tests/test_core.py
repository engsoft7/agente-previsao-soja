import json
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from previsao_soja.core import (
    coletar,
    dados_exemplo,
    formatar_relatorio,
    prever,
)


def test_coletar_municipio_e_safra():
    df = dados_exemplo()
    s = coletar(df, "Santarem", 2024)
    assert len(s) == 1
    assert s.iloc[0]["ano_safra"] == 2024
    assert s.iloc[0]["municipio"] == "Santarem"


def test_coletar_fallback_ultimos_dois():
    df = dados_exemplo()
    s = coletar(df, "Paragominas", 1999)  # safra inexistente
    assert len(s) == 2
    assert set(s["municipio"]) == {"Paragominas"}


def test_coletar_municipio_inexistente_vazio():
    df = dados_exemplo()
    s = coletar(df, "Belem", 2024)
    assert s.empty


def test_prever_retorna_valor_plausivel():
    df = dados_exemplo()
    sub = coletar(df, "Santarem", 2024)
    # com uma linha só o modelo ajusta exatamente o valor observado
    pred = prever(df[df["municipio"] == "Santarem"])
    assert isinstance(pred, float)
    assert 2.0 <= pred <= 4.5


def test_prever_sem_dados_erro():
    with pytest.raises(ValueError):
        prever(pd.DataFrame(columns=["chuva_media", "temp_media", "produtividade_soja"]))


def test_formatar_relatorio():
    txt = formatar_relatorio("Santarem", 2024, 3.14159)
    assert "Santarem/2024" in txt
    assert "3.14 t/ha" in txt
    assert "52.4 sc/ha" in txt  # 3141,59 kg em sacas de 60 kg


def test_prever_uma_safra_usa_todos_os_registros_no_treino():
    df = dados_exemplo()
    alvo = coletar(df, "Santarem", 2024)
    observado = alvo.iloc[0]["produtividade_soja"]
    assert prever(alvo) == pytest.approx(observado)      # treino com 1 linha: só repete
    assert prever(alvo, treino=df) == pytest.approx(3.1)


def test_notebook_da_o_mesmo_relatorio_que_o_modulo(tmp_path, monkeypatch, capsys):
    """Roda a célula principal com um Google ADK de mentira."""

    class Agent:
        def __init__(self, name, tools=None, sub_agents=None):
            self.name, self.tools, self.sub_agents = name, tools, sub_agents

    agentes = types.ModuleType("google.adk.agents")
    agentes.Agent = agentes.SequentialAgent = Agent
    for nome in ("google", "google.adk"):
        monkeypatch.setitem(sys.modules, nome, types.ModuleType(nome))
    monkeypatch.setitem(sys.modules, "google.adk.agents", agentes)
    monkeypatch.chdir(tmp_path)

    caminho = next(Path(__file__).parent.parent.glob("*.ipynb"))
    celula = json.loads(caminho.read_text(encoding="utf-8"))["cells"][2]
    exec("".join(celula["source"]), {"__name__": "notebook"})

    df = dados_exemplo()
    saida = capsys.readouterr().out
    for municipio, safra in (("Santarem", 2024), ("Paragominas", 2023)):
        pred = prever(coletar(df, municipio, safra), treino=df)
        assert formatar_relatorio(municipio, safra, pred).upper() in saida
