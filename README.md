# Agente_previsao_soja

Sistema multi-agente para previsão de produtividade de soja: um agente coleta os
dados, outro ajusta uma regressão linear com chuva e temperatura, e o terceiro
escreve o relatório.

> É um exemplo didático. A tabela tem só quatro registros de exemplo, então os
> números não servem para decidir nada no campo.

## Arquivos

- `Sistema_Multi_Agente_para_Previsão_de_Produtividade_de_Soja.ipynb`: o sistema completo, com Google ADK, para rodar no Colab.
- `previsao_soja/core.py`: a mesma lógica, sem o ADK, para poder ser testada.
- `tests/`: testes.

A produtividade é calculada em toneladas por hectare (t/ha) e mostrada também em
sacas de 60 kg por hectare (sc/ha).

## Testes

```bash
pip install pytest pandas scikit-learn
pytest -q
```
