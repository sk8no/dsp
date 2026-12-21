"""Exercício 5: análise do ECG, todos os passos de uma vez (sem interface).

Os passos estão em ``analise.py`` (a mesma ordem do menu da interface). Aqui só se
escolhe o arquivo e os parâmetros, roda tudo, grava figuras e tabelas nas pastas
item_a ... item_g e abre as figuras no fim.

Se existir o arquivo de sessão (ECG_XYZ.sessao.json, ao lado dos dados), a descrição,
os parâmetros e as decisões manuais de rejeição vêm dele; os valores abaixo só valem
para um registro aberto pela primeira vez.
"""

from pathlib import Path

import matplotlib.pyplot as plt

from analise import Analise, Parametros, caminho_sessao

pasta = Path(__file__).parent
arquivo = pasta.parent / "dados" / "ECG_XYZ.txt"   # arquivos de entrada ficam em DSP/dados

if caminho_sessao(arquivo).exists():
    analise = Analise.abrir(arquivo)
else:
    analise = Analise(arquivo, Parametros(
        canais=["X", "Y", "Z"],   # os 3 do Frank, ou só um (ex.: ["Y"]; a cinta tem 1)
        rede_frequencia="auto",   # "auto" (usa o diagnóstico), 50, 60 ou None (sem filtro)
        lms_tau=1.0,              # constante de tempo da adaptação do LMS (s): mu = 1 / (tau·fs)
    ), descricao="Dados do professor (exercício 5)")

analise.rodar_tudo()
analise.salvar(pasta)             # figuras e tabelas em item_a ... item_g, e a sessão
plt.show()
