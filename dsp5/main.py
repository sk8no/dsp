"""Lista 2 (exercício 5): análise do ECG, todos os passos de uma vez (sem interface).

Os passos estão em ``analise.py`` (a mesma ordem do menu da interface). Nada é gravado
sem pedir:

    python main.py                                   roda tudo e mostra as figuras
    python main.py --salvar                          ... e grava em resultados/ECG_XYZ_<data-hora>/
    python main.py --salvar minha_pasta              ... e grava na pasta indicada
    python main.py --parametros ../parametros/bom.json   usa uma configuração guardada
    python main.py --arquivo ../dados/outro.txt      outro registro (padrão: dados/ECG_XYZ.txt)
    python main.py --sem-figuras                     não abre as janelas das figuras

Os resultados gravados trazem um parametros.json com os parâmetros dos passos que rodaram.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from analise import Analise, Parametros, pasta_resultados_padrao

pasta = Path(__file__).resolve().parent
args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
args.add_argument("--arquivo", type=Path, default=pasta.parent / "dados" / "ECG_XYZ.txt")
args.add_argument("--parametros", type=Path, help="arquivo de parâmetros (.json) gravado antes")
args.add_argument("--salvar", nargs="?", const="", metavar="PASTA",
                  help="grava os resultados (sem PASTA: resultados/<registro>_<data-hora>)")
args.add_argument("--sem-figuras", action="store_true")
opcoes = args.parse_args()

analise = Analise(opcoes.arquivo, Parametros(
    canais=["X", "Y", "Z"],   # os 3 do Frank, ou só um (ex.: ["Y"]; a cinta tem 1)
    rede_frequencia="auto",   # "auto" (usa o diagnóstico), 50, 60 ou None (sem filtro)
    lms_tau=1.0,              # constante de tempo da adaptação do LMS (s): mu = 1 / (tau·fs)
), descricao="Dados do professor (exercício 5)")
if opcoes.parametros:
    analise.carregar_parametros(opcoes.parametros)

analise.rodar_tudo()
if opcoes.salvar is not None:
    destino = Path(opcoes.salvar) if opcoes.salvar else pasta_resultados_padrao(analise.arquivo.stem)
    analise.salvar(destino)
    print(f"\nResultados gravados em {destino}")
if not opcoes.sem_figuras:
    plt.show()
