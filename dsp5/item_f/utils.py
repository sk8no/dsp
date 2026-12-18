"""Seleção dos intervalos RR dentro da faixa média ± 2 desvios-padrão."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator


def selecionar_faixa_desvios(valores, quantidade_desvios=2):
    """Seleciona os valores dentro da faixa média ± k desvios-padrão.

    A média e o desvio-padrão (amostral, divisão por N - 1) são calculados
    sobre todos os valores do registro. A regra é puramente estatística: ela
    remove batimentos ectópicos, mas também variações fisiológicas extremas,
    e o próprio valor atípico infla o desvio-padrão e alarga a faixa.

    Args:
        valores: Vetor dos intervalos RR, em milissegundos.
        quantidade_desvios: Número k de desvios-padrão da faixa.

    Returns:
        Tupla com a máscara booleana dos valores selecionados (estritamente
        dentro da faixa), a média e o desvio-padrão usados.
    """
    valores = np.asarray(valores, dtype=float)
    media = np.mean(valores)
    desvio = np.std(valores, ddof=1)
    dentro = (valores > media - quantidade_desvios * desvio) & (
        valores < media + quantidade_desvios * desvio
    )
    return dentro, media, desvio


def resumir_selecao(series, quantidade_desvios=2):
    """Aplica a seleção a cada série e resume os limites e as quantidades.

    Args:
        series: Dicionário de nome da série para tupla (tempos_s, valores_ms).
        quantidade_desvios: Número k de desvios-padrão da faixa.

    Returns:
        Tupla com o DataFrame de resumo (uma linha por série) e um dicionário
        de nome da série para a máscara de selecionados.
    """
    linhas = []
    mascaras = {}
    for nome, (_, valores) in series.items():
        valores = np.asarray(valores, dtype=float)
        dentro, media, desvio = selecionar_faixa_desvios(valores, quantidade_desvios)
        mascaras[nome] = dentro
        linhas.append(
            {
                "Sinal": nome,
                "Media_ms": media,
                "DesvioPadrao_ms": desvio,
                "LimiteInferior_ms": media - quantidade_desvios * desvio,
                "LimiteSuperior_ms": media + quantidade_desvios * desvio,
                "Selecionados": int(dentro.sum()),
                "Removidos": int((~dentro).sum()),
                "MediaSelecionados_ms": np.mean(valores[dentro]),
                "DesvioPadraoSelecionados_ms": np.std(valores[dentro], ddof=1),
            }
        )
    return pd.DataFrame(linhas), mascaras


def plotar_selecao(series, mascaras, resumo, quantidade_desvios, arquivo):
    """Salva o gráfico da faixa de seleção e dos valores removidos.

    Args:
        series: Dicionário de nome da série para tupla (tempos_s, valores_ms).
        mascaras: Dicionário de nome da série para máscara de selecionados.
        resumo: DataFrame retornado por ``resumir_selecao``.
        quantidade_desvios: Número k de desvios-padrão da faixa.
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    fig, eixos = plt.subplots(len(series), 1, figsize=(11, 3.8 * len(series)),
                              sharex=True, sharey=True, constrained_layout=True)
    eixos = np.atleast_1d(eixos)
    for eixo, (nome, (tempos, valores)) in zip(eixos, series.items()):
        tempos = np.asarray(tempos, dtype=float)
        valores = np.asarray(valores, dtype=float)
        dentro = mascaras[nome]
        linha = resumo.loc[resumo["Sinal"] == nome].iloc[0]
        eixo.axhspan(linha["LimiteInferior_ms"], linha["LimiteSuperior_ms"],
                     color="tab:green", alpha=0.12, label=f"faixa M ± {quantidade_desvios}σ")
        eixo.axhline(linha["Media_ms"], color="tab:green", linewidth=0.8,
                     label=f"M = {linha['Media_ms']:.1f} ms")
        eixo.plot(tempos, valores, color="tab:gray", linewidth=0.6)
        eixo.plot(tempos[dentro], valores[dentro], ".", color="tab:blue", markersize=4,
                  label=f"selecionados ({dentro.sum()})")
        eixo.plot(tempos[~dentro], valores[~dentro], "o", color="tab:red", markersize=6,
                  label=f"removidos ({(~dentro).sum()})")
        eixo.set_title(
            f"RR {nome}: σ = {linha['DesvioPadrao_ms']:.1f} ms, faixa de "
            f"{linha['LimiteInferior_ms']:.0f} a {linha['LimiteSuperior_ms']:.0f} ms",
            loc="left", fontsize=10,
        )
        eixo.set_ylabel("Intervalo RR (ms)")
        eixo.legend(loc="lower right", fontsize=8, ncol=4)
        eixo.grid(True, alpha=0.3)
    eixos[-1].set_xlabel("Tempo (s)")
    eixos[-1].xaxis.set_major_locator(MultipleLocator(30))
    fig.suptitle(f"Seleção dos intervalos RR na faixa M ± {quantidade_desvios}σ")
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig
