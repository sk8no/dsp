"""Filtragem por média móvel e estatísticas da série de intervalos RR."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

from dsp_utils import resposta_frequencia   # nossa função (exercício 3): ganho |H(f)|


def filtrar_media_movel(intervalos_rr_ms, tempos_s, quantidade_termos=3):
    """Filtra a série RR por média móvel causal e corrige o atraso do filtro.

    O filtro é y[n] = (x[n] + x[n-1] + ... + x[n-N+1]) / N, com uma amostra
    por batimento. Por ser um FIR simétrico, ele atrasa (N - 1) / 2 amostras:
    a saída y[n] representa o batimento n - (N - 1) / 2. As N - 1 primeiras
    saídas são transitório (ainda não há N valores reais) e são descartadas.

    Args:
        intervalos_rr_ms: Vetor dos intervalos RR, em milissegundos.
        tempos_s: Instante associado a cada intervalo RR, em segundos.
        quantidade_termos: Número ímpar de termos da média móvel.

    Returns:
        Tupla com os valores filtrados, os instantes com o atraso corrigido e
        os instantes sem correção (quando cada saída sai do filtro).

    Raises:
        ValueError: Se a quantidade de termos não for ímpar e positiva.
    """
    if quantidade_termos < 1 or quantidade_termos % 2 == 0:
        raise ValueError("A média móvel precisa de uma quantidade ímpar de termos.")
    intervalos_rr_ms = np.asarray(intervalos_rr_ms, dtype=float)
    tempos_s = np.asarray(tempos_s, dtype=float)
    coeficientes = np.ones(quantidade_termos) / quantidade_termos
    # mode="valid" devolve só as saídas com os N termos completos; equivale a
    #   for n in range(N - 1, len(x)): y[n] = soma(x[n - N + 1 : n + 1]) / N
    filtrado = np.convolve(intervalos_rr_ms, coeficientes, mode="valid")
    atraso = (quantidade_termos - 1) // 2
    tempos_sem_correcao = tempos_s[quantidade_termos - 1:]
    # Atraso corrigido: cada saída volta para o batimento central da média,
    # o que equivale à média centrada (x[n-1] + x[n] + x[n+1]) / 3 para N = 3.
    tempos_corrigidos = tempos_s[atraso:len(tempos_s) - atraso]
    return filtrado, tempos_corrigidos, tempos_sem_correcao


def calcular_resposta_media_movel(quantidade_termos, frequencias):
    """Calcula o ganho da média móvel em função da frequência.

    Para N = 3, o ganho é |1 + 2·cos(2πf)| / 3: vale 1 em f = 0, 1/3 em
    f = 1/4 e 0 em f = 1/3 ciclo por batimento.

    Args:
        quantidade_termos: Número de termos da média móvel.
        frequencias: Frequências em ciclos por batimento (0 a 0,5).

    Returns:
        Vetor com o módulo da resposta em frequência.
    """
    coeficientes = np.ones(quantidade_termos) / quantidade_termos
    # fs = 1 amostra por batimento -> frequências em ciclos por batimento
    return resposta_frequencia(coeficientes, 1, np.asarray(frequencias))


def calcular_estatisticas(valores):
    """Calcula média, desvio-padrão, variância e valor RMS de uma série.

    O desvio-padrão e a variância são amostrais (divisão por N - 1). O RMS é
    a raiz da média dos quadrados; para o RR, cuja média é muito maior que o
    desvio-padrão, ele fica praticamente igual à média.

    Args:
        valores: Vetor de valores, em milissegundos.

    Returns:
        Dicionário com média, desvio-padrão, variância e RMS.
    """
    valores = np.asarray(valores, dtype=float)
    return {
        "Media_ms": np.mean(valores),
        "DesvioPadrao_ms": np.std(valores, ddof=1),
        "Variancia_ms2": np.var(valores, ddof=1),
        "RMS_ms": np.sqrt(np.mean(valores**2)),
    }


def calcular_estatisticas_por_janela(series, duracao_total_s=300, duracao_janela_s=60):
    """Calcula as estatísticas para o registro inteiro e para cada janela.

    Cada valor entra na janela do instante associado a ele; para o sinal
    filtrado, esse instante já deve estar com o atraso corrigido.

    Args:
        series: Dicionário de nome da série para tupla (tempos_s, valores_ms).
        duracao_total_s: Duração do registro inteiro, em segundos.
        duracao_janela_s: Duração de cada janela, em segundos.

    Returns:
        DataFrame com uma linha por série e janela, contendo o número de
        valores e as estatísticas calculadas.
    """
    janelas = [("0-5 min", 0, duracao_total_s)]
    for inicio in range(0, duracao_total_s, duracao_janela_s):
        minuto = inicio // 60
        janelas.append((f"{minuto}-{minuto + 1} min", inicio, inicio + duracao_janela_s))
    linhas = []
    for nome, (tempos, valores) in series.items():
        tempos = np.asarray(tempos, dtype=float)
        valores = np.asarray(valores, dtype=float)
        for rotulo, inicio, fim in janelas:
            selecao = (tempos >= inicio) & (tempos < fim)
            linhas.append(
                {
                    "Sinal": nome,
                    "Janela": rotulo,
                    "Quantidade": int(selecao.sum()),
                    **calcular_estatisticas(valores[selecao]),
                }
            )
    return pd.DataFrame(linhas)


def plotar_rr_filtrado(
    tempos_s,
    intervalos_rr_ms,
    filtrado,
    tempos_corrigidos,
    tempos_sem_correcao,
    quantidade_termos,
    arquivo,
    meia_largura_zoom_s=11,
):
    """Salva o gráfico do RR original e filtrado e da resposta do filtro.

    O primeiro painel mostra o registro inteiro com os limites de cada
    minuto. O segundo amplia o trecho em torno do intervalo RR mais distante
    da mediana, comparando a saída com e sem correção do atraso. O terceiro
    mostra a resposta em frequência da média móvel.

    Args:
        tempos_s: Instantes dos intervalos RR originais, em segundos.
        intervalos_rr_ms: Intervalos RR originais, em milissegundos.
        filtrado: Intervalos RR filtrados, em milissegundos.
        tempos_corrigidos: Instantes do RR filtrado com o atraso corrigido.
        tempos_sem_correcao: Instantes do RR filtrado sem correção do atraso.
        quantidade_termos: Número de termos da média móvel.
        arquivo: Caminho do PNG (None: só devolve a figura).
        meia_largura_zoom_s: Metade da largura do trecho ampliado, em segundos.
    """
    tempos_s = np.asarray(tempos_s, dtype=float)
    intervalos_rr_ms = np.asarray(intervalos_rr_ms, dtype=float)
    fig, eixos = plt.subplots(
        3, 1, figsize=(11, 10), constrained_layout=True,
        gridspec_kw={"height_ratios": [2, 2, 1.4]},
    )
    eixos[0].plot(tempos_s, intervalos_rr_ms, marker=".", markersize=3, linewidth=0.6,
                  color="tab:gray", label="RR original")
    eixos[0].plot(tempos_corrigidos, filtrado, linewidth=1.3, color="tab:blue",
                  label=f"RR filtrado (MA-{quantidade_termos}, atraso corrigido)")
    for minuto in range(1, 5):
        eixos[0].axvline(60 * minuto, color="black", linestyle="--", linewidth=0.8)
    eixos[0].set_title("Intervalos RR original e filtrado (tracejado: limites de cada minuto)")
    eixos[0].legend(loc="lower right", fontsize=8)

    # Trecho ampliado em torno do RR mais atípico (sem fixar o instante à mão).
    centro = tempos_s[np.argmax(np.abs(intervalos_rr_ms - np.median(intervalos_rr_ms)))]
    inicio, fim = centro - meia_largura_zoom_s, centro + meia_largura_zoom_s
    trecho = (tempos_s >= inicio) & (tempos_s <= fim)
    trecho_sem = (tempos_sem_correcao >= inicio) & (tempos_sem_correcao <= fim)
    trecho_com = (tempos_corrigidos >= inicio) & (tempos_corrigidos <= fim)
    eixos[1].plot(tempos_s[trecho], intervalos_rr_ms[trecho], marker="o", markersize=4,
                  linewidth=0.8, color="tab:gray", label="RR original")
    eixos[1].plot(tempos_sem_correcao[trecho_sem], filtrado[trecho_sem], marker="s",
                  markersize=4, linestyle="--", linewidth=0.9, color="tab:red",
                  label="filtrado sem corrigir o atraso")
    eixos[1].plot(tempos_corrigidos[trecho_com], filtrado[trecho_com], marker="o",
                  markersize=4, linewidth=1.3, color="tab:blue",
                  label="filtrado com o atraso corrigido")
    eixos[1].set_title("Trecho ampliado em torno do intervalo RR mais atípico")
    eixos[1].legend(loc="lower right", fontsize=8)
    for eixo in eixos[:2]:
        eixo.set_xlabel("Tempo (s)")
        eixo.set_ylabel("Intervalo RR (ms)")
    eixos[0].xaxis.set_major_locator(MultipleLocator(30))
    eixos[1].xaxis.set_major_locator(MultipleLocator(5))

    frequencias = np.linspace(0, 0.5, 201)
    eixos[2].plot(frequencias, calcular_resposta_media_movel(quantidade_termos, frequencias),
                  color="tab:blue")
    for frequencia, texto, alinhamento, deslocamento in [
        (0.25, "respiração (~4 batimentos/ciclo)", "right", -0.005),
        (1 / 3, "zero (3 batimentos/ciclo)", "left", 0.005),
    ]:
        eixos[2].axvline(frequencia, color="tab:red", linestyle=":", linewidth=1)
        eixos[2].text(frequencia + deslocamento, 0.85, texto, ha=alinhamento,
                      fontsize=8, color="tab:red")
    eixos[2].set_title(f"Resposta em frequência da média móvel de {quantidade_termos} termos")
    eixos[2].set_xlabel("Frequência (ciclos por batimento)")
    eixos[2].set_ylabel("Ganho")
    for eixo in eixos:
        eixo.grid(True, alpha=0.3)
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig
