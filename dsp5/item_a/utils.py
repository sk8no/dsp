"""Leitura do arquivo ECG_XYZ e interpolação polifásica."""

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal

CORES = {"X": "tab:blue", "Y": "tab:orange", "Z": "tab:green"}


def carregar_ecg(arquivo):
    """Lê o arquivo de ECG e devolve o eixo de tempo e os três canais.

    O arquivo tem uma linha de cabeçalho e as colunas: SamplingInterval (tempo),
    RefChXGain1000Inverted (canal de referência, não usado), ChXGain5000,
    ChYGain5000 e ChZGain5000.

    Args:
        arquivo: Caminho do arquivo de texto.

    Returns:
        Tupla (t, canais, fs): eixo de tempo em segundos, dicionário
        {"X", "Y", "Z"} com os canais e a frequência de amostragem em Hz.
    """
    dados = np.loadtxt(arquivo, skiprows=1)          # pula a linha de cabeçalho
    t_arquivo = dados[:, 0]                          # SamplingInterval: tempo (s)
    canais = {"X": dados[:, 2],                      # ChXGain5000
              "Y": dados[:, 3],                      # ChYGain5000
              "Z": dados[:, 4]}                      # ChZGain5000
    # (a coluna 1, RefChXGain1000Inverted, é um canal de referência e não entra aqui)
    fs = round(1 / (t_arquivo[1] - t_arquivo[0]))   # 1000 Hz
    # Eixo de tempo montado pelo índice: a coluna de tempo do arquivo tem pouca precisão
    t = np.arange(len(t_arquivo)) / fs
    return t, canais, fs


def interpolar_polifasica(canais, fator):
    """Interpola cada canal por um fator inteiro (interpolação polifásica).

    Insere fator - 1 zeros entre as amostras e aplica um passa-baixas FIR que
    remove as imagens espectrais (scipy.signal.resample_poly). A média é tirada
    antes e devolvida depois, para que o nível DC não gere imagens.

    Args:
        canais: Dicionário de nome do canal para o vetor de amostras.
        fator: Fator de interpolação L (4: de 1000 para 4000 Hz).

    Returns:
        Dicionário com os canais interpolados.
    """
    canais_novos = {}
    for nome, x in canais.items():
        m = np.mean(x)                               # tira o nível DC antes
        canais_novos[nome] = signal.resample_poly(x - m, fator, 1, padtype="line") + m
    return canais_novos


def plotar_janela(t, canais, fs, t_novo, canais_novos, fs_novo, t_ini, t_fim, arquivo,
                  tam_orig, tam_novo):
    """Salva os três canais original e interpolado num intervalo de tempo.

    Args:
        t, canais, fs: Eixo de tempo, canais e frequência do sinal original.
        t_novo, canais_novos, fs_novo: O mesmo para o sinal interpolado.
        t_ini, t_fim: Intervalo mostrado, em segundos.
        arquivo: Caminho do PNG.
        tam_orig, tam_novo: Tamanho dos marcadores das amostras.
    """
    j1 = (t >= t_ini) & (t <= t_fim)
    j4 = (t_novo >= t_ini) & (t_novo <= t_fim)
    fig, axs = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
    for ax, (nome, x) in zip(axs, canais.items()):
        x4 = canais_novos[nome]
        ax.plot(t_novo[j4], x4[j4], ".", markersize=tam_novo, color="tab:orange",
                label=f"interpolado ({fs_novo:.0f} Hz): {j4.sum()} amostras")
        ax.plot(t[j1], x[j1], "o", markersize=tam_orig, markerfacecolor="none", color="tab:blue",
                label=f"original ({fs:.0f} Hz): {j1.sum()} amostras")
        ax.set_title(f"Canal {nome}")
        ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=8)
    axs[-1].set_xlabel("Tempo (s)")
    plt.tight_layout()
    fig.savefig(arquivo, dpi=150)
