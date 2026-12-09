"""Instantes dos batimentos, intervalos RR e identificação dos ectópicos."""

import matplotlib.pyplot as plt
import numpy as np


def calcular_instantes(picos, fs, fator, marcas_4k, marcas_alinhadas, aceitos, fs_novo):
    """Instante de cada batimento detectado, com a correção do alinhamento.

    Decisões de projeto:
    - Entram TODOS os batimentos detectados, inclusive a extrassístole: ela foi
      rejeitada da promediação pela forma, mas é um batimento real.
    - Nos batimentos aceitos, usa a posição corrigida pelo alinhamento (0,25 ms);
      nos demais (extrassístole, borda) fica a marca da detecção (1 ms).
    - A marca não é o pico do R, mas é o MESMO ponto em todos os batimentos: para o
      RR isso basta.

    Args:
        picos: Marcas da detecção (índices a fs).
        fs: Frequência do sinal original, em Hz.
        fator: Fator de interpolação L.
        marcas_4k: Marcas enquadradas (a fs_novo).
        marcas_alinhadas: Marcas corrigidas pelo alinhamento.
        aceitos: Máscara dos aceitos na promediação.
        fs_novo: Frequência do sinal interpolado, em Hz.

    Returns:
        Tupla (t_bat, marcas_det_4k): instantes em segundos e marcas da detecção
        na escala de fs_novo (para achar a posição de cada batimento enquadrado).
    """
    t_bat = picos / fs
    marcas_det_4k = picos * fator
    for i in np.where(aceitos)[0]:
        k = np.where(marcas_det_4k == marcas_4k[i])[0][0]   # qual dos batimentos é o i
        t_bat[k] = marcas_alinhadas[i] / fs_novo
    return t_bat, marcas_det_4k


def calcular_intervalos_rr(t_bat):
    """Intervalos RR consecutivos, em ms.

    Args:
        t_bat: Instantes dos batimentos, em segundos.

    Returns:
        Tupla (rr_ms, t_rr): intervalos e instante de cada um (o do 2º batimento).
    """
    return np.diff(t_bat) * 1000, t_bat[1:]


def identificar_ectopicos(rho_melhor, limiar_rho, marcas_4k, marcas_det_4k):
    """Marca os batimentos ectópicos e os intervalos RR que os envolvem.

    Ectópicos são os rejeitados pela FORMA (correlação abaixo do limiar). Os
    rejeitados só por ruído são batimentos normais e não entram aqui.

    Args:
        rho_melhor: Correlação de cada batimento enquadrado com o modelo.
        limiar_rho: Correlação mínima.
        marcas_4k: Marcas enquadradas.
        marcas_det_4k: Marcas de todos os batimentos detectados.

    Returns:
        Tupla (ectopicos, envolve_ext): máscara por batimento e máscara por RR
        (o RR j vai do batimento j ao j+1).
    """
    ectopicos = np.zeros(len(marcas_det_4k), dtype=bool)
    for i in np.where(rho_melhor < limiar_rho)[0]:
        k = np.where(marcas_det_4k == marcas_4k[i])[0][0]
        ectopicos[k] = True
    envolve_ext = ectopicos[:-1] | ectopicos[1:]
    return ectopicos, envolve_ext


def plotar_rr(t_rr, rr_ms, envolve_ext, arquivo):
    """Salva o gráfico RR × tempo, destacando os intervalos com ectópico.

    Args:
        t_rr, rr_ms: Instantes e intervalos RR.
        envolve_ext: Máscara dos RR que envolvem ectópico.
        arquivo: Caminho do PNG.
    """
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(t_rr, rr_ms, "o-", markersize=2.5, linewidth=0.7, label="intervalo RR")
    ax.plot(t_rr[envolve_ext], rr_ms[envolve_ext], "o", color="tab:red", markersize=7,
            label="intervalos com batimento ectópico")
    ax.set_title(f"Intervalos RR ao longo do registro ({len(rr_ms)} intervalos)")
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("RR (ms)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(arquivo, dpi=150)
