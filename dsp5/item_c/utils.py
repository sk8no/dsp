"""Instantes dos batimentos, intervalos RR e identificação dos ectópicos."""

import matplotlib.pyplot as plt
import numpy as np


def calcular_instantes(picos, fs, fator, marcas_4k, marcas_alinhadas, forma_ok, fs_novo):
    """Instante de cada batimento detectado, com a correção do alinhamento.

    Decisões de projeto:
    - Entram TODOS os batimentos detectados, inclusive a extrassístole: ela foi
      rejeitada da promediação pela forma, mas é um batimento real.
    - Nos batimentos com forma boa (correlação >= limiar), usa a posição corrigida pelo
      alinhamento (0,25 ms), mesmo que tenham sido rejeitados da promediação por ruído ou
      máscara: o alinhamento só depende da forma do QRS. Nos demais (extrassístole com
      forma diferente, bordas) fica a marca da detecção (1 ms).
    - A marca não é o pico do R, mas é o MESMO ponto em todos os batimentos: para o
      RR isso basta.

    Args:
        picos: Marcas da detecção (índices a fs).
        fs: Frequência do sinal original, em Hz.
        fator: Fator de interpolação L.
        marcas_4k: Marcas enquadradas (a fs_novo).
        marcas_alinhadas: Marcas corrigidas pelo alinhamento.
        forma_ok: Máscara dos batimentos enquadrados com forma boa (correlação >= limiar).
        fs_novo: Frequência do sinal interpolado, em Hz.

    Returns:
        Tupla (t_bat, marcas_det_4k): instantes em segundos e marcas da detecção
        na escala de fs_novo (para achar a posição de cada batimento enquadrado).
    """
    t_bat = picos / fs
    marcas_det_4k = picos * fator
    for i in np.where(forma_ok)[0]:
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


def identificar_ectopicos(t_bat, rho_melhor, limiar_rho, marcas_4k, marcas_det_4k,
                          fracao_prematuro=0.20, n_vizinhos=5):
    """Classifica cada batimento e marca os intervalos RR que não são NN.

    Decisões de projeto: quem decide se é extrassístole é o TEMPO; a forma só diz o tipo.
        forma normal,    não prematuro -> "normal"
        forma diferente, prematuro     -> "ventricular"      (extrassístole)
        forma normal,    prematuro     -> "supraventricular" (extrassístole, ex.: atrial)
        forma diferente, não prematuro -> "artefato"         (batimento normal com o QRS
                                                               deformado: o instante é real)
    - Forma diferente: correlação com o modelo abaixo do limiar (a mesma da rejeição).
      Batimentos não enquadrados (bordas) não têm correlação: contam como forma normal.
    - Prematuro: o RR que termina no batimento é mais de 20% menor que a mediana dos RR
      vizinhos (até 5 de cada lado; a mediana não se deixa levar pelo próprio batimento).
      É o critério clássico em variabilidade da frequência cardíaca.
    - Só as extrassístoles tiram intervalos da série NN: um intervalo é NN quando os dois
      batimentos das pontas são normais, então cada extrassístole tira 2 intervalos (o
      que termina nela e o que começa nela). Um artefato não tira nada.
    - Limitação: batimentos de escape (de origem ventricular, mas que chegam ATRASADOS,
      quando o nó sinusal falha) não são prematuros e seriam classificados como
      "artefato". São raros e não aparecem neste registro.

    Args:
        t_bat: Instantes de todos os batimentos detectados, em s.
        rho_melhor: Correlação de cada batimento enquadrado com o modelo.
        limiar_rho: Correlação mínima.
        marcas_4k: Marcas enquadradas.
        marcas_det_4k: Marcas de todos os batimentos detectados.
        fracao_prematuro: Quanto menor que a mediana vizinha o RR precisa ser.
        n_vizinhos: Quantos RR de cada lado entram na mediana de referência.

    Returns:
        Tupla (ectopicos, envolve_ext, tipo): máscara por batimento, máscara por RR (o RR j
        vai do batimento j ao j+1) e a classificação (texto) de cada batimento.
    """
    n = len(t_bat)
    forma_diferente = np.zeros(n, dtype=bool)
    for i in np.where(rho_melhor < limiar_rho)[0]:
        k = np.where(marcas_det_4k == marcas_4k[i])[0][0]   # qual dos detectados é o i
        forma_diferente[k] = True
    rr = np.diff(t_bat)
    prematuro = np.zeros(n, dtype=bool)
    for k in range(1, n):                                    # o batimento k termina o RR k-1
        j = k - 1
        referencia = np.median(rr[max(j - n_vizinhos, 0):j + n_vizinhos + 1])
        prematuro[k] = rr[j] < (1 - fracao_prematuro) * referencia
    tipo = np.select([forma_diferente & prematuro, prematuro, forma_diferente],
                     ["ventricular", "supraventricular", "artefato"], default="normal")
    ectopicos = prematuro
    envolve_ext = ectopicos[:-1] | ectopicos[1:]
    return ectopicos, envolve_ext, tipo


def por_enquadrado(valores, marcas_4k, marcas_det_4k):
    """Passa um valor por batimento detectado para um valor por batimento enquadrado.

    Os enquadrados são os detectados menos os das bordas (sem janela completa).

    Args:
        valores: Vetor com um valor por batimento detectado.
        marcas_4k: Marcas enquadradas.
        marcas_det_4k: Marcas de todos os batimentos detectados.

    Returns:
        Vetor com um valor por batimento enquadrado.
    """
    k = np.searchsorted(marcas_det_4k, marcas_4k)   # posição de cada enquadrado entre os detectados
    return np.asarray(valores)[k]


def plotar_rr(t_rr, rr_ms, envolve_ext, arquivo, t_bat=None, tipo=None):
    """Salva o gráfico RR × tempo, destacando os intervalos com ectópico.

    Args:
        t_rr, rr_ms: Instantes e intervalos RR.
        envolve_ext: Máscara dos RR que envolvem ectópico.
        arquivo: Caminho do PNG (None: só devolve a figura).
        t_bat, tipo: Instantes e classificação dos batimentos (marca os artefatos, que
            ficam na série NN), ou None.
    """
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(t_rr, rr_ms, "o-", markersize=2.5, linewidth=0.7, label="intervalo RR")
    ax.plot(t_rr[envolve_ext], rr_ms[envolve_ext], "o", color="tab:red", markersize=7,
            label="intervalos com batimento ectópico (saem da série NN)")
    if tipo is not None and np.any(tipo == "artefato"):
        artefato = (tipo[:-1] == "artefato") | (tipo[1:] == "artefato")
        ax.plot(t_rr[artefato], rr_ms[artefato], "s", color="tab:orange", markersize=7, mfc="none",
                label="intervalos com batimento de QRS deformado (ficam)")
    ax.set_title(f"Intervalos RR ao longo do registro ({len(rr_ms)} intervalos)")
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("RR (ms)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig
