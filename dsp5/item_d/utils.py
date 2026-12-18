"""Duração do QRS, intervalo QT (método da tangente) e QTc."""

import matplotlib.pyplot as plt
import numpy as np

from item_a.utils import cor_canal
from item_b.utils import derivada


# ============================ Início e fim do QRS ============================

def energia_derivadas(batimento, n_suave, fator):
    """Energia das derivadas dos canais (dX² + dY² + dZ²), suavizada.

    Args:
        batimento: Dicionário {"X", "Y", "Z"} com um batimento.
        n_suave: Amostras da média móvel.
        fator: Fator de interpolação (põe a derivada na escala de 1000 Hz).

    Returns:
        Vetor com a energia suavizada.
    """
    e = sum((derivada(x) * fator) ** 2 for x in batimento.values())
    return np.convolve(e, np.ones(n_suave) / n_suave, mode="same")


def inicio_qrs(batimento, n_antes, fs_novo, fator, fracao=0.01):
    """Início do QRS: anda PARA TRÁS a partir da marca enquanto a energia está alta.

    Decisões de projeto:
    - Energia das derivadas dos canais: o início é um só, o primeiro instante em
      que QUALQUER direção começa a se ativar.
    - Suavização curta, de 5 ms (e não 40 ms): queremos achar uma borda com precisão.
    - Limiar de 1% do máximo: no segmento PR a energia fica em ~0,1% do máximo, então
      1% fica 10 vezes acima do repouso. Com 2% ou 5%, o início pulava a parte lenta
      do QRS.

    Args:
        batimento: Dicionário {"X", "Y", "Z"} com um batimento.
        n_antes: Posição da marca dentro do recorte.
        fs_novo: Frequência de amostragem, em Hz.
        fator: Fator de interpolação.
        fracao: Fração do máximo usada como limiar.

    Returns:
        Tupla (k, e, limiar_e): índice do início, energia e limiar.
    """
    e = energia_derivadas(batimento, int(0.005 * fs_novo), fator)
    limiar_e = fracao * np.max(e)
    k = n_antes                               # começa na marca (0 ms)
    while k > 0 and e[k] > limiar_e:          # anda para trás enquanto a energia está alta
        k = k - 1
    return k, e, limiar_e


def fim_qrs(batimento, n_antes, fs_novo, fator, fracao=0.01):
    """Fim do QRS (ponto J): anda PARA A FRENTE a partir da marca.

    Testado: entre 0,5% e 2% o fim fica entre +50,5 e +55,3 ms; no segmento ST a
    energia fica abaixo de 0,1% do máximo, então 1% separa bem o QRS do ST.

    Args:
        batimento: Dicionário {"X", "Y", "Z"} com um batimento.
        n_antes: Posição da marca dentro do recorte.
        fs_novo: Frequência de amostragem, em Hz.
        fator: Fator de interpolação.
        fracao: Fração do máximo usada como limiar.

    Returns:
        Índice do fim do QRS.
    """
    e = energia_derivadas(batimento, int(0.005 * fs_novo), fator)
    limiar_e = fracao * np.max(e)
    k = n_antes
    while k < len(e) - 1 and e[k] > limiar_e:
        k = k + 1
    return k


# ============================ Fim da onda T ============================

def fim_onda_t(x, t_quadro, seg_pr, fs_novo, inicio_busca_ms=100, duracao_suave=0.020):
    """Fim da onda T pelo método da tangente, em um canal.

    a) Linha de base: nível médio do segmento PR. O sinal NÃO é alterado; o nível
       só serve de referência horizontal.
    b) Pico da T: o ponto mais afastado da linha de base depois do QRS (em módulo,
       para T positiva ou negativa).
    c) Descida mais rápida: depois do pico, onde a derivada é mais forte no sentido
       de volta à linha de base.
    d) Fim da T: onde a tangente nesse ponto cruza a linha de base.

    Antes de derivar, o canal é suavizado com média móvel de 20 ms: a T é lenta
    (~200 ms) e não se deforma, mas sai o ruído que a derivada amplificaria.
    Histórico: 20 ms é exatamente um período de 50 Hz, então essa média também zerava a
    rede, por coincidência. Testado: sem o LMS e com 30 ms (que só atenua 50 Hz em 13 dB),
    o QT de Z depois de 170 s (rede forte) saía 3,5 ms MAIS CURTO, e não só mais ruidoso:
    a busca da descida mais rápida escolhe os pontos onde a oscilação da rede soma à
    inclinação, e a tangente mais íngreme cruza a linha de base mais cedo. Com o LMS
    (item A), 20 e 30 ms já não interagem com a rede; a diferença que sobra (~1,5 a 2 ms)
    é o efeito da própria suavização sobre a T.
    Ruídos que decidimos não tratar (testado tirando cada um do sinal e medindo de novo):
    - Harmônicos da rede (100 a 450 Hz): a média de 20 ms zera todos os múltiplos de
      50 Hz (-64 dB), e eles têm amplitude de 0,001 a 0,004. Nenhum efeito no QT.
    - Pulso de 248 ms (do aparelho, ~2 ms de largura, 0,08 de pico a pico em Z): QT do
      promediado igual (diferença < 0,03 ms) e QT médio por batimento igual. Num único
      batimento, quando o pulso cai na descida da T, muda até 2,8 ms em Z; como o pulso
      não tem relação com o batimento, cai cada vez num ponto e se cancela na média.

    Args:
        x: Um canal de um batimento.
        t_quadro: Eixo de tempo do recorte, em ms.
        seg_pr: Máscara do segmento PR.
        fs_novo: Frequência de amostragem, em Hz.
        inicio_busca_ms: Início da procura do pico da T, em ms.
        duracao_suave: Duração da média móvel, em segundos.

    Returns:
        Dicionário com fim da T (ms), linha de base, índices do pico e da
        tangente, inclinação e sinal suavizado.
    """
    n_suave = int(duracao_suave * fs_novo)
    base = np.mean(x[seg_pr])
    xs = np.convolve(x, np.ones(n_suave) / n_suave, mode="same")
    dx = derivada(xs) * fs_novo / 1000                     # amplitude por ms

    idx_busca = np.where(t_quadro >= inicio_busca_ms)[0]
    k_pico = idx_busca[np.argmax(np.abs(xs[idx_busca] - base))]
    polaridade = np.sign(xs[k_pico] - base)                # +1: T positiva, -1: negativa

    depois = np.arange(k_pico, len(x) - n_suave)
    k_tan = depois[np.argmin(polaridade * dx[depois])]
    inclinacao = dx[k_tan]
    t_fim = t_quadro[k_tan] + (base - xs[k_tan]) / inclinacao
    return {"t_fim": t_fim, "base": base, "k_pico": k_pico, "k_tan": k_tan,
            "inclinacao": inclinacao, "xs": xs}


# ============================ QTc ============================

def calcular_qtc(qt, rr_s):
    """Correções do QT (QT em ms, RR em s).

    Args:
        qt: QT em ms (número ou vetor).
        rr_s: RR em segundos (número ou vetor).

    Returns:
        Dicionário de fórmula para QTc.
    """
    return {"Bazett": qt / np.sqrt(rr_s),
            "Fridericia": qt / rr_s ** (1 / 3),
            "Framingham": qt + 154 * (1 - rr_s),
            "Hodges": qt + 1.75 * (60 / rr_s - 60)}


def medir_qt_batimentos(quadros_alinhados, aceitos, marcas_4k, marcas_det_4k, t_bat, rr_ms,
                        envolve_ext, t_quadro, seg_pr, fs_novo, t_ini_qrs):
    """Mede o QT de cada batimento aceito e o RR anterior a ele.

    Decisões de projeto:
    - Início do QRS: o do promediado, porque os batimentos estão alinhados (o
      detector de início falhava em batimentos isolados ruidosos).
    - Fim da T: tangente em cada canal; QT global = maior dos canais.
    - QTc com o RR ANTERIOR (o ciclo que "preparou" a repolarização); sem QTc se esse
      RR envolve um ectópico.

    Args:
        quadros_alinhados, aceitos: Recortes alinhados e máscara de aceitos.
        marcas_4k, marcas_det_4k: Marcas enquadradas e marcas de todos os batimentos.
        t_bat, rr_ms, envolve_ext: Saídas do item c.
        t_quadro, seg_pr, fs_novo: Eixo, segmento PR e frequência.
        t_ini_qrs: Início do QRS do promediado, em ms.

    Returns:
        Dicionário com QT por canal, QT global, instantes e RR anterior.
    """
    idx_aceitos = np.where(aceitos)[0]
    qt_bat = {nome: np.zeros(len(idx_aceitos)) for nome in quadros_alinhados}
    t_qt = np.zeros(len(idx_aceitos))
    rr_ant = np.full(len(idx_aceitos), np.nan)
    for j, i in enumerate(idx_aceitos):
        for nome, q in quadros_alinhados.items():
            qt_bat[nome][j] = fim_onda_t(q[i], t_quadro, seg_pr, fs_novo)["t_fim"] - t_ini_qrs
        k = np.where(marcas_det_4k == marcas_4k[i])[0][0]
        t_qt[j] = t_bat[k]
        if k > 0 and not envolve_ext[k - 1]:
            rr_ant[j] = rr_ms[k - 1]
    # equivale a: para cada batimento, max(qt_X, qt_Y, qt_Z) (ou o único canal, se for um só)
    qt_global = np.max(np.stack(list(qt_bat.values())), axis=0)
    return {"qt_bat": qt_bat, "qt_global": qt_global, "t_qt": t_qt, "rr_ant": rr_ant}


def calcular_inclinacao(rr_ms, serie):
    """Inclinação da reta serie × RR, em ms por 100 ms de RR.

    Uma boa correção deixa o QTc sem relação com o RR: inclinação ideal zero.

    Args:
        rr_ms: RR anterior, em ms.
        serie: QT ou QTc, em ms.

    Returns:
        Inclinação em ms por 100 ms de RR.
    """
    return np.polyfit(rr_ms, serie, 1)[0] * 100


# ============================ Figuras ============================

def plotar_inicio_qrs(promediado, e_prom, limiar_ini, k_ini, t_quadro, arquivo):
    """Salva o início do QRS no promediado e a energia das derivadas (escala log).

    Args:
        promediado: Batimento promediado.
        e_prom, limiar_ini, k_ini: Saídas de ``inicio_qrs``.
        t_quadro: Eixo do recorte, em ms.
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    zi = (t_quadro >= -80) & (t_quadro <= 30)
    fig, axs = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for nome in promediado:
        axs[0].plot(t_quadro[zi], promediado[nome][zi], color=cor_canal(nome), linewidth=1, label=nome)
    axs[0].set_title("Batimento promediado: início do QRS")
    axs[0].set_ylabel("Amplitude")
    axs[1].plot(t_quadro[zi], e_prom[zi], color="tab:purple", linewidth=1.2,
                label="energia das derivadas (suavizada 5 ms)")
    axs[1].axhline(limiar_ini, color="tab:red", linestyle="--", linewidth=0.8, label="limiar (1% do máximo)")
    axs[1].set_yscale("log")                  # para ver o nível baixo do segmento PR
    axs[1].set_title("Energia das derivadas (escala logarítmica)")
    axs[1].set_xlabel("Tempo em relação à marca (ms)")
    for ax in axs:
        ax.axvline(t_quadro[k_ini], color="black", linestyle=":", linewidth=1.2,
                   label=f"início do QRS ({t_quadro[k_ini]:.1f} ms)")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_tangente(promediado, pontos_t, t_quadro, seg_pr, t_ini_qrs, arquivo):
    """Salva o método da tangente aplicado a cada canal do promediado.

    Args:
        promediado: Batimento promediado.
        pontos_t: Dicionário de canal para a saída de ``fim_onda_t``.
        t_quadro, seg_pr: Eixo do recorte e máscara do segmento PR.
        t_ini_qrs: Início do QRS, em ms.
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    fig, axs = plt.subplots(len(promediado), 1, figsize=(11, 3.6 * len(promediado)), sharex=True,
                            squeeze=False)
    axs = axs[:, 0]
    for ax, nome in zip(axs, promediado):
        p = pontos_t[nome]
        xs, k_pico, k_tan = p["xs"], p["k_pico"], p["k_tan"]
        ax.plot(t_quadro, promediado[nome], color=cor_canal(nome), linewidth=1, label=f"canal {nome}")
        ax.axhline(p["base"], color="gray", linestyle="--", linewidth=0.8, label="linha de base (segmento PR)")
        ax.axvspan(t_quadro[seg_pr][0], t_quadro[seg_pr][-1], color="gold", alpha=0.3, label="segmento PR")
        ax.plot(t_quadro[k_pico], xs[k_pico], "o", color="black", markersize=6, label="pico da T")
        ax.plot(t_quadro[k_tan], xs[k_tan], "s", color="tab:red", markersize=6, label="descida mais rápida")
        t_reta = np.linspace(t_quadro[k_tan] - 40, p["t_fim"] + 20, 50)
        ax.plot(t_reta, xs[k_tan] + p["inclinacao"] * (t_reta - t_quadro[k_tan]), color="tab:red",
                linewidth=1, label="tangente")
        ax.axvline(t_ini_qrs, color="black", linestyle=":", linewidth=1,
                   label=f"início do QRS ({t_ini_qrs:.1f} ms)")
        ax.axvline(p["t_fim"], color="tab:red", linestyle=":", linewidth=1.2,
                   label=f"fim da T ({p['t_fim']:.1f} ms)")
        ax.set_ylim(np.min(promediado[nome]) - 0.5, np.max(promediado[nome]) + 0.5)
        ax.set_title(f"Canal {nome}: QT = {p['t_fim'] - t_ini_qrs:.1f} ms")
        ax.set_ylabel("Amplitude")
        ax.legend(loc="upper left", fontsize=7, ncol=2)
        ax.grid(True, alpha=0.3)
    axs[-1].set_xlabel("Tempo em relação à marca (ms)")
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_resumo_promediado(promediado, fim_t, t_quadro, t_ini_qrs, t_fim_qrs, qt_prom, qtc_bazett,
                             arquivo):
    """Salva o promediado com o QRS e o QT marcados.

    Args:
        promediado: Batimento promediado.
        fim_t: Fim da T por canal, em ms.
        t_quadro: Eixo do recorte, em ms.
        t_ini_qrs, t_fim_qrs: Início e fim do QRS, em ms.
        qt_prom, qtc_bazett: QT global e QTc de Bazett, em ms.
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    qrs = t_fim_qrs - t_ini_qrs
    fig, ax = plt.subplots(figsize=(12, 5))
    for nome in promediado:
        ax.plot(t_quadro, promediado[nome], color=cor_canal(nome), linewidth=1, label=f"canal {nome}")
        ax.axvline(fim_t[nome], color=cor_canal(nome), linestyle=":", linewidth=1.2)
    ax.axvspan(t_ini_qrs, t_fim_qrs, color="gold", alpha=0.3, label=f"QRS ({qrs:.1f} ms)")
    ax.annotate("", xy=(t_ini_qrs + qt_prom, -7.2), xytext=(t_ini_qrs, -7.2),
                arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(t_ini_qrs + qt_prom / 2, -6.9, f"QT = {qt_prom:.1f} ms  |  QTc (Bazett) = {qtc_bazett:.1f} ms",
            ha="center", fontsize=9)
    ax.set_ylim(-7.8, 8.5)
    ax.set_title("Batimento promediado: duração do QRS e intervalo QT "
                 "(linhas pontilhadas: fim da T em cada canal)")
    ax.set_xlabel("Tempo em relação à marca (ms)")
    ax.set_ylabel("Amplitude")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_qt_tempo(medidas, arquivo):
    """Salva o QT de cada batimento e o RR anterior ao longo do tempo.

    Args:
        medidas: Saída de ``medir_qt_batimentos``.
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    t_qt, rr_ant = medidas["t_qt"], medidas["rr_ant"]
    ok = ~np.isnan(rr_ant)
    fig, axs = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for nome, qt in medidas["qt_bat"].items():
        axs[0].plot(t_qt, qt, ".", color=cor_canal(nome), markersize=3, label=f"QT canal {nome}")
    axs[0].plot(t_qt, medidas["qt_global"], "-", color="black", linewidth=0.7, label="QT global (maior entre os canais)")
    axs[0].set_title("Intervalo QT de cada batimento")
    axs[0].set_ylabel("QT (ms)")
    axs[0].legend(loc="lower right", fontsize=8, ncol=4)
    axs[1].plot(t_qt[ok], rr_ant[ok], ".-", color="tab:gray", markersize=3, linewidth=0.6)
    axs[1].set_title("RR anterior a cada batimento")
    axs[1].set_ylabel("RR (ms)")
    axs[1].set_xlabel("Tempo (s)")
    for ax in axs:
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_qtc_x_rr(rr_ms, series, arquivo):
    """Salva QT e QTc × RR anterior, com a reta de regressão de cada um.

    Args:
        rr_ms: RR anterior, em ms.
        series: Lista de tuplas (título, série).
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    fig, axs = plt.subplots(1, len(series), figsize=(18, 4), sharey=True)
    rr_reta = np.linspace(rr_ms.min(), rr_ms.max(), 10)
    for ax, (titulo, serie) in zip(axs, series):
        coef = np.polyfit(rr_ms, serie, 1)                  # reta: serie = a·RR + b
        ax.plot(rr_ms, serie, ".", markersize=3, alpha=0.6)
        ax.plot(rr_reta, np.polyval(coef, rr_reta), color="tab:red", linewidth=1.2,
                label=f"{coef[0] * 100:+.1f} ms / 100 ms de RR")
        ax.set_title(titulo)
        ax.set_xlabel("RR anterior (ms)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
    axs[0].set_ylabel("ms")
    plt.tight_layout()
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig
