"""Reamostragem do tacograma e estimação espectral (periodograma, Welch e AR)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_toeplitz
from scipy.signal import freqz, welch

# Faixas clássicas da variabilidade da frequência cardíaca, em hertz.
FAIXAS_VFC = {"VLF": (0.0, 0.04), "LF": (0.04, 0.15), "HF": (0.15, 0.40)}
CORES_FAIXAS = {"VLF": "tab:gray", "LF": "tab:orange", "HF": "tab:purple"}
CORES_SERIES = {"original": "tab:gray", "selecionado": "tab:blue", "NN": "tab:green"}


def reamostrar_series(series, frequencia_amostragem=4.0):
    """Reamostra séries RR irregulares numa grade de tempo uniforme.

    Cada série é interpolada por spline cúbica que passa por todos os pontos
    (tempo, RR) e é lida numa grade comum, restrita ao trecho em que todas
    as séries têm dados, para não extrapolar. As lacunas deixadas por valores
    removidos são preenchidas pela própria spline.

    Args:
        series: Dicionário de nome da série para tupla (tempos_s, valores_ms).
        frequencia_amostragem: Frequência da grade uniforme, em hertz.

    Returns:
        Tupla com o vetor de tempos da grade e um dicionário de nome da série
        para os valores reamostrados.
    """
    inicio = max(np.min(tempos) for tempos, _ in series.values())
    fim = min(np.max(tempos) for tempos, _ in series.values())
    tempos_uniformes = np.arange(inicio, fim, 1 / frequencia_amostragem)
    reamostradas = {
        nome: CubicSpline(np.asarray(tempos, dtype=float), np.asarray(valores, dtype=float))(
            tempos_uniformes
        )
        for nome, (tempos, valores) in series.items()
    }
    return tempos_uniformes, reamostradas


def calcular_periodograma(sinal, frequencia_amostragem):
    """Calcula o periodograma (FFT do registro inteiro, sem janela).

    A média é removida antes. A densidade espectral de um lado é normalizada
    para que sua área seja a variância do sinal (teorema de Parseval).

    Args:
        sinal: Vetor uniformemente amostrado.
        frequencia_amostragem: Frequência de amostragem, em hertz.

    Returns:
        Tupla com as frequências, em hertz, e a densidade espectral de
        potência, em unidade do sinal ao quadrado por hertz.
    """
    sinal = np.asarray(sinal, dtype=float) - np.mean(sinal)
    quantidade = len(sinal)
    espectro = np.fft.rfft(sinal)
    frequencias = np.fft.rfftfreq(quantidade, 1 / frequencia_amostragem)
    densidade = np.abs(espectro) ** 2 / (frequencia_amostragem * quantidade)
    densidade[1:-1] *= 2  # espectro de um lado: soma as frequências negativas
    return frequencias, densidade


def calcular_welch(sinal, frequencia_amostragem, duracao_pedaco_s, sobreposicao=0.5):
    """Calcula o espectro de Welch (periodograma promediado por pedaços).

    O sinal é dividido em pedaços com janela de Hann e sobreposição; o
    periodograma de cada pedaço é calculado e os resultados são promediados.
    O ruído da estimativa cai aproximadamente com a raiz do número de
    pedaços, e a resolução passa a ser o inverso da duração do pedaço.

    Args:
        sinal: Vetor uniformemente amostrado.
        frequencia_amostragem: Frequência de amostragem, em hertz.
        duracao_pedaco_s: Duração de cada pedaço, em segundos.
        sobreposicao: Fração de sobreposição entre pedaços consecutivos.

    Returns:
        Tupla com as frequências, a densidade espectral de potência e o
        número de pedaços promediados.
    """
    amostras_pedaco = int(round(duracao_pedaco_s * frequencia_amostragem))
    amostras_sobrepostas = int(round(sobreposicao * amostras_pedaco))
    frequencias, densidade = welch(
        sinal,
        frequencia_amostragem,
        window="hann",
        nperseg=amostras_pedaco,
        noverlap=amostras_sobrepostas,
        detrend="constant",
    )
    passo = amostras_pedaco - amostras_sobrepostas
    quantidade_pedacos = (len(sinal) - amostras_pedaco) // passo + 1
    return frequencias, densidade, quantidade_pedacos


def estimar_ar_yule_walker(sinal, ordem):
    """Estima um modelo autorregressivo pelas equações de Yule-Walker.

    O modelo é x[n] = a1·x[n-1] + ... + ap·x[n-p] + e[n], com e[n] ruído
    branco. Os coeficientes resolvem r[k] = a1·r[k-1] + ... + ap·r[k-p]
    para k = 1..p, um sistema com matriz de Toeplitz montado a partir da
    autocorrelação do sinal.

    Args:
        sinal: Vetor uniformemente amostrado.
        ordem: Ordem p do modelo.

    Returns:
        Tupla com os coeficientes a1..ap e a variância do erro de previsão.
    """
    sinal = np.asarray(sinal, dtype=float) - np.mean(sinal)
    quantidade = len(sinal)
    # Autocorrelação com divisão por N, para os atrasos 0..p.
    autocorrelacao = np.array(
        [np.sum(sinal[: quantidade - atraso] * sinal[atraso:]) / quantidade for atraso in range(ordem + 1)]
    )
    coeficientes = solve_toeplitz(autocorrelacao[:ordem], autocorrelacao[1:])
    variancia_erro = autocorrelacao[0] - np.dot(coeficientes, autocorrelacao[1:])
    return coeficientes, variancia_erro


def calcular_psd_ar(coeficientes, variancia_erro, frequencia_amostragem, frequencias):
    """Calcula a densidade espectral de um modelo autorregressivo.

    O modelo equivale a ruído branco passando pelo filtro só de polos
    H(z) = 1 / (1 - a1·z^-1 - ... - ap·z^-p); a densidade de um lado é
    2·σ²·|H(f)|² / fs.

    Args:
        coeficientes: Coeficientes a1..ap do modelo.
        variancia_erro: Variância σ² do erro de previsão.
        frequencia_amostragem: Frequência de amostragem, em hertz.
        frequencias: Frequências de avaliação, em hertz.

    Returns:
        Densidade espectral de potência nas frequências pedidas.
    """
    _, resposta = freqz([1], np.r_[1, -np.asarray(coeficientes)],
                        worN=np.asarray(frequencias), fs=frequencia_amostragem)
    return 2 * variancia_erro / frequencia_amostragem * np.abs(resposta) ** 2


def calcular_aic(sinal, ordens):
    """Calcula o critério de Akaike para várias ordens do modelo AR.

    AIC = N·ln(σ²) + 2p: o primeiro termo cai com a ordem (melhor ajuste) e
    o segundo penaliza parâmetros em excesso. A ordem com menor AIC é a
    preferida.

    Args:
        sinal: Vetor uniformemente amostrado.
        ordens: Sequência de ordens a testar.

    Returns:
        Vetor com o AIC de cada ordem.
    """
    valores = []
    for ordem in ordens:
        _, variancia_erro = estimar_ar_yule_walker(sinal, ordem)
        valores.append(len(sinal) * np.log(variancia_erro) + 2 * ordem)
    return np.asarray(valores)


def calcular_potencias_faixas(frequencias, densidade, faixas=FAIXAS_VFC):
    """Integra a densidade espectral em cada faixa de frequência.

    A área sob a densidade numa faixa é a parte da variância do sinal
    contida nela.

    Args:
        frequencias: Frequências igualmente espaçadas, em hertz.
        densidade: Densidade espectral de potência.
        faixas: Dicionário de nome da faixa para (início, fim), em hertz.

    Returns:
        Dicionário com a potência de cada faixa, a potência total e a razão
        LF/HF.
    """
    passo = frequencias[1] - frequencias[0]
    potencias = {
        nome: np.sum(densidade[(frequencias >= inicio) & (frequencias < fim)]) * passo
        for nome, (inicio, fim) in faixas.items()
    }
    potencias["Total"] = np.sum(densidade) * passo
    potencias["LF/HF"] = potencias["LF"] / potencias["HF"]
    return potencias


def _marcar_faixas(eixo):
    """Sombreia e rotula as faixas VLF, LF e HF num eixo de frequência.

    Args:
        eixo: Eixo do Matplotlib.
    """
    for nome, (inicio, fim) in FAIXAS_VFC.items():
        eixo.axvspan(inicio, fim, color=CORES_FAIXAS[nome], alpha=0.08)
        eixo.text((inicio + fim) / 2, 1.0, nome, transform=eixo.get_xaxis_transform(),
                  ha="center", va="top", fontsize=9, color=CORES_FAIXAS[nome])


def plotar_reamostragem(tempos_uniformes, reamostradas, series, removidos, arquivo,
                        meia_largura_zoom_s=11):
    """Salva o gráfico do tacograma reamostrado e de um trecho ampliado.

    Args:
        tempos_uniformes: Tempos da grade uniforme, em segundos.
        reamostradas: Dicionário de nome da série para valores reamostrados.
        series: Dicionário de nome da série para (tempos_s, valores_ms) originais.
        removidos: Tupla (tempos_s, valores_ms) dos RR removidos no item f.
        arquivo: Caminho do PNG (None: só devolve a figura).
        meia_largura_zoom_s: Metade da largura do trecho ampliado, em segundos.
    """
    tempos_rr, valores_rr = (np.asarray(v, dtype=float) for v in series["original"])
    tempos_removidos, valores_removidos = (np.asarray(v, dtype=float) for v in removidos)
    fig, eixos = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    for nome, valores in reamostradas.items():
        eixos[0].plot(tempos_uniformes, valores, color=CORES_SERIES[nome], linewidth=0.8,
                      linestyle="--" if nome == "NN" else "-", label=f"{nome} reamostrado")
    eixos[0].plot(tempos_removidos, valores_removidos, "o", color="tab:red", markersize=5,
                  label="RR removidos no item f")
    eixos[0].set_title("Tacograma reamostrado a 4 Hz por spline cúbica")
    eixos[0].legend(loc="lower right", fontsize=8, ncol=4)
    eixos[0].xaxis.set_major_locator(MultipleLocator(30))

    centro = tempos_rr[np.argmax(np.abs(valores_rr - np.median(valores_rr)))]
    inicio, fim = centro - meia_largura_zoom_s, centro + meia_largura_zoom_s
    trecho = (tempos_uniformes >= inicio) & (tempos_uniformes <= fim)
    for nome, valores in reamostradas.items():
        eixos[1].plot(tempos_uniformes[trecho], valores[trecho], ".-", markersize=2,
                      linewidth=0.8, color=CORES_SERIES[nome], label=f"{nome} reamostrado")
    trecho_rr = (tempos_rr >= inicio) & (tempos_rr <= fim)
    eixos[1].plot(tempos_rr[trecho_rr], valores_rr[trecho_rr], "o", color="black",
                  markersize=5, label="RR (batimentos)")
    trecho_rem = (tempos_removidos >= inicio) & (tempos_removidos <= fim)
    eixos[1].plot(tempos_removidos[trecho_rem], valores_removidos[trecho_rem], "o",
                  color="tab:red", markersize=6, label="RR removidos no item f")
    eixos[1].set_title("Trecho ampliado: cada ponto pequeno é uma amostra da grade de 0,25 s")
    eixos[1].legend(loc="lower right", fontsize=8, ncol=2)
    eixos[1].xaxis.set_major_locator(MultipleLocator(5))
    for eixo in eixos:
        eixo.set_xlabel("Tempo (s)")
        eixo.set_ylabel("Intervalo RR (ms)")
        eixo.grid(True, alpha=0.3)
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_espectros(espectros, titulo, arquivo, espectros_fundo=None, limite_frequencia=0.6):
    """Salva espectros sobrepostos em escala linear e logarítmica.

    Args:
        espectros: Dicionário de nome da série para (frequências, densidade).
        titulo: Título do painel em escala linear.
        arquivo: Caminho do PNG (None: só devolve a figura).
        espectros_fundo: Dicionário opcional, no mesmo formato, desenhado em
            linhas finas ao fundo para comparação.
        limite_frequencia: Maior frequência mostrada, em hertz.
    """
    fig, eixos = plt.subplots(2, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    for eixo, escala in zip(eixos, ["linear", "log"]):
        _marcar_faixas(eixo)
        for nome, (frequencias, densidade) in (espectros_fundo or {}).items():
            eixo.plot(frequencias, densidade, color=CORES_SERIES[nome], linewidth=0.6, alpha=0.4)
        for nome, (frequencias, densidade) in espectros.items():
            eixo.plot(frequencias, densidade, color=CORES_SERIES[nome], linewidth=1.5,
                      linestyle="--" if nome == "NN" else "-", label=nome)
        eixo.set_yscale(escala)
        eixo.set_ylabel("PSD (ms²/Hz)")
        eixo.grid(True, alpha=0.3)
        eixo.legend(loc="upper right", fontsize=8)
    eixos[0].set_title(titulo)
    eixos[1].set_title("Mesmo espectro em escala logarítmica")
    eixos[1].set_xlabel("Frequência (Hz)")
    eixos[1].set_xlim(0, limite_frequencia)
    eixos[1].set_ylim(1e-1, None)
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_demonstracao_ruido_branco(quantidade_amostras, frequencia_amostragem,
                                     duracao_pedaco_s, arquivo, semente=0):
    """Compara periodograma e Welch num ruído branco de espectro conhecido.

    Ruído branco de variância 1 amostrado a fs tem densidade de um lado
    constante e igual a 2/fs; o serrilhado do periodograma é ruído da
    estimativa, reduzido pela promediação de Welch.

    Args:
        quantidade_amostras: Número de amostras do ruído (o mesmo do RR).
        frequencia_amostragem: Frequência de amostragem, em hertz.
        duracao_pedaco_s: Duração dos pedaços do Welch, em segundos.
        arquivo: Caminho do PNG (None: só devolve a figura).
        semente: Semente do gerador de números aleatórios.

    Returns:
        A figura.
    """
    ruido = np.random.default_rng(semente).normal(0, 1, quantidade_amostras)
    freq_per, dens_per = calcular_periodograma(ruido, frequencia_amostragem)
    freq_w, dens_w, pedacos = calcular_welch(ruido, frequencia_amostragem, duracao_pedaco_s)
    valor_verdadeiro = 2 / frequencia_amostragem
    fig, eixo = plt.subplots(figsize=(11, 4), constrained_layout=True)
    eixo.plot(freq_per, dens_per, color="tab:gray", linewidth=0.6,
              label="periodograma (uma estimativa por barra)")
    eixo.plot(freq_w, dens_w, "o-", color="tab:blue", markersize=3, linewidth=1.2,
              label=f"Welch ({pedacos} pedaços de {duracao_pedaco_s:.0f} s promediados)")
    eixo.axhline(valor_verdadeiro, color="tab:red", linestyle="--",
                 label=f"espectro verdadeiro ({valor_verdadeiro:.1f})")
    eixo.set_title("Ruído branco: o espectro verdadeiro é plano, mas o periodograma é serrilhado")
    eixo.set_xlabel("Frequência (Hz)")
    eixo.set_ylabel("PSD (1/Hz)")
    eixo.legend(loc="upper right", fontsize=8)
    eixo.grid(True, alpha=0.3)
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_tamanhos_pedaco(espectro_periodograma, espectros_welch, arquivo):
    """Salva o espectro de Welch de uma série para vários tamanhos de pedaço.

    Args:
        espectro_periodograma: Tupla (frequências, densidade) do periodograma.
        espectros_welch: Dicionário de duração do pedaço (s) para tupla
            (frequências, densidade, quantidade de pedaços).
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    cores = ["tab:red", "tab:orange", "tab:blue", "tab:purple"]
    fig, eixo = plt.subplots(figsize=(11, 5), constrained_layout=True)
    _marcar_faixas(eixo)
    eixo.plot(*espectro_periodograma, color="tab:gray", linewidth=0.5, alpha=0.6,
              label="periodograma do registro inteiro")
    for cor, (duracao, (frequencias, densidade, pedacos)) in zip(cores, espectros_welch.items()):
        eixo.plot(frequencias, densidade, "o-", color=cor, markersize=3, linewidth=1.3,
                  label=f"Welch {duracao:.0f} s ({pedacos} pedaços, Δf = {frequencias[1]:.3f} Hz)")
    eixo.set_yscale("log")
    eixo.set_xlim(0, 0.5)
    eixo.set_ylim(1e1, 1e5)
    eixo.set_title("Série NN: espectro de Welch para diferentes tamanhos de pedaço")
    eixo.set_xlabel("Frequência (Hz)")
    eixo.set_ylabel("PSD (ms²/Hz)")
    eixo.legend(loc="upper right", fontsize=8)
    eixo.grid(True, alpha=0.3)
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig


def plotar_ordem_ar(sinal, frequencia_amostragem, ordens_exemplo, espectro_periodograma,
                    ordens_aic, aic_por_serie, arquivo):
    """Salva o efeito da ordem do modelo AR e as curvas de AIC.

    Args:
        sinal: Série NN reamostrada.
        frequencia_amostragem: Frequência de amostragem, em hertz.
        ordens_exemplo: Ordens desenhadas no painel de espectros.
        espectro_periodograma: Tupla (frequências, densidade) do periodograma.
        ordens_aic: Ordens em que o AIC foi calculado.
        aic_por_serie: Dicionário de nome da série para vetor de AIC.
        arquivo: Caminho do PNG (None: só devolve a figura).
    """
    cores = ["tab:red", "tab:orange", "tab:green", "tab:purple"]
    frequencias = np.linspace(0, frequencia_amostragem / 2, 2001)
    fig, eixos = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True,
                              gridspec_kw={"width_ratios": [3, 1]})
    _marcar_faixas(eixos[0])
    eixos[0].plot(*espectro_periodograma, color="tab:gray", linewidth=0.5, alpha=0.5,
                  label="periodograma NN")
    for cor, ordem in zip(cores, ordens_exemplo):
        coeficientes, variancia_erro = estimar_ar_yule_walker(sinal, ordem)
        eixos[0].plot(frequencias, calcular_psd_ar(coeficientes, variancia_erro,
                                                   frequencia_amostragem, frequencias),
                      color=cor, linewidth=1.4, label=f"AR p = {ordem}")
    eixos[0].set_yscale("log")
    eixos[0].set_xlim(0, 0.5)
    eixos[0].set_ylim(1e1, 1e5)
    eixos[0].set_title("Série NN: efeito da ordem do modelo AR")
    eixos[0].set_xlabel("Frequência (Hz)")
    eixos[0].set_ylabel("PSD (ms²/Hz)")
    eixos[0].legend(loc="upper right", fontsize=8)
    for nome, aic in aic_por_serie.items():
        eixos[1].plot(ordens_aic, aic - np.min(aic), "o-", color=CORES_SERIES[nome],
                      markersize=4, label=nome)
    eixos[1].set_title("AIC relativo ao mínimo")
    eixos[1].set_xlabel("Ordem p")
    eixos[1].legend(fontsize=8)
    for eixo in eixos:
        eixo.grid(True, alpha=0.3)
    if arquivo is not None:
        fig.savefig(arquivo, dpi=150)
    return fig
