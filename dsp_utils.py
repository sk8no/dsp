"""Funções compartilhadas pelos exercícios (Lista 1 e Lista 2 da interface).

Versão com funções de biblioteca (NumPy e SciPy). As versões "na unha", com laços
explícitos, ficam como histórico nos scripts originais (dsp1.py a dsp4.py) e na
documentação (FUNCOES_EX1_A_4.md). Cada função mantém o nome, as entradas e as saídas
da versão na unha, e um comentário mostra o laço equivalente.

Atenção: o dsp3.py e o dsp4.py importam daqui (convolucao, dft_amplitude,
resposta_frequencia); rodando sozinhos, eles passam a usar estas versões. Os números
são os mesmos.
"""

import numpy as np
from scipy import signal

# ---------------- Convolução ----------------
def convolucao(x, h):
    # y[n] = soma de h[k]·x[n-k], só com as amostras de x que existem; N + M - 1 amostras
    #   for n in range(N + M - 1):
    #       for k in range(M):
    #           if 0 <= n - k < N: y[n] += h[k] * x[n - k]
    return np.convolve(x, h)

# ---------------- Correlação com uma senoide de frequência f ----------------
def correlacao_freq(x, fs, f):
    # Correlaciona x com um cosseno e um seno de frequência f e junta os dois
    # (Pitágoras), para não depender da fase. É o módulo de soma de x[n]·e^(-j·2π·f·n/fs):
    #   for n in range(len(x)):
    #       C += x[n] * cos(2π·f·n/fs);  D += x[n] * sin(2π·f·n/fs)
    #   return raiz(C² + D²)
    n = np.arange(len(x))
    return np.abs(np.sum(x * np.exp(-2j * np.pi * f * n / fs)))

# ---------------- Espectro de um sinal (DFT) ----------------
def dft_amplitude(x, fs):
    # Frequências k·fs/N, de 0 até Nyquist; amplitude de cada senoide = |X[k]| / (N/2).
    # A FFT faz a mesma conta que correlacao_freq em cada k·fs/N:
    #   for k in range(N // 2 + 1):
    #       freqs[k] = k * fs / N
    #       amplitude[k] = correlacao_freq(x, fs, freqs[k]) / (N / 2)
    # (nas barras de 0 Hz e de Nyquist, dividir por N/2 dá o dobro do valor certo)
    N = len(x)
    return np.fft.rfftfreq(N, 1 / fs), np.abs(np.fft.rfft(x)) / (N / 2)

# ---------------- Resposta em frequência de um filtro ----------------
def resposta_frequencia(h, fs, freqs):
    # Ganho |H(f)| do FIR h nas frequências pedidas (correlacao_freq sem normalizar):
    #   for i in range(len(freqs)): ganho[i] = correlacao_freq(h, fs, freqs[i])
    _, H = signal.freqz(h, worN=np.asarray(freqs, dtype=float), fs=fs)
    return np.abs(H)

# ---------------- Espectro de amplitude (FFT) ----------------
def espectro(x, fs):
    # Amplitude de cada senoide (FFT normalizada), sem a média (nível DC).
    x0 = x - np.mean(x)
    amp = np.abs(np.fft.rfft(x0)) / (len(x0) / 2)
    freqs = np.fft.rfftfreq(len(x0), 1 / fs)
    return freqs, amp

# ---------------- Polinômio a partir das raízes ----------------
def expandir(raizes):
    # Multiplica os fatores (1 - raiz·z⁻¹) um a um (multiplicar polinômios = convoluir):
    #   coef = [1]
    #   for raiz in raizes: coef = np.convolve(coef, [1, -raiz])
    coef = np.poly(raizes)
    # Com raízes em pares conjugados, a parte imaginária se cancela
    if np.max(np.abs(np.imag(coef))) > 1e-10:
        print("Atenção: coeficientes complexos (raízes sem o par conjugado)")
    return np.real(coef)

# ---------------- Filtro recursivo (IIR) pela equação de diferenças ----------------
def filtro_iir(b, a, x):
    # y[n] = b[0]·x[n] + b[1]·x[n-1] + ... - a[1]·y[n-1] - a[2]·y[n-2] - ...
    # (a[0] = 1; antes do início, x e y valem zero)
    #   for n in range(N):
    #       y[n] = soma(b[k]·x[n-k]) - soma(a[k]·y[n-k], k >= 1)
    return signal.lfilter(b, a, x)

# ---------------- Projeto de um filtro notch (2 zeros e 2 polos) ----------------
def projetar_notch(f0, largura, fs):
    # Zeros em cima do círculo unitário no ângulo de f0 (anulam f0);
    # polos no mesmo ângulo, com raio r < 1 (estreitam o notch).
    # (scipy.signal.iirnotch faz um notch parecido, mas posiciona os polos por outra fórmula)
    theta = 2 * np.pi * f0 / fs                       # ângulo da frequência
    r = 1 - np.pi * largura / fs                      # raio dos polos (largura de 3 dB)
    zero = np.exp(1j * theta)
    num = expandir([zero, np.conj(zero)])             # par conjugado
    den = expandir([r * zero, r * np.conj(zero)])
    K = sum(den) / sum(num)                           # ganho 1 em 0 Hz
    return K * num, den

# =====================================================================================
# Funções do exercício 1 (antes só existiam dentro do dsp1.py) e do exercício 3 (projeto
# do FIR, antes solto no corpo do dsp3.py), com parâmetros em vez de variáveis globais.
# =====================================================================================

# ---------------- Estatística (divisão por N) ----------------
def media(x):
    # for amostra in x: soma += amostra;  return soma / N
    return np.mean(x)

def variancia(x):
    # média dos quadrados das distâncias até a média (divide por N):
    #   for amostra in x: soma += (amostra - m) ** 2;  return soma / N
    return np.var(x)

def desvio_padrao(x):
    # raiz quadrada da variância
    return np.std(x)

def covariancia(a, b):
    # correlação dos sinais em relação à média, dividida por N:
    #   for n in range(N): soma += (a[n] - ma) * (b[n] - mb);  return soma / N
    return np.cov(a, b, bias=True)[0, 1]

def coef_correlacao(a, b):
    # covariância normalizada pelos desvios padrão -> resultado entre -1 e +1
    return np.corrcoef(a, b)[0, 1]

# ---------------- Correlação e autocorrelação ----------------
def correlacao(a, b):
    # for n in range(N): soma += a[n] * b[n]
    return np.dot(a, b)

def atrasar(x, k):
    # desloca k amostras para a direita: zeros no começo, as k últimas saem pelo fim
    #   for n in range(k, N): y[n] = x[n - k]
    return np.concatenate([np.zeros(k), np.asarray(x, dtype=float)[:len(x) - k]])

def autocorrelacao(x, K):
    # para cada atraso k, correlação do sinal com ele mesmo atrasado, dividida por N - k
    # (estimador sem viés): R[0] = potência média, em V²
    #   for k in range(K): R[k] = correlacao(x, atrasar(x, k)) / (N - k)
    # np.correlate(x, x, "full") dá as somas para todos os atrasos; o atraso 0 fica no meio
    N = len(x)
    somas = np.correlate(x, x, mode="full")[N - 1:N - 1 + K]
    return somas / (N - np.arange(K))

# ---------------- Quantização ----------------
def quantizar(x, n_bits, v_min, v_max):
    # satura, calcula o código digital (arredondando) e converte de volta para tensão:
    #   for i in range(N):
    #       v = min(max(x[i], v_min), v_max)
    #       codigo = int((v - v_min) / delta + 0.5)
    #       xq[i] = v_min + codigo * delta
    niveis = 2 ** n_bits
    delta = (v_max - v_min) / (niveis - 1)           # passo de quantização (V)
    codigo = np.floor((np.clip(x, v_min, v_max) - v_min) / delta + 0.5)
    return v_min + codigo * delta, delta

# ---------------- Senoide escondida no ruído (pela autocorrelação) ----------------
def media_movel(R, w):
    # média de cada ponto com os vizinhos (janela centrada de 2·(w//2) + 1 pontos);
    # nas pontas a janela encolhe (só usa os pontos que existem):
    #   for k in range(len(R)): S[k] = media(R[max(0, k - meio) : k + meio + 1])
    # soma na janela (convolução) dividida pelo número de pontos que existem nela
    janela = np.ones(2 * (w // 2) + 1)
    return np.convolve(R, janela, mode="same") / np.convolve(np.ones(len(R)), janela, mode="same")

def primeiro_lobulo(S):
    # 1º lóbulo positivo depois de k = 0 (o pico do 1º período):
    #   k = 1
    #   while S[k] > 0: k += 1        (desce do pico de k = 0 até ficar negativo)
    #   while S[k] <= 0: k += 1       (atravessa o vale)
    #   k_ini = k
    #   while S[k] > 0: k += 1        (percorre o lóbulo)
    #   return k_ini, k
    def proximo(k, condicao):       # primeiro índice >= k em que a condição vale (ou o último)
        achados = np.flatnonzero(condicao[k:len(S) - 1])
        return int(k + achados[0]) if len(achados) else len(S) - 1
    positivo = np.asarray(S) > 0
    k = proximo(1, ~positivo)
    k_ini = proximo(k, positivo)
    return k_ini, proximo(k_ini, ~positivo)

def analisar_autocorrelacao(R, fs, janela=5):
    # período, frequência, amplitude e potências a partir da autocorrelação
    S = media_movel(R, janela)
    k_ini, k_fim = primeiro_lobulo(S)
    k_pico = (k_ini + k_fim) / 2           # centro do lóbulo = 1 período (amostras)
    freq = fs / k_pico                     # Hz
    P_sinal = max(S[k_ini:k_fim])          # altura do pico = A²/2 (V²)
    amplitude = (2 * P_sinal) ** 0.5       # A = raiz(2·P) (V)
    P_ruido = R[0] - P_sinal               # potência total (sem suavizar) menos a da senoide
    snr_db = 10 * np.log10(P_sinal / P_ruido)
    return {"S": S, "k_ini": k_ini, "k_fim": k_fim, "k_pico": k_pico, "freq": freq,
            "amplitude": amplitude, "P_sinal": P_sinal, "P_ruido": P_ruido, "snr_db": snr_db}

# ---------------- DFT passo a passo em uma frequência ----------------
def dft_passo_a_passo(x, fs, f):
    # a conta da DFT para UMA frequência f, guardando as senoides de teste, os produtos e
    # as somas acumuladas:
    #   for n in range(N):
    #       prod_cos[n] = x[n]·cos(2π·f·n/fs);  C += prod_cos[n];  C_acum[n] = C
    #       (o mesmo com o seno, para D)
    N = len(x)
    angulo = 2 * np.pi * f * np.arange(N) / fs
    ref_cos, ref_sin = np.cos(angulo), np.sin(angulo)
    prod_cos, prod_sin = x * ref_cos, x * ref_sin
    C_acum, D_acum = np.cumsum(prod_cos), np.cumsum(prod_sin)
    amplitude = np.hypot(C_acum[-1], D_acum[-1]) / (N / 2)
    return ref_cos, ref_sin, prod_cos, prod_sin, C_acum, D_acum, amplitude

# ---------------- Projeto de FIR passa-baixas pelo método da janela ----------------
def projetar_fir_janela(freq_corte, transicao, fs):
    # Janela de Hamming (módulo E, slide 72): N = 3,3 / (transição normalizada), ímpar;
    # corte no meio da banda de transição.
    #   hD[n] = 2·fc·sen(n·wc)/(n·wc) (hD[0] = 2·fc) = 2·fc·sinc(2·fc·n)
    #   w[n]  = 0,54 + 0,46·cos(2πn/N), para n = -(N-1)/2 ... (N-1)/2
    #   for n in range(-(N-1)//2, (N-1)//2 + 1): h[n] = hD[n] * w[n]
    # Obs.: scipy.signal.firwin(N, fc, window="hamming") usa a janela com N - 1 no
    # denominador e normaliza o ganho em 0 Hz; os coeficientes diferem em ~3e-4. Aqui
    # fica a fórmula da aula, com np.sinc fazendo o sen(x)/x.
    N = int(np.ceil(3.3 / (transicao / fs)))
    if N % 2 == 0:
        N = N + 1                                    # número ímpar de coeficientes
    fc = (freq_corte + transicao / 2) / fs           # corte normalizado
    n = np.arange(N) - (N - 1) // 2                  # -26 ... 0 ... +26
    hD = 2 * fc * np.sinc(2 * fc * n)                # np.sinc(u) = sen(π·u)/(π·u)
    w = 0.54 + 0.46 * np.cos(2 * np.pi * n / N)
    return {"h": hD * w, "hD": hD, "w": w, "N": N, "fc": fc}
