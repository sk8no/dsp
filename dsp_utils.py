import numpy as np
 
# ---------------- Convolução ----------------
def convolucao(x, h):
    N = len(x)
    M = len(h)
    y = np.zeros(N + M - 1)              # tamanho da saída: N + M - 1
    for n in range(N + M - 1):           # para cada instante da saída...
        soma = 0.0
        for k in range(M):               # ...percorre os coeficientes de h
            if 0 <= n - k < N:           # só usa amostras de x que existem
                soma = soma + h[k] * x[n - k]
        y[n] = soma
    return y
 
# ---------------- Correlação com uma senoide de frequência f ----------------
def correlacao_freq(x, fs, f):
    # Correlaciona x com um cosseno e um seno de frequência f
    # e junta os dois (Pitágoras), para não depender da fase.
    C = 0.0
    D = 0.0
    for n in range(len(x)):
        angulo = 2 * np.pi * f * n / fs
        C = C + x[n] * np.cos(angulo)
        D = D + x[n] * np.sin(angulo)
    return (C ** 2 + D ** 2) ** 0.5
 
# ---------------- Espectro de um sinal (DFT) ----------------
def dft_amplitude(x, fs):
    # Testa as frequências k·fs/N, de 0 até Nyquist,
    # e divide por N/2 para obter a amplitude de cada senoide.
    N = len(x)
    n_freqs = N // 2 + 1
    freqs = np.zeros(n_freqs)
    amplitude = np.zeros(n_freqs)
    for k in range(n_freqs):
        freqs[k] = k * fs / N
        amplitude[k] = correlacao_freq(x, fs, freqs[k]) / (N / 2)
    return freqs, amplitude
 
# ---------------- Resposta em frequência de um filtro ----------------
def resposta_frequencia(h, fs, freqs):
    # Testa as frequências pedidas, sem normalizar:
    # o resultado é o GANHO do filtro em cada frequência.
    ganho = np.zeros(len(freqs))
    for i in range(len(freqs)):
        ganho[i] = correlacao_freq(h, fs, freqs[i])
    return ganho
 
# ---------------- Espectro de amplitude (FFT) ----------------
def espectro(x, fs):
    # Amplitude de cada senoide (FFT normalizada), sem a média (nível DC).
    # Mesma conta da dft_amplitude, só que pela FFT (muito mais rápida).
    x0 = x - np.mean(x)
    amp = np.abs(np.fft.rfft(x0)) / (len(x0) / 2)
    freqs = np.fft.rfftfreq(len(x0), 1 / fs)
    return freqs, amp

# ---------------- Polinômio a partir das raízes ----------------
def expandir(raizes):
    # Multiplica os fatores (1 - raiz·z⁻¹) um a um.
    # Multiplicar polinômios = convoluir os coeficientes.
    coef = np.array([1.0 + 0j])
    for raiz in raizes:
        coef = np.convolve(coef, [1, -raiz])
    # Com raízes em pares conjugados, a parte imaginária se cancela
    if np.max(np.abs(coef.imag)) > 1e-10:
        print("Atenção: coeficientes complexos (raízes sem o par conjugado)")
    return coef.real

# ---------------- Filtro recursivo (IIR) pela equação de diferenças ----------------
def filtro_iir(b, a, x):
    # y[n] = b[0]·x[n] + b[1]·x[n-1] + ... - a[1]·y[n-1] - a[2]·y[n-2] - ...
    # (supõe a[0] = 1; antes do início, x e y valem zero)
    N = len(x)
    y = np.zeros(N)
    for n in range(N):
        soma = 0.0
        for k in range(len(b)):              # parte "FIR": entradas atuais e anteriores
            if n - k >= 0:
                soma = soma + b[k] * x[n - k]
        for k in range(1, len(a)):           # parte recursiva: saídas anteriores
            if n - k >= 0:
                soma = soma - a[k] * y[n - k]
        y[n] = soma
    return y

# ---------------- Projeto de um filtro notch (2 zeros e 2 polos) ----------------
def projetar_notch(f0, largura, fs):
    # Zeros em cima do círculo unitário no ângulo de f0 (anulam f0);
    # polos no mesmo ângulo, com raio r < 1 (estreitam o notch).
    theta = 2 * np.pi * f0 / fs                       # ângulo da frequência
    r = 1 - np.pi * largura / fs                      # raio dos polos (largura de 3 dB)
    zero = np.cos(theta) + 1j * np.sin(theta)
    zeros = [zero, np.conj(zero)]                     # par conjugado
    polos = [r * zero, r * np.conj(zero)]
    num = expandir(zeros)
    den = expandir(polos)
    K = sum(den) / sum(num)                           # ganho 1 em 0 Hz
    return K * num, den
