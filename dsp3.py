import numpy as np
import matplotlib.pyplot as plt

# ---------------- Funções na unha (histórico) ----------------
# Antes importadas do dsp_utils.py. Lá elas passaram a usar NumPy/SciPy; aqui ficam
# as versões originais, com laços explícitos, para o script rodar como foi entregue.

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

# ---------------- DFT passo a passo em uma frequência ----------------
def dft_passo_a_passo(x, fs, f):
    # Mesma conta da dft_amplitude, para UMA frequência f,
    # guardando os produtos e as somas acumuladas a cada amostra.
    N = len(x)
    ref_cos = np.zeros(N)
    ref_sin = np.zeros(N)
    prod_cos = np.zeros(N)
    prod_sin = np.zeros(N)
    C_acum = np.zeros(N)
    D_acum = np.zeros(N)
    C = 0.0
    D = 0.0
    for n in range(N):
        angulo = 2 * np.pi * f * n / fs
        ref_cos[n] = np.cos(angulo)
        ref_sin[n] = np.sin(angulo)
        prod_cos[n] = x[n] * ref_cos[n]
        prod_sin[n] = x[n] * ref_sin[n]
        C = C + prod_cos[n]
        D = D + prod_sin[n]
        C_acum[n] = C
        D_acum[n] = D
    amplitude = (C ** 2 + D ** 2) ** 0.5 / (N / 2)
    return ref_cos, ref_sin, prod_cos, prod_sin, C_acum, D_acum, amplitude

def grafico_dft(x, fs, f, n_zoom, arquivo):
    ref_cos, ref_sin, prod_cos, prod_sin, C_acum, D_acum, amp = dft_passo_a_passo(x, fs, f)
    n = np.arange(len(x))
    nz = n[:n_zoom]

    fig, axs = plt.subplots(3, 1, figsize=(10, 9))

    # 1) o sinal e a senoide de teste (só o começo)
    axs[0].plot(nz, x[:n_zoom], "o-", markersize=3, label="S")
    axs[0].plot(nz, ref_sin[:n_zoom], "o-", markersize=3, color="tab:red", label=f"sen de teste ({f} Hz)")
    axs[0].set_title(f"1) Sinal S e senoide de teste de {f} Hz (primeiras {n_zoom} amostras)")
    axs[0].legend(loc="upper right", fontsize=8)

    # 2) o produto amostra a amostra (só o começo)
    axs[1].plot(nz, prod_sin[:n_zoom], "o-", markersize=3, color="tab:purple", label="S · sen")
    axs[1].axhline(np.mean(prod_sin), color="black", linestyle="--",
                   label=f"média de S·sen em todas as amostras = {np.mean(prod_sin):.3f}")
    axs[1].set_title(f"2) Produto S · sen({f} Hz) amostra a amostra")
    axs[1].legend(loc="upper right", fontsize=8)

    # 3) as somas acumuladas, ao longo de TODAS as amostras
    axs[2].plot(n, C_acum, label="C (soma acumulada de S·cos)")
    axs[2].plot(n, D_acum, label="D (soma acumulada de S·sen)")
    axs[2].set_title(f"3) Somas acumuladas ao longo das {len(x)} amostras -> amplitude = {amp:.3f}")
    axs[2].set_xlabel("n (amostra)")
    axs[2].legend(loc="upper left", fontsize=8)

    for ax in axs:
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(arquivo, dpi=150)

# ---------------- Parâmetros ----------------
fs = 8000                      # frequência de amostragem (Hz)
duracao = 6                    # duração do sinal (s)
f1 = 750                       # Hz
f2 = 2500                      # Hz
f3 = 3250                      # Hz

# ---------------- Sinal S ----------------
t = np.arange(0, duracao, 1 / fs)        # 0 até 6 s (sem incluir o 6)
S = np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t) + np.sin(2 * np.pi * f3 * t)

print(f"S: {len(S)} amostras | duração: {len(S) / fs} s")
print(f"Nyquist: {fs / 2} Hz -> maior frequência do sinal: {max(f1, f2, f3)} Hz")
print(f"Quantidade de períodos de cada senoide em 6 s: f1: {f1 * duracao} | f2: {f2 * duracao} | f3: {f3 * duracao}")

# ---------------- Senoides separadas e soma, em versão "contínua" ----------------
# Simula o sinal contínuo com uma amostragem muito mais fina (1 MHz),
# só para desenhar. As amostras reais de 8 kHz aparecem como pontos por cima.
fs_cont = 1_000_000                       # 1 MHz -> ~300 pontos por ciclo de 3250 Hz
janela = 0.004                            # 4 ms = um período da soma
t_cont = np.arange(0, janela, 1 / fs_cont)

s1_cont = np.sin(2 * np.pi * f1 * t_cont)
s2_cont = np.sin(2 * np.pi * f2 * t_cont)
s3_cont = np.sin(2 * np.pi * f3 * t_cont)
S_cont = s1_cont + s2_cont + s3_cont

# amostras reais (8 kHz) dentro da janela: 32
n_jan = int(janela * fs)                  
t_amostras = t[:n_jan]
s1 = np.sin(2 * np.pi * f1 * t_amostras)
s2 = np.sin(2 * np.pi * f2 * t_amostras)
s3 = np.sin(2 * np.pi * f3 * t_amostras)

# Versão "contínua" de S nos mesmos 10 ms (amostragem fina de 1 MHz, só para desenhar)
t_cont10 = np.arange(0, 0.010, 1 / fs_cont)  # 10 ms = 0,010 s
S_cont10 = (np.sin(2 * np.pi * f1 * t_cont10) + np.sin(2 * np.pi * f2 * t_cont10)
            + np.sin(2 * np.pi * f3 * t_cont10))

# ---------------- FFT ----------------
# FFT do NumPy, no sinal inteiro (48000 amostras)
# cria vetor de frequências (0, 1, 2, ..., fs/2) com resolução fs/N
freqs_fft = np.fft.rfftfreq(len(S), 1 / fs)


# utiliza apenasos valores da serie, porem sem informação da frequência, por isso é necessário criar o vetor de frequências
# passo 
amp_fft = np.abs(np.fft.rfft(S)) / (len(S) / 2)
print(f"\n tamanho FFT:     {len(amp_fft)} amostras | resolução: {fs / len(S):.3f} Hz")

# ---------------- Espectro de frequências (DFT na unha) ----------------
# utiliza menos amostras para conseguir rodar
N_trecho = 800      # 100 ms -> resolução de fs/N = 10 Hz
freqs_unha, amp_unha = dft_amplitude(S[:N_trecho], fs)


for f, a in zip(freqs_fft, amp_fft):
    if a > 0.1:#> 0.5:
        print(f"FFT:     {f:7.1f} Hz -> amplitude {a:.3f}")

# ---------------- Filtro FIR do exercício ----------------
"""
# filtro pagina 13 nao eh esse que ele pediu
# Os coeficientes são simétricos: h(0) = h(11), h(1) = h(10), ..., h(5) = h(6)
metade = [+0.54603280e-2, -0.45068750e-1, +0.69169420e-1,
          -0.55384370e-1, -0.63428410e-1, +0.57892400e0]
h = np.array(metade + metade[::-1])      # [::-1] inverte a lista
"""
# filtro pagina 36 slide 72 do modulo E
# especificacoes filtro FIR - window method
# h = hD * w

# passa - baixas 
# hD[0] = 2*fc
# hD[n] = 2*fc*sin(n*wc)/(n*wc), se  n!=0 

stopband_attenuation = -50  # > 50 dB
# HAMMING WINDOW selecionado
# w[n] = 0.54 + 0.46*cos(2*pi*n/N), n <= (N-1)/2
# numero de coeficientes: N = 3.3 / delta_f

freq_corte = 1500 # Hz
#transition_width 
delta_f= 500 # Hz
sampling_frequency = 8000 # Hz

delta_f_n = delta_f / sampling_frequency # normalized transition width
N = int(np.ceil(3.3 / delta_f_n)) # number of coefficients  
print(f"\nFiltro FIR:  sampling_frequency = {sampling_frequency} Hz | freq_corte = {freq_corte} Hz | delta_f = {delta_f} Hz")
print(f"N = {N} coeficientes | normalized transition width = {delta_f_n:.3f}")

# normalized cutoff frequency fica no meio da banda de transição
freq_corte_hD = (freq_corte + delta_f / 2) / sampling_frequency # normalizado
wc = 2 * np.pi * freq_corte_hD
print(f"| normalized cutoff frequency = {freq_corte_hD:.3f}")

# metade dos coeficientes (numero impar)
hD = np.zeros(int((N-1)/2+1))
w = np.zeros(int((N-1)/2+1))
aux_h = np.zeros(int((N-1)/2+1))

hD[0] = 2 * freq_corte_hD
w[0] = 0.54 + 0.46 * np.cos(2 * np.pi * 0 / N)
aux_h[0] = hD[0] * w[0]

for n in range(1, int((N-1)/2)+1):
    hD[n] = 2 * freq_corte_hD * np.sin(n * wc) / (n * wc)
    w[n] = 0.54 + 0.46 * np.cos(2 * np.pi * n / N)
    aux_h[n] = hD[n] * w[n]

# coeficientes completos
# pela propriedade de simetria do filtro FIR, basta calcular metade dos coeficientes e depois concatenar a outra metade invertida
h = np.concatenate((aux_h[::-1], aux_h[1:])) #[::-1] inverte lista

print(f"\nFiltro FIR: {len(h)} coeficientes")
print(f"h = {h}")

y = convolucao(S, h)

# ---------------- Verificação da especificação do filtro ----------------
f_teste = np.arange(0, sampling_frequency / 2 + 1, 1)      # 0 a 4000 Hz, de 1 em 1 Hz
g_teste = resposta_frequencia(h, sampling_frequency, f_teste)

passagem = f_teste <= freq_corte                           # 0 a 1500 Hz
rejeicao = f_teste >= freq_corte + delta_f                 # a partir de 2000 Hz

g_min = g_teste[passagem].min()
g_max = g_teste[passagem].max()
atenuacao = 20 * np.log10(g_teste[rejeicao].max())         # pior caso (dB)

print(f"Ripple na banda de passagem (0 a {freq_corte} Hz): ganho entre {g_min:.4f} e {g_max:.4f} "
      f"({20 * np.log10(g_min):+.3f} dB a {20 * np.log10(g_max):+.3f} dB)")
print(f"Desvio na banda de rejeição (a partir de {freq_corte + delta_f} Hz): "
      f"pior caso {atenuacao:.1f} dB (pedido: < {stopband_attenuation} dB) -> {'OK' if atenuacao < stopband_attenuation else 'NÃO atende'}")


# ---------------- Gráfico continuo ----------------
fig, axs = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
curvas = [(s1_cont, s1, f"s1: {f1} Hz"),
          (s2_cont, s2, f"s2: {f2} Hz"),
          (s3_cont, s3, f"s3: {f3} Hz"),
          (S_cont, S[:n_jan], "S = s1 + s2 + s3")]
for ax, (cont, amostras, nome) in zip(axs, curvas):
    ax.plot(t_cont * 1000, cont, label="contínuo (1 MHz)", color="tab:blue")
    ax.plot(t_amostras * 1000, amostras, "o", color="tab:red", markersize=4, label="amostras (8 kHz)")
    ax.set_title(nome)
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
axs[0].legend(loc="upper right", fontsize=8)
axs[-1].set_xlabel("Tempo (ms)")
plt.tight_layout()
plt.savefig("senoides_continuas.png", dpi=150)

# ---------------- Gráfico (só os primeiros 10 ms) ----------------
n_mostrar = int(0.010 * fs)              # 10 ms = 80 amostras

plt.figure(figsize=(10, 4))
plt.plot(t_cont10 * 1000, S_cont10, color="tab:red", linewidth=1, label="S contínuo")
plt.plot(t[:n_mostrar] * 1000, S[:n_mostrar], marker="o", markersize=3,
         label="S amostrado (8 kHz), pontos ligados por retas")
plt.axvspan(4, 8, color="gold", alpha=0.2, label="1 período de S (4 ms)")
plt.legend(loc="upper right", fontsize=8)
plt.title("Sinal S = sen(2π·750·t) + sen(2π·2500·t) + sen(2π·3250·t)  (primeiros 10 ms)")
plt.xlabel("Tempo (ms)")
plt.ylabel("Amplitude")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("sinal_S.png", dpi=150)

# ---------------- Gráfico Método da janela: h = hD · w ----------------
# hD e w foram calculados só para n = 0 ... (N-1)/2; monta os vetores completos (simétricos)
hD_comp = np.concatenate((hD[::-1], hD[1:]))
w_comp = np.concatenate((w[::-1], w[1:]))
n_eixo = np.arange(N) - (N - 1) // 2                       # -26 ... 0 ... +26

fig, axs = plt.subplots(3, 1, figsize=(11, 9), sharex=True)

axs[0].stem(n_eixo, hD_comp, markerfmt=".")
axs[0].set_title(f"hD(n): passa-baixas ideal truncado em N = {N} amostras (= janela retangular), corte em {freq_corte_hD * sampling_frequency:.0f} Hz")

axs[1].stem(n_eixo, w_comp, linefmt="tab:orange", markerfmt=".")
axs[1].set_title(f"w(n): janela de Hamming (N = {N})")

axs[2].stem(n_eixo, h, linefmt="tab:green", markerfmt=".")
axs[2].set_title("h(n) = hD(n) · w(n)")
axs[2].set_xlabel("n (posição em relação ao centro do filtro)")

for ax in axs:
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("metodo_janela.png", dpi=150)

# ---------------- Gráfico FFT ----------------
"""fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax1.stem(freqs_unha, amp_unha, markerfmt=" ")
ax1.set_title(f"Espectro de S: DFT na unha ({N_trecho} amostras, resolução {fs / N_trecho:.0f} Hz)")
ax1.set_ylabel("Amplitude")
ax1.grid(True, alpha=0.3)
ax2.plot(freqs_fft, amp_fft)
ax2.set_title(f"Espectro de S: FFT do NumPy ({len(S)} amostras, resolução {fs / len(S):.3f} Hz)")
ax2.set_xlabel("Frequência (Hz)")
ax2.set_ylabel("Amplitude")
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("espectro_S.png", dpi=150)

grafico_dft(S[:800], fs, 750, 64, "dft_750Hz.png")
grafico_dft(S[:800], fs, 760, 64, "dft_760Hz.png")
grafico_dft(S[:800], fs, 800, 64, "dft_800Hz.png")
"""


# ---------------- Filtragem: S passando pelo filtro FIR ----------------
ty = np.arange(len(y)) / fs              # eixo de tempo da saída (s)
th = np.arange(len(h)) / fs              # eixo de tempo do filtro (s)
print(f"\nS: {len(S)} amostras | h: {len(h)} | y: {len(y)} amostras")

n_ms = 15                                # mostra os primeiros 15 ms
nS = int(n_ms / 1000 * fs)               # 80 amostras

fig, axs = plt.subplots(3, 1, figsize=(10, 9), sharex=True, sharey=True)

axs[0].plot(t[:nS] * 1000, S[:nS], "o-", markersize=3)
axs[0].set_title("a) Sinal original S")

axs[1].stem(th * 1000, h)
axs[1].set_title(f"b) Filtro FIR h (resposta ao impulso, {N} coeficientes)")

axs[2].plot(ty[:nS] * 1000, y[:nS], "o-", markersize=3, color="tab:green")
axs[2].set_title("c) Saída y = S * h")
axs[2].set_xlabel("Tempo (ms)")

for ax in axs:
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)

# Marcações: períodos de 4 ms em S; transiente + períodos de 4 ms em y
T_S = 4                                   # período de S (ms)
fim_trans = (len(h) - 1) / fs * 1000      
axs[0].axvspan(0, T_S, color="gold", alpha=0.2, label="1º período (4 ms)")
axs[0].axvspan(T_S, 2 * T_S, color="tab:orange", alpha=0.15, label="2º período (4 ms)")
axs[2].axvspan(0, fim_trans, color="tab:red", alpha=0.2, label=f"transiente ({len(h) - 1} amostras)")
axs[2].axvspan(fim_trans, fim_trans + T_S, color="gold", alpha=0.2, label="1º período (4 ms)")
axs[2].axvspan(fim_trans + T_S, fim_trans + 2 * T_S, color="tab:orange", alpha=0.15,
               label="2º período (4 ms)")
axs[0].legend(loc="upper right", fontsize=8)
axs[2].legend(loc="upper right", fontsize=8)

plt.tight_layout()
plt.savefig("filtragem_tempo.png", dpi=150)

# ---------------- Espectros de S, de y e resposta do filtro ----------------
N_esp = 800                               # 100 ms = 25 períodos de 4 ms -> resolução de 10 Hz
ini_y = len(h) - 1                        # pula o transiente de y (11 amostras)

freqs_S, amp_S = dft_amplitude(S[:N_esp], fs)
freqs_y, amp_y = dft_amplitude(y[ini_y:ini_y + N_esp], fs)

print("\nfrequência | amplitude em S | amplitude em y | ganho previsto H(f)")
for f in [f1, f2, f3]:
    k = int(f * N_esp / fs)               # índice da frequência f no vetor do espectro
    g = resposta_frequencia(h, fs, [f])[0]
    print(f"{f:7d} Hz |     {amp_S[k]:.4f}     |     {amp_y[k]:.4f}     |      {g:.4f}")

freqs_H = np.arange(0, fs / 2 + 1, 10)   # 0 a 4000 Hz, de 10 em 10 Hz
H = resposta_frequencia(h, fs, freqs_H)

fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

axs[0].stem(freqs_S, amp_S, markerfmt=" ", basefmt=" ")
axs[0].set_title(f"a) Espectro de S ({N_esp} amostras)")
axs[0].set_ylabel("Amplitude")
axs[0].set_ylim(0, 1.15)

axs[1].stem(freqs_y, amp_y, markerfmt=" ", basefmt=" ", linefmt="tab:green")
axs[1].set_title(f"b) Espectro de y ({N_esp} amostras, depois do transiente)")
axs[1].set_ylabel("Amplitude")
axs[1].set_ylim(0, 1.15)

axs[2].plot(freqs_H, H, color="tab:purple")
axs[2].set_title("c) Resposta em frequência do filtro |H(f)|")
axs[2].set_ylabel("Ganho")
axs[2].set_xlabel("Frequência (Hz)")
axs[2].set_ylim(0, 1.15)

for ax in axs:
    ax.grid(True, alpha=0.3)
for f in [f1, f2, f3]:                    # marca as 3 frequências só no gráfico do filtro
    axs[2].axvline(f, color="tab:red", linestyle="--", linewidth=0.8)

plt.tight_layout()
plt.savefig("espectros_S_y_H.png", dpi=150)

plt.show()