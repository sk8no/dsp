import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from scipy import signal

# ---------------- Funções na unha (histórico) ----------------
# Antes importadas do dsp_utils.py. Lá elas passaram a usar NumPy/SciPy; aqui ficam
# as versões originais, com laços explícitos, para o script rodar como foi entregue.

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

# ---------------- Resposta em frequência de um filtro ----------------
def resposta_frequencia(h, fs, freqs):
    # Testa as frequências pedidas, sem normalizar:
    # o resultado é o GANHO do filtro em cada frequência.
    ganho = np.zeros(len(freqs))
    for i in range(len(freqs)):
        ganho[i] = correlacao_freq(h, fs, freqs[i])
    return ganho

# ---------------- Leitura do arquivo ----------------
pasta = Path(__file__).parent              # pasta onde está o dsp4.py
dados = np.loadtxt(pasta / "dados" / "ECGtest03.txt")   # arquivos de entrada em DSP/dados
t = dados[:, 0]                           # 1ª coluna: tempo (s)
ecg = dados[:, 1]                         # 2ª coluna: sinal de ECG

fs = 1 / (t[1] - t[0])                    # frequência de amostragem a partir do tempo
print(f"{len(ecg)} amostras | fs = {fs:.0f} Hz | duração = {len(ecg) / fs:.2f} s")
print(f"mín = {ecg.min():.2f} | máx = {ecg.max():.2f} | média = {ecg.mean():.2f}")

# ---------------- Usa só os 15 s iniciais ----------------
duracao = 15                              # s (pedido no enunciado)
n15 = int(round(duracao * fs))            # 7500 amostras
t = t[:n15]
ecg = ecg[:n15]
print(f"Trecho usado: {len(ecg)} amostras | duração = {len(ecg) / fs:.2f} s")

# ---------------- Reamostragem: 500 Hz -> 1200 Hz ----------------
fs_novo = 1200                            # múltiplo de 60 Hz (pedido no enunciado)
media_ecg = np.mean(ecg)                  # tira o nível DC antes de reamostrar
ecg_1200 = signal.resample_poly(ecg - media_ecg, 12, 5, padtype="line") + media_ecg   # 500 x 12 / 5 = 1200 Hz
t_1200 = np.arange(len(ecg_1200)) / fs_novo
print(f"Reamostrado: {len(ecg_1200)} amostras | fs = {fs_novo} Hz | duração = {len(ecg_1200) / fs_novo:.2f} s")

# ---------------- Gráfico sinal original----------------
fig, (ax1) = plt.subplots(1, 1, figsize=(12, 7))

ax1.plot(t, ecg, linewidth=0.6)
ax1.set_title(f"ECGtest03 - {duracao} s iniciais")
ax1.set_xlabel("Tempo (s)")
ax1.set_ylabel("Amplitude")
ax1.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("ecg_original.png", dpi=150)

# ---------------- Gráfico de 0,8 a 1 s: original e reamostrado, separados ----------------
t_ini, t_fim = 0.8, 1.0
jan_orig = (t >= t_ini) & (t <= t_fim)            # amostras originais dentro da janela
jan_novo = (t_1200 >= t_ini) & (t_1200 <= t_fim)  # amostras reamostradas dentro da janela

# As hastes saem da base do gráfico (e não do zero): com o sinal em ~102,
# hastes a partir do zero esmagariam a variação do ECG no topo do gráfico.
base = np.floor(min(ecg[jan_orig].min(), ecg_1200[jan_novo].min()))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True, sharey=True)

ax1.stem(t[jan_orig], ecg[jan_orig], bottom=base, basefmt=" ")
ax1.set_title(f"Original ({fs:.0f} Hz): {jan_orig.sum()} amostras em {t_fim - t_ini:.1f} s")
ax1.set_ylabel("Amplitude")

ax2.stem(t_1200[jan_novo], ecg_1200[jan_novo], bottom=base, basefmt=" ",
         linefmt="tab:orange", markerfmt="o")
ax2.set_title(f"Reamostrado ({fs_novo} Hz): {jan_novo.sum()} amostras em {t_fim - t_ini:.1f} s")
ax2.set_xlabel("Tempo (s)")
ax2.set_ylabel("Amplitude")

for ax in (ax1, ax2):
    ax.set_ylim(bottom=base)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("ecg_reamostrado_janela.png", dpi=150)

# ---------------- Conferência: espectro antes e depois da reamostragem ----------------
def espectro(x, fs):
    # Amplitude de cada senoide (FFT normalizada), sem a média (nível DC)
    x0 = x - np.mean(x)
    amp = np.abs(np.fft.rfft(x0)) / (len(x0) / 2)
    freqs = np.fft.rfftfreq(len(x0), 1 / fs)
    return freqs, amp

f_500, A_500 = espectro(ecg, fs)
f_1200, A_1200 = espectro(ecg_1200, fs_novo)
dB = lambda a: 20 * np.log10(a + 1e-12)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

ax1.plot(f_1200, dB(A_1200), color="tab:orange", linewidth=0.8, label=f"reamostrado ({fs_novo} Hz)")
ax1.plot(f_500, dB(A_500), color="tab:blue", linewidth=0.8, alpha=0.7, label=f"original ({fs:.0f} Hz)")
ax1.axvline(fs / 2, color="tab:red", linestyle="--", linewidth=1, label=f"Nyquist original ({fs / 2:.0f} Hz)")
ax1.axvline(fs_novo / 2, color="gray", linestyle="--", linewidth=1, label=f"Nyquist novo ({fs_novo / 2:.0f} Hz)")
ax1.set_title("Espectro do ECG antes e depois da reamostragem (dB)")
ax1.set_xlabel("Frequência (Hz)")
ax1.set_ylabel("Amplitude (dB)")
ax1.set_ylim(-140, 10)
ax1.legend(loc="upper right", fontsize=8)

zoom_500 = f_500 <= 100
zoom_1200 = f_1200 <= 100
ax2.plot(f_500[zoom_500], A_500[zoom_500], color="tab:blue", linewidth=1.5, label="original")
ax2.plot(f_1200[zoom_1200], A_1200[zoom_1200], color="tab:orange", linewidth=0.8, linestyle="--",
         label="reamostrado")
ax2.set_title("Zoom de 0 a 100 Hz (escala linear): os dois espectros devem coincidir")
ax2.set_xlabel("Frequência (Hz)")
ax2.set_ylabel("Amplitude")
ax2.legend(loc="upper right", fontsize=8)

for ax in (ax1, ax2):
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("ecg_espectro_reamostragem.png", dpi=150)

# ---------------- Especificação do filtro notch ----------------
f_notch = 60              # (a) frequência a eliminar (Hz)
largura_3dB = 5          # (b) largura de 3 dB: ±5 Hz em volta de 60 Hz -> 55 a 65 Hz (Hz)
fs_filtro = fs_novo       # (c) frequência de amostragem: 1200 Hz (múltiplo de 60)

print(f"\nFiltro notch: f_notch = {f_notch} Hz | largura de 3 dB = {largura_3dB} Hz "
      f"({f_notch - largura_3dB / 2:.0f} a {f_notch + largura_3dB / 2:.0f} Hz) | fs = {fs_filtro} Hz")

# ---------------- Posição dos zeros e polos no plano Z ----------------
# Frequência angular digital e cosseno correspondente.
theta = 2 * np.pi * f_notch / fs_filtro          # ângulo de 60 Hz no círculo (rad)
# Raio dos polos: aproximação para largura de 3 dB (rad/amostra)
# r ≈ 1 − π·(largura)/fs
r = 1 - np.pi * largura_3dB / fs_filtro          # raio dos polos (aproximação)

zero1 = np.cos(theta) + 1j * np.sin(theta)       # zeros: em cima do círculo (raio 1)
zero2 = np.cos(theta) - 1j * np.sin(theta)
polo1 = r * zero1                                # polos: mesmo ângulo, raio r
polo2 = r * zero2

print(f"Ângulo: theta = {theta:.4f} rad = {np.degrees(theta):.1f}°")
print(f"Raio dos polos: r = {r:.4f}")
print(f"Zeros: {zero1:.4f} e {zero2:.4f}")
print(f"Polos: {polo1:.4f} e {polo2:.4f}")

# ---------------- Diagrama de polos e zeros ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
for ax, titulo in [(ax1, "Plano Z completo"), (ax2, "Zoom perto de 60 Hz")]:
    ang = np.linspace(0, 2 * np.pi, 1000)
    ax.plot(np.cos(ang), np.sin(ang), color="gray", linewidth=1, label="círculo unitário")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.plot([zero1.real, zero2.real], [zero1.imag, zero2.imag], "o", markersize=10,
            markerfacecolor="none", markeredgewidth=2, color="tab:blue", label="zeros")
    ax.plot([polo1.real, polo2.real], [polo1.imag, polo2.imag], "x", markersize=10,
            markeredgewidth=2, color="tab:red", label="polos")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("Parte real")
    ax.set_ylabel("Parte imaginária")
    ax.set_title(titulo)

# Plano completo: marca algumas frequências no círculo e o ângulo de 60 Hz
ax1.set_xlim(-1.3, 1.3)
ax1.set_ylim(-1.3, 1.3)
for f, txt in [(0, "0 Hz"), (fs_filtro / 4, f"{fs_filtro / 4:.0f} Hz"),
               (fs_filtro / 2, f"{fs_filtro / 2:.0f} Hz (Nyquist)")]:
    a = 2 * np.pi * f / fs_filtro
    ax1.annotate(txt, (np.cos(a), np.sin(a)), textcoords="offset points", xytext=(5, 5), fontsize=8)
ax1.plot([0, zero1.real], [0, zero1.imag], "--", color="tab:blue", linewidth=0.8)
ax1.annotate(f"θ = {np.degrees(theta):.0f}° ({f_notch} Hz)", (0.35, 0.05), fontsize=8, color="tab:blue")
ax1.legend(loc="lower left", fontsize=8)

# Zoom: mostra a distância entre o zero e o polo
ax2.set_xlim(zero1.real - 0.08, zero1.real + 0.05)
ax2.set_ylim(zero1.imag - 0.08, zero1.imag + 0.05)
ax2.annotate("zero (raio 1)", (zero1.real, zero1.imag), textcoords="offset points",
             xytext=(8, 4), fontsize=8, color="tab:blue")
ax2.annotate(f"polo (raio {r:.3f})", (polo1.real, polo1.imag), textcoords="offset points",
             xytext=(8, -12), fontsize=8, color="tab:red")

plt.tight_layout()
plt.savefig("polos_zeros.png", dpi=150)

# ---------------- Função de transferência: expandindo polos e zeros ----------------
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

zeros = [zero1, zero2]
polos = [polo1, polo2]

num = expandir(zeros)                                  # numerador (zeros), ainda sem K
den = expandir(polos)                                  # denominador (polos)

"""
# caso especifico com 2 polos e 2 zeros (conjugados)
# (z - p1)(z - p2) = z² - (p1 + p2)·z + p1·p2  -> dividindo por z²: 1 - (p1 + p2)·z⁻¹ + p1·p2·z⁻²
num = np.array([1, -(zero1 + zero2), zero1 * zero2])   # numerador (zeros), ainda sem K
den = np.array([1, -(polo1 + polo2), polo1 * polo2])   # denominador (polos)
"""

#print(f"\nNumerador (complexo): {num}")
#print(f"Denominador (complexo): {den}")

num = num.real                                         # a parte imaginária deu zero: fica só a real
den = den.real

# Conferência com a fórmula fechada
print(f"Numerador:   {num}   | fórmula: [1, -2cosθ, 1] = [1, {-2 * np.cos(theta):.8f}, 1]")
print(f"Denominador: {den}   | fórmula: [1, -2r·cosθ, r²] = [1, {-2 * r * np.cos(theta):.8f}, {r ** 2:.8f}]")

# Normalização: ganho 1 em 0 Hz (z = 1 -> H(1) = soma do numerador / soma do denominador)
K = sum(den) / sum(num)
b = K * num                                            # coeficientes finais do numerador
a = den                                                # coeficientes finais do denominador
print(f"K = {K:.6f}")
print(f"b = {b}")
print(f"a = {a}")

# ---------------- Função de transferência e equação de diferenças (texto) ----------------
def termo(c, txt, primeiro=False):
    # Formata um termo "± c·txt" (o primeiro sai sem o sinal de +)
    if primeiro:
        return f"{c:.6f}{txt}"
    return f" {'-' if c < 0 else '+'} {abs(c):.6f}{txt}"

num_txt = "".join(termo(c, "" if k == 0 else f"·z^-{k}", k == 0) for k, c in enumerate(b))
den_txt = "".join(termo(c, "" if k == 0 else f"·z^-{k}", k == 0) for k, c in enumerate(a))
print("\nFunção de transferência:\n")
print(f"       {num_txt}")
print(f"H(z) = {'-' * max(len(num_txt), len(den_txt))}")
print(f"       {den_txt}")

# Os coeficientes de y trocam de sinal ao passar para o outro lado
eq = "".join(termo(c, "·x[n]" if k == 0 else f"·x[n-{k}]", k == 0) for k, c in enumerate(b))
eq += "".join(termo(-c, f"·y[n-{k}]") for k, c in enumerate(a) if k > 0)
print(f"\nEquação de diferenças:\n\ny[n] = {eq}")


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

# ---------------- Resposta em frequência do notch: H(f) = B(f) / A(f) ----------------
f_H = np.arange(0, fs_filtro / 2 + 0.1, 0.1)              # 0 a 600 Hz, de 0,1 em 0,1 Hz
H_notch = resposta_frequencia(b, fs_filtro, f_H) / resposta_frequencia(a, fs_filtro, f_H)
H_notch_dB = 20 * np.log10(H_notch + 1e-12)

# Medidas: ganho em 60 Hz e largura real de 3 dB
abaixo_3dB = f_H[H_notch < 1 / np.sqrt(2)]
print(f"Ganho em {f_notch} Hz: {H_notch[np.argmin(abs(f_H - f_notch))]:.2e}")
print(f"Largura de 3 dB medida: {abaixo_3dB.max() - abaixo_3dB.min():.1f} Hz "
      f"({abaixo_3dB.min():.1f} a {abaixo_3dB.max():.1f} Hz)")
print(f"Ganho em 0 Hz: {H_notch[0]:.4f} | em 120 Hz: {H_notch[np.argmin(abs(f_H - 120))]:.4f} "
      f"| em 180 Hz: {H_notch[np.argmin(abs(f_H - 180))]:.4f}")

# Conferência com o SciPy
_, H_scipy = signal.freqz(b, a, worN=f_H, fs=fs_filtro)
print(f"Maior diferença para o scipy.signal.freqz: {np.max(np.abs(H_notch - np.abs(H_scipy))):.1e}")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8))
ax1.plot(f_H, H_notch_dB)
ax1.set_title("Resposta em frequência do notch (dB)")
ax1.set_xlabel("Frequência (Hz)")
ax1.set_ylabel("Ganho (dB)")
ax1.set_ylim(-60, 5)

zoom = (f_H >= 30) & (f_H <= 90)
ax2.plot(f_H[zoom], H_notch[zoom])
ax2.axhline(1 / np.sqrt(2), color="tab:red", linestyle="--", linewidth=0.8, label="-3 dB (0,707)")
ax2.axvspan(f_notch - largura_3dB / 2, f_notch + largura_3dB / 2, color="gold", alpha=0.25,
            label=f"especificação: {f_notch - largura_3dB / 2:.0f} a {f_notch + largura_3dB / 2:.0f} Hz")
ax2.set_title("Zoom de 30 a 90 Hz (escala linear)")
ax2.set_xlabel("Frequência (Hz)")
ax2.set_ylabel("Ganho")
ax2.legend(loc="lower left", fontsize=8)
for ax in (ax1, ax2):
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("resposta_notch.png", dpi=150)

# ---------------- Filtragem do ECG com o notch ----------------
# Tira o nível DC antes de filtrar (evita o transitório do degrau de 0 para ~102) e devolve depois
ecg_filtrado = filtro_iir(b, a, ecg_1200 - media_ecg) + media_ecg

fig, axs = plt.subplots(3, 1, figsize=(12, 10))
axs[0].plot(t_1200, ecg_1200, linewidth=0.5, label="original (reamostrado)")
axs[0].plot(t_1200, ecg_filtrado, linewidth=0.5, label="filtrado (notch 60 Hz)")
axs[0].set_title(f"ECG: {duracao} s")
axs[0].legend(loc="upper right", fontsize=8)

jan = t_1200 <= 3
axs[1].plot(t_1200[jan], ecg_1200[jan], linewidth=0.8, label="original")
axs[1].plot(t_1200[jan], ecg_filtrado[jan], linewidth=1.2, label="filtrado")
axs[1].set_title("Primeiros 3 s")
axs[1].legend(loc="upper right", fontsize=8)

jan2 = (t_1200 >= 0.8) & (t_1200 <= 1.0)
axs[2].plot(t_1200[jan2], ecg_1200[jan2], "o-", markersize=2, linewidth=0.8, label="original")
axs[2].plot(t_1200[jan2], ecg_filtrado[jan2], "o-", markersize=2, linewidth=1.2, label="filtrado")
axs[2].set_title("Zoom de 0,8 a 1,0 s")
axs[2].set_xlabel("Tempo (s)")
axs[2].legend(loc="upper right", fontsize=8)

for ax in axs:
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("ecg_filtrado_tempo.png", dpi=150)

# ---------------- Espectro: original (500 Hz) x final (1200 Hz, filtrado) ----------------
f_orig, A_orig = espectro(ecg, fs)
f_fim, A_fim = espectro(ecg_filtrado, fs_novo)

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

ax1.plot(f_orig, dB(A_orig), color="tab:blue", linewidth=0.7, label=f"original ({fs:.0f} Hz)")
ax1.plot(f_fim, dB(A_fim), color="tab:orange", linewidth=0.7, alpha=0.8,
         label=f"reamostrado ({fs_novo} Hz) + notch")
for f in [60, 120, 180, 200]:
    ax1.axvline(f, color="gray", linestyle=":", linewidth=0.8)
    ax1.annotate(f"{f} Hz", (f, 5), fontsize=8, ha="center")
ax1.set_title("Espectro do ECG: original x final (dB)")
ax1.set_xlabel("Frequência (Hz)")
ax1.set_ylabel("Amplitude (dB)")
ax1.set_ylim(-120, 10)
ax1.legend(loc="upper right", fontsize=8)

zoom_o = (f_orig >= 40) & (f_orig <= 80)
zoom_f = (f_fim >= 40) & (f_fim <= 80)
ax2.plot(f_orig[zoom_o], dB(A_orig[zoom_o]), color="tab:blue", linewidth=1, label="original")
ax2.plot(f_fim[zoom_f], dB(A_fim[zoom_f]), color="tab:orange", linewidth=1, label="final")
ax2.axvspan(55, 65, color="gold", alpha=0.25, label="largura de 3 dB do notch (55 a 65 Hz)")
ax2.set_title("Zoom de 40 a 80 Hz")
ax2.set_xlabel("Frequência (Hz)")
ax2.set_ylabel("Amplitude (dB)")
ax2.legend(loc="upper right", fontsize=8)

for ax in (ax1, ax2):
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("ecg_espectro_final.png", dpi=150)

# ---------------- Função para projetar um notch (mesmos passos do de 60 Hz) ----------------
def projetar_notch(f0, largura, fs):
    theta = 2 * np.pi * f0 / fs                       # ângulo da frequência
    r = 1 - np.pi * largura / fs                      # raio dos polos
    zero = np.cos(theta) + 1j * np.sin(theta)
    zeros = [zero, np.conj(zero)]                     # par conjugado
    polos = [r * zero, r * np.conj(zero)]
    num = expandir(zeros)
    den = expandir(polos)
    K = sum(den) / sum(num)                           # ganho 1 em 0 Hz
    return K * num, den

# ---------------- Segundo notch: 180 Hz, aplicado em cascata ----------------
b_180, a_180 = projetar_notch(180, largura_3dB, fs_filtro)
print(f"\nNotch de 180 Hz: b = {b_180} | a = {a_180}")

ecg_filtrado_2 = filtro_iir(b_180, a_180, ecg_filtrado - media_ecg) + media_ecg

f_1, A_1 = espectro(ecg_filtrado, fs_novo)
f_2, A_2 = espectro(ecg_filtrado_2, fs_novo)
for f in [60, 120, 180, 200]:
    s = (f_1 > f - 1) & (f_1 < f + 1)
    print(f"{f:3d} Hz: só 60 Hz = {dB(A_1[s].max()):6.1f} dB | 60 + 180 Hz = {dB(A_2[s].max()):6.1f} dB")

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
jan2 = (t_1200 >= 0.8) & (t_1200 <= 1.0)
ax1.plot(t_1200[jan2], ecg_1200[jan2], linewidth=0.6, color="tab:gray", label="original")
ax1.plot(t_1200[jan2], ecg_filtrado[jan2], linewidth=1, label="notch 60 Hz")
ax1.plot(t_1200[jan2], ecg_filtrado_2[jan2], linewidth=1.5, color="tab:green", label="notch 60 + 180 Hz")
ax1.set_title("ECG de 0,8 a 1,0 s")
ax1.set_xlabel("Tempo (s)")
ax1.set_ylabel("Amplitude")
ax1.legend(loc="upper right", fontsize=8)

ax2.plot(f_1, dB(A_1), linewidth=0.7, label="notch 60 Hz")
ax2.plot(f_2, dB(A_2), linewidth=0.7, color="tab:green", alpha=0.8, label="notch 60 + 180 Hz")
ax2.set_xlim(0, 300)
ax2.set_ylim(-120, 0)
ax2.set_title("Espectro (dB)")
ax2.set_xlabel("Frequência (Hz)")
ax2.set_ylabel("Amplitude (dB)")
ax2.legend(loc="upper right", fontsize=8)
for ax in (ax1, ax2):
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("ecg_notch_60_180.png", dpi=150)

# ---------------- ECG corrigido (notch 60 + 180 Hz) ----------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7))

ax1.plot(t_1200, ecg_filtrado_2, linewidth=0.7, color="tab:green")
ax1.set_title(f"ECG corrigido (notch 60 Hz + 180 Hz): {duracao} s")

jan = t_1200 <= 3
ax2.plot(t_1200[jan], ecg_filtrado_2[jan], linewidth=1, color="tab:green")
ax2.set_title("Primeiros 3 s")
ax2.set_xlabel("Tempo (s)")

for ax in (ax1, ax2):
    ax.set_ylabel("Amplitude")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("ecg_corrigido.png", dpi=150)

# ---------------- Mais notches: 120 e 200 Hz, em cascata ----------------
ecg_filtrado_4 = ecg_filtrado_2.copy()           # parte do sinal já limpo em 60 e 180 Hz
for f0 in [120, 200]:
    b_n, a_n = projetar_notch(f0, largura_3dB, fs_filtro)
    ecg_filtrado_4 = filtro_iir(b_n, a_n, ecg_filtrado_4 - media_ecg) + media_ecg

f_2, A_2 = espectro(ecg_filtrado_2, fs_novo)
f_4, A_4 = espectro(ecg_filtrado_4, fs_novo)
print("frequência | original | 60+180 Hz | 60+120+180+200 Hz")
f_o, A_o = espectro(ecg_1200, fs_novo)
for f in [60, 120, 180, 200, 240, 260]:
    s = (f_4 > f - 1) & (f_4 < f + 1)
    print(f"{f:6d} Hz | {dB(A_o[s].max()):7.1f} | {dB(A_2[s].max()):8.1f}  | {dB(A_4[s].max()):8.1f}")

fig, axs = plt.subplots(3, 1, figsize=(12, 11))
jan2 = (t_1200 >= 0.8) & (t_1200 <= 1.0)
axs[0].plot(t_1200[jan2], ecg_filtrado_2[jan2], linewidth=1, label="notch 60 + 180 Hz")
axs[0].plot(t_1200[jan2], ecg_filtrado_4[jan2], linewidth=1.5, color="tab:green",
            label="notch 60 + 120 + 180 + 200 Hz")
axs[0].set_title("ECG de 0,8 a 1,0 s")
axs[0].set_xlabel("Tempo (s)")
axs[0].legend(loc="upper right", fontsize=8)

jan = t_1200 <= 3
axs[1].plot(t_1200[jan], ecg_filtrado_4[jan], linewidth=1, color="tab:green")
axs[1].set_title("ECG com os 4 notches: primeiros 3 s")
axs[1].set_xlabel("Tempo (s)")

axs[2].plot(f_2, dB(A_2), linewidth=0.7, label="notch 60 + 180 Hz")
axs[2].plot(f_4, dB(A_4), linewidth=0.7, color="tab:green", alpha=0.8, label="notch 60 + 120 + 180 + 200 Hz")
axs[2].set_xlim(0, 600)
axs[2].set_ylim(-120, 0)
axs[2].set_title("Espectro (dB)")
axs[2].set_xlabel("Frequência (Hz)")
axs[2].legend(loc="upper right", fontsize=8)
for ax in axs:
    ax.set_ylabel("Amplitude" if ax is not axs[2] else "Amplitude (dB)")
    ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("ecg_4_notches.png", dpi=150)

plt.show()
