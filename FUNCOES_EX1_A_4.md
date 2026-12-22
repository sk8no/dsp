# Funções dos exercícios 1 a 4

Este documento lista as funções escritas nos exercícios 1 a 4, na ordem em que aparecem em cada script. Ele complementa o [`dsp5/IMPLEMENTACAO.md`](dsp5/IMPLEMENTACAO.md), que faz o mesmo para o exercício 5. A visão por tema, com todos os exercícios juntos, está no [`BIBLIOTECA.md`](BIBLIOTECA.md).

Notação (a mesma do `IMPLEMENTACAO.md`):

**`função`**: o que ela faz.  
→ papel dela no exercício.  
⇒ gráfico gravado, quando houver.  
• `função de biblioteca`: o que ela faz ali (ou a equivalente pronta usada para conferir).  
&emsp;&emsp;↳ **`subfunção`**: função chamada por dentro da anterior.

> **Histórico.** Os scripts dos exercícios 1 a 4 (na raiz `DSP/`) guardam as versões **na unha**, com laços explícitos, e rodam sozinhos. Desde a reorganização, o `dsp3.py` e o `dsp4.py` têm dentro deles as funções na unha que antes importavam do `dsp_utils.py`, e o `dsp4.py` lê o `ECGtest03.txt` da pasta `dados/`; fora isso, ficam como foram entregues e não vão ser corrigidos. As linhas marcadas como "Observação" e "Detalhe" registram pequenos defeitos notados ao catalogar (variáveis globais, divisor, barra de 0 Hz) e podem ser desconsideradas.
>
> O `dsp_utils.py` tem as mesmas funções, com os mesmos nomes, entradas e saídas, feitas com NumPy e SciPy (o laço equivalente fica num comentário); é a versão que a interface usa. Na **Lista 1** (`dsp5/lista1.py`) cada exercício virou passos com parâmetros, e os números conferem com os dos scripts. O ECG-3c (exercício 5) usa do `dsp_utils.py` só `espectro` e `resposta_frequencia`. A visão por tema, com as duas versões lado a lado, está no [`BIBLIOTECA.md`](BIBLIOTECA.md).

"Na unha" quer dizer que a conta foi escrita com laços explícitos, sem a função pronta da biblioteca, para mostrar o que acontece por dentro. Nesses casos, a equivalente pronta aparece como **≈ `função`**.

## Onde está cada coisa

| Arquivo | Conteúdo |
|---|---|
| `dsp_utils.py` (raiz) | as funções abaixo, com NumPy e SciPy, usadas pela interface: convolução, DFT, resposta em frequência, FFT normalizada, notch, filtro IIR, as do exercício 1, a DFT passo a passo e o `projetar_fir_janela` |
| `dsp5/lista1.py` | os exercícios 1 a 4 em passos com parâmetros, para a Lista 1 da interface |
| `dsp1.py` | estatística, correlação, autocorrelação, quantização, extração de uma senoide no ruído |
| `dsp2.py` | convolução |
| `dsp3.py` | convolução, DFT e resposta em frequência (na unha, dentro do script), DFT passo a passo, projeto de FIR pelo método da janela, filtragem |
| `dsp4.py` | leitura de ECG (`dados/ECGtest03.txt`), reamostragem, projeto de notch IIR por polos e zeros, resposta em frequência (na unha, dentro do script) |

Cada script tem as suas próprias funções na unha e não importa mais nada do `dsp_utils.py`. As funções que foram reaproveitadas existem também no `dsp_utils.py`, na versão com biblioteca.

---

## Exercício 1: estatística, correlação e quantização (`dsp1.py`)

Sinais: senoide x1 de 1 Vpp e 17 Hz, ruído uniforme x2 de 5 Vpp, e a soma x = x1 + x2, amostrados a 1000 Hz.

### Estatística

**1. `media(x)`**: soma as amostras e divide por N.  
→ média de x1 e x2.  
• ≈ `np.mean(x)`.

**2. `variancia(x)`**: média dos quadrados das distâncias até a média (divide por N).  
→ variância de x1 e x2.  
• ≈ `np.var(x)` (com `ddof=0`, que é o padrão).  
&emsp;&emsp;↳ **`media`**.

**3. `desvio_padrao(x)`**: raiz da variância.  
• ≈ `np.std(x)`.  
&emsp;&emsp;↳ **`variancia`**.

### Correlação entre dois sinais

**4. `correlacao(a, b)`**: multiplica amostra por amostra e soma tudo.  
→ mostra que x1 se parece consigo mesma, quase nada com o ruído, e que continua "dentro" de x.  
• ≈ `np.dot(a, b)`.

**5. `covariancia(a, b)`**: correlação dos dois sinais depois de tirar a média de cada um, dividida por N.  
→ só para comparar com a correlação e com a variância (não era pedida).  
• ≈ `np.cov(a, b, bias=True)[0, 1]`.  
&emsp;&emsp;↳ **`media`**.

**6. `coef_correlacao(a, b)`**: covariância dividida pelos dois desvios padrão; o resultado fica entre −1 e +1.  
→ mostra que o coeficiente não depende da escala (x1 com 10·x1 dá 1) e muda de sinal com a inversão (x1 com −x1 dá −1).  
• `np.corrcoef(a, b)[0, 1]`: impresso ao lado, para conferir.  
&emsp;&emsp;↳ **`covariancia`**, **`desvio_padrao`**.

### Autocorrelação

**7. `atrasar(x, k)`**: desloca o sinal k amostras para a direita; entram zeros no começo, saem amostras no fim, e o tamanho fica igual.  
• ≈ `np.concatenate([np.zeros(k), x[:-k]])`.

**8. `autocorrelacao(x, K)`**: para cada atraso k de 0 a K−1, correlaciona o sinal com ele mesmo atrasado e divide por N−k. Assim R[0] é a potência média, em V².  
→ autocorrelação de x1, x2 e x.  
⇒ `autocorrelacao.png`.  
• ≈ `np.correlate(x, x, "full")[N-1:N-1+K] / (N - np.arange(K))`.  
&emsp;&emsp;↳ **`correlacao`**, **`atrasar`**.

Detalhe: dividir por N−k dá o estimador "sem viés". O exercício 5 (`estimar_ar_yule_walker`) divide por N, o estimador "com viés", que garante um modelo AR estável. Ver o `BIBLIOTECA.md`.

### Quantização

**9. `quantizar(x, n_bits, v_min, v_max)`**: satura nos limites, calcula o código digital (arredondando) e converte de volta para tensão.  
→ quantiza x1 com 6 bits e mede o erro máximo, que deve ser Δ/2 (trecho comentado no script).  
• ≈ `v_min + np.round((np.clip(x, v_min, v_max) - v_min) / delta) * delta`.

### Extração da senoide escondida no ruído

**10. `media_movel(R, w)`**: cada ponto vira a média dele com os vizinhos, numa janela centrada de w pontos. Nas pontas a janela encolhe (só usa os pontos que existem).  
→ suaviza a autocorrelação antes de procurar o pico.  
• ≈ `np.convolve(R, np.ones(w) / w, mode="same")`, mas atenção: o `np.convolve` completa as pontas com zeros, e esta função não.  
&emsp;&emsp;↳ **`media`**.

**11. `primeiro_lobulo(S)`**: anda pela autocorrelação suavizada a partir de k = 0: desce até ficar negativa, atravessa o vale e devolve o começo e o fim do primeiro lóbulo positivo.  
→ localiza um período da senoide.

**12. `analisar(R)`**: junta as duas anteriores e calcula período, frequência, amplitude (A = √(2·P)), potências do sinal e do ruído, e a SNR.  
→ extrai a senoide para 4, 40 e 400 períodos e compara com os valores verdadeiros.  
⇒ `autocorrelacao_4_40_400.png`, `deteccao_400.png`.  
&emsp;&emsp;↳ **`media_movel`** (janela 5), **`primeiro_lobulo`**.  
Observação: usa a variável global `fs`.

**13. `gerar_x(n_periodos)`**: gera x = x1 + x2 com a duração pedida, sempre com a mesma semente.  
• `np.random.default_rng(seed=42).uniform`: ruído uniforme reproduzível.  
Observação: usa as variáveis globais `f1`, `fs`, `A1` e `A2`.

⇒ Outros gráficos do script: `sinais_x1_x2.png` (e, nos trechos comentados, `x1_quantizado.png` e `x1_atrasado.png`).

---

## Exercício 2: convolução (`dsp2.py`)

Entrada x(t) = e^(−0,5·t), 33 amostras; resposta ao impulso h com 8 coeficientes.

**1. `convolucao(x, h)`**: para cada instante da saída, soma h[k]·x[n−k] usando só as amostras de x que existem. A saída tem N + M − 1 amostras.  
→ y = x * h.  
⇒ `x_h_y.png`.  
• ≈ `np.convolve(x, h)` (comparação comentada no script: diferença da ordem de 1e-16).  
No `dsp_utils.py`, a versão com biblioteca.

---

## Exercício 3: DFT e filtro FIR (`dsp3.py`)

Sinal S = sen(750 Hz) + sen(2500 Hz) + sen(3250 Hz), fs = 8000 Hz, 6 s.

### Funções que eram importadas do `dsp_utils.py` (hoje dentro do `dsp3.py`)

**`correlacao_freq(x, fs, f)`**: correlaciona x com um cosseno (C) e um seno (D) de frequência f e devolve √(C² + D²), que não depende da fase.  
→ é a "peça" da DFT: quanto de f existe em x.  
• ≈ `abs(np.sum(x * np.exp(-2j * np.pi * f * np.arange(len(x)) / fs)))`.

**`dft_amplitude(x, fs)`**: testa as frequências k·fs/N de 0 a Nyquist e divide por N/2 para ter a amplitude de cada senoide.  
→ espectro "na unha" de 800 amostras (resolução de 10 Hz).  
• ≈ `np.abs(np.fft.rfft(x)) / (N / 2)` com `np.fft.rfftfreq(N, 1 / fs)`.  
&emsp;&emsp;↳ **`correlacao_freq`**.  
Detalhe: nas barras de 0 Hz e de Nyquist a divisão por N/2 dá o dobro do valor certo (o correto seria dividir por N). Não afeta senoides, mas afeta o nível DC.

**`resposta_frequencia(h, fs, freqs)`**: o mesmo teste de `correlacao_freq`, sem normalizar, aplicado aos coeficientes de um filtro FIR: o resultado é o ganho |H(f)| em cada frequência pedida.  
→ verifica a especificação do FIR e prevê o ganho em 750, 2500 e 3250 Hz.  
• ≈ `np.abs(scipy.signal.freqz(h, worN=freqs, fs=fs)[1])`.  
&emsp;&emsp;↳ **`correlacao_freq`**.

### Do próprio script

**1. `dft_passo_a_passo(x, fs, f)`**: a mesma conta da `dft_amplitude`, para uma só frequência, guardando as senoides de teste, os produtos e as somas acumuladas.  
→ material didático para ver a DFT acontecendo.

**2. `grafico_dft(x, fs, f, n_zoom, arquivo)`**: plota o sinal com a senoide de teste, o produto amostra a amostra e as somas acumuladas.  
⇒ `dft_750Hz.png`, `dft_760Hz.png`, `dft_800Hz.png` (trecho comentado no script).  
&emsp;&emsp;↳ **`dft_passo_a_passo`**.

### Partes que ficaram no corpo do script (sem função)

**Projeto do FIR passa-baixas pelo método da janela** (módulo E, slide 72): corte em 1500 Hz, transição de 500 Hz, atenuação > 50 dB → janela de Hamming, N = ⌈3,3/Δf⌉ = 53 coeficientes, corte no meio da transição (1750 Hz). Calcula metade dos coeficientes, hD[n]·w[n], e espelha a outra metade.  
⇒ `metodo_janela.png`.  
• ≈ `scipy.signal.firwin(53, 1750, window="hamming", fs=8000)`.  
É candidata a virar a função `projetar_fir_janela(fc, transicao, fs, janela)`.

**Filtragem** de S pelo FIR, com `convolucao`, e verificação: ripple na banda de passagem, pior caso na banda de rejeição, espectros de S e de y depois do transitório.  
⇒ `senoides_continuas.png`, `sinal_S.png`, `filtragem_tempo.png`, `espectros_S_y_H.png` (e `espectro_S.png`, comentado).  
• `np.fft.rfft` / `np.fft.rfftfreq`: FFT do sinal inteiro, comparada com a DFT na unha.

---

## Exercício 4: ECG, reamostragem e notch IIR (`dsp4.py`)

`dados/ECGtest03.txt` (500 Hz), 15 s iniciais, reamostrado para 1200 Hz (múltiplo de 60 Hz) e filtrado com notch de 60 Hz.

**Leitura e reamostragem** (no corpo do script):  
• `np.loadtxt`: lê as colunas de tempo e ECG.  
• `scipy.signal.resample_poly(ecg - média, 12, 5, padtype="line")`: 500 × 12 / 5 = 1200 Hz. A média sai antes e volta depois, para não criar um degrau nas pontas.  
⇒ `ecg_original.png`, `ecg_reamostrado_janela.png`, `ecg_espectro_reamostragem.png`.

**1. `espectro(x, fs)`**: amplitude de cada senoide pela FFT normalizada, depois de tirar a média.  
→ confere que a reamostragem não mudou o espectro abaixo de 250 Hz e mostra o efeito dos notches.  
• `np.fft.rfft` / `np.fft.rfftfreq`.  
Também no `dsp_utils.py` (é a mesma conta da `dft_amplitude`, só que pela FFT).

**Posição de polos e zeros** (no corpo do script): θ = 2π·60/1200; zeros no círculo unitário em ±θ; polos no mesmo ângulo com raio r = 1 − π·largura/fs.  
⇒ `polos_zeros.png`.

**2. `expandir(raizes)`**: multiplica os fatores (1 − raiz·z⁻¹) um a um. Multiplicar polinômios é convoluir os coeficientes. Avisa se sobrar parte imaginária (raiz sem o par conjugado).  
→ numerador a partir dos zeros e denominador a partir dos polos; conferido com a fórmula fechada [1, −2cos θ, 1] e [1, −2r·cos θ, r²].  
• `np.convolve`: multiplicação de polinômios.  
• ≈ `np.poly(raizes)`.  
No `dsp_utils.py`, a versão com biblioteca.

**3. `termo(c, txt, primeiro=False)`**: formata "± c·txt" para imprimir H(z) e a equação de diferenças.

**4. `filtro_iir(b, a, x)`**: aplica a equação de diferenças y[n] = Σ b[k]·x[n−k] − Σ a[k]·y[n−k] (com a[0] = 1 e condições iniciais nulas).  
→ filtra o ECG com o notch.  
⇒ `ecg_filtrado_tempo.png`, `ecg_espectro_final.png`.  
• ≈ `scipy.signal.lfilter(b, a, x)`.  
No `dsp_utils.py`, a versão com biblioteca.

**Resposta em frequência do notch** (no corpo do script): |H(f)| = |B(f)| / |A(f)|, as duas pelo `resposta_frequencia`. Mede o ganho em 60 Hz e a largura real de 3 dB.  
⇒ `resposta_notch.png`.  
• `scipy.signal.freqz(b, a, worN=f, fs=fs)`: conferência (diferença impressa no terminal).

**5. `projetar_notch(f0, largura, fs)`**: os passos anteriores numa função só: zeros e polos, expansão e normalização para ganho 1 em 0 Hz (K = Σa / Σb).  
→ notch de 180 Hz em cascata; depois 120 e 200 Hz.  
⇒ `ecg_notch_60_180.png`, `ecg_corrigido.png`, `ecg_4_notches.png`.  
• Parecida com `scipy.signal.iirnotch(f0, Q=f0/largura, fs=fs)`, que posiciona os polos por outra fórmula.  
&emsp;&emsp;↳ **`expandir`**.  
No `dsp_utils.py`, a versão com biblioteca.

No exercício 5, o notch foi testado para a rede e descartado: com `filtfilt`, a energia do QRS em 50 Hz vira uma oscilação presa ao batimento, que a promediação não remove. Lá a rede sai com o cancelador adaptativo LMS (`filtrar_rede_lms`).
