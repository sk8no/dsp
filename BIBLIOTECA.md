# Catálogo da biblioteca

Todas as funções escritas nos exercícios 1 a 5, organizadas por tema (e não por exercício). O detalhe de cada função está em:

- [`FUNCOES_EX1_A_4.md`](FUNCOES_EX1_A_4.md): exercícios 1 a 4 e `dsp_utils.py`;
- [`dsp5/IMPLEMENTACAO.md`](dsp5/IMPLEMENTACAO.md): exercício 5.

Colunas das tabelas:

- **Onde**: arquivo. `utils` é o `dsp_utils.py` da raiz; `a` a `g` são os `dsp5/item_<x>/utils.py`; `dspN` é o script do exercício N.
- **Ex.**: exercício em que a função nasceu.
- **Feita**: como está hoje. **unha** = laço explícito, sem a função pronta; **NumPy** = vetorizada, com operações básicas de vetor; **pronta** = a conta principal é uma função de biblioteca.
- **Equivalente pronta**: para as feitas na unha, a função de biblioteca que faz a mesma conta; para as outras, a que é usada por dentro.
- **Interface**: onde a interface usa a função: **L1** = Lista 1 (exercícios 1 a 4, `dsp5/lista1.py`); **L2** = ECG-3c (exercício 5, `dsp5/analise.py`; a antiga Lista 2); — se não usa.

`dsp1` a `dsp4` são os scripts originais, mantidos como histórico, com as versões **na unha** (laços explícitos); eles rodam sozinhos, sem importar o `dsp_utils.py`. O `dsp_utils.py` tem as mesmas funções, com os mesmos nomes, entradas e saídas, feitas com NumPy e SciPy (o laço equivalente fica num comentário em cada uma); é a versão que a interface usa. Nas linhas dessas funções, a coluna Onde mostra `utils` e, entre parênteses, o script onde ficou a versão na unha. Os resultados das duas versões foram comparados e são iguais (diferenças de 1e-14 ou menos).

---

## 1. Estatística

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `media` | utils (unha: dsp1) | 1 | pronta | `np.mean` | L1 |
| `variancia` (÷N) | utils (unha: dsp1) | 1 | pronta | `np.var` | L1 |
| `desvio_padrao` (÷N) | utils (unha: dsp1) | 1 | pronta | `np.std` | L1 |
| `covariancia` | utils (unha: dsp1) | 1 | pronta | `np.cov(..., bias=True)` | L1 |
| `coef_correlacao` | utils (unha: dsp1) | 1 | pronta | `np.corrcoef` | L1 |
| `calcular_estatisticas`: média, DP e variância amostrais (÷N−1), RMS | e | 5 | pronta | `np.std/np.var(ddof=1)` | L2 |
| `calcular_estatisticas_por_janela` | e | 5 | NumPy | — | L2 |
| `selecionar_faixa_desvios`: máscara M ± kσ | f | 5 | NumPy | — | L2 |
| `resumir_selecao` | f | 5 | NumPy | `pd.DataFrame` | L2 |

Atenção: os exercícios 1 e 5 usam divisores diferentes. O exercício 1 divide por N (estatística da população); o 5 divide por N − 1 (amostral), como pede a literatura de VFC.

## 2. Operações básicas com sinais

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `gerar_x`: senoide + ruído uniforme (na Lista 1: `Lista1._gerar_x`, com parâmetros) | dsp1 | 1 | NumPy | `np.random.default_rng().uniform` | L1 |
| `atrasar`: desloca k amostras com zeros | utils (unha: dsp1) | 1 | NumPy | `np.concatenate([np.zeros(k), x[:-k]])` | L1 |
| `quantizar`: satura, arredonda, reconverte | utils (unha: dsp1) | 1 | NumPy | `np.clip` + `np.floor(... + 0,5)` | L1 |
| `derivada`: diferença central, pontas em zero | b | 5 | NumPy | `np.gradient` (pontas diferentes) | L2 |
| `media_movel`: centrada, janela encolhe nas pontas | utils (unha: dsp1) | 1 | NumPy | `np.convolve(..., "same")` dividido pelo número de pontos que existem na janela | L1 |
| média móvel centrada (dentro de várias funções) | a, b, d | 5 | pronta | `np.convolve(x, np.ones(n)/n, "same")` | L2 |
| `filtrar_media_movel`: causal, com atraso corrigido | e | 5 | pronta | `np.convolve(..., "valid")` | L2 |

## 3. Reamostragem e interpolação

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| reamostragem 500 → 1200 Hz (no script; na Lista 1, passo 4.1) | dsp4 | 4 | pronta | `signal.resample_poly(x, 12, 5)` | L1 |
| `interpolar_polifasica`: fator inteiro L | a | 5 | pronta | `signal.resample_poly(x, L, 1)` | L2 |
| `reamostrar_series`: série RR irregular → 4 Hz | g | 5 | pronta | `scipy.interpolate.CubicSpline` | L2 |

## 4. Correlação

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `correlacao`: soma dos produtos | utils (unha: dsp1) | 1 | pronta | `np.dot` | L1 |
| `autocorrelacao` (÷ N−k, sem viés) | utils (unha: dsp1) | 1 | pronta | `np.correlate(x, x, "full")` | L1 |
| `primeiro_lobulo`, `analisar_autocorrelacao` (no dsp1: `analisar`): período e potência pela autocorrelação | utils (unha: dsp1) | 1 | NumPy | `np.flatnonzero` (busca dos cruzamentos por zero) | L1 |
| `correlacao_freq`: correlação com cos e sen de f | utils (unha: dsp3, dsp4) | 3 | NumPy | `abs(np.sum(x·e^(−j2πfn/fs)))` | — (as versões novas de `resposta_frequencia` e `dft_amplitude` não precisam dela) |
| `alinhar`: deslocamento de máxima correlação com o modelo | b | 5 | pronta | `np.corrcoef` em cada deslocamento | L2 |
| autocorrelação dentro de `estimar_ar_yule_walker` (÷N, com viés) | g | 5 | NumPy | `np.correlate` | L2 |

As duas autocorrelações são de propósito diferentes: a sem viés (÷ N−k) do exercício 1 dá o valor certo em média em cada atraso; a com viés (÷N) do exercício 5 garante que o modelo AR saia estável.

## 5. Convolução e filtros FIR

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `convolucao` | utils (unha: dsp2, dsp3) | 2 | pronta | `np.convolve(x, h)` | L1 |
| `projetar_fir_janela`: método da janela (Hamming); no dsp3 estava no corpo do script | utils (unha: dsp3) | 3 | NumPy | `np.sinc`, com a fórmula da janela da aula (o `signal.firwin` usa N−1 na janela e normaliza o ganho: difere ~3e-4) | L1 |
| `resposta_frequencia`: ganho \|H(f)\| de um FIR | utils (unha: dsp3, dsp4) | 3 | pronta | `abs(signal.freqz(h, worN=f, fs=fs)[1])` | L1, L2 |
| `calcular_resposta_media_movel` | e | 5 | NumPy | usa `resposta_frequencia` | L2 |

## 6. Filtros IIR

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `expandir`: polinômio a partir das raízes | utils (unha: dsp4) | 4 | pronta | `np.poly(raizes)` | L1 |
| `filtro_iir`: equação de diferenças | utils (unha: dsp4) | 4 | pronta | `signal.lfilter(b, a, x)` | L1 |
| `projetar_notch`: 2 zeros, 2 polos, ganho 1 em 0 Hz | utils, dsp4 | 4 | NumPy | fórmula da aula, com `np.poly` (o `signal.iirnotch` posiciona os polos por outra fórmula) | L1 |
| resposta do notch \|B(f)\| / \|A(f)\| (no script; na Lista 1, passo 4.2) | dsp4 | 4 | unha | `signal.freqz(b, a)` | L1 |
| Butterworth de fase nula (em `verificar_qualidade`, `_detectar_qrs_banda`, `calcular_vetores_magnitude`) | a, b | 5 | pronta | `signal.butter` + `signal.filtfilt` | L2 |
| `calcular_psd_ar`: resposta do filtro só de polos | g | 5 | pronta | `signal.freqz([1], A)` | L2 |

## 7. Filtro adaptativo (rede elétrica)

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `escolher_frequencia_rede`: 50 ou 60 Hz e a frequência exata | a | 5 | NumPy | usa `espectro` | L2 |
| `mascara_qrs`: onde o LMS não aprende | a | 5 | NumPy | — | L2 |
| `filtrar_rede_lms`: cancelador LMS de Widrow com referência sintética | a | 5 | unha | não há no NumPy/SciPy | L2 |
| `_amplitude_rede`: amplitude em f0 com janela de Hann | a | 5 | pronta | `np.fft.rfft` + `np.hanning` | L2 |

O laço do LMS não pode ser vetorizado: o peso de cada amostra depende do erro da anterior.

## 8. Espectro

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `dft_amplitude`: DFT de 0 a Nyquist | utils (unha: dsp3) | 3 | pronta | `np.abs(np.fft.rfft(x)) / (N/2)` | L1 |
| `dft_passo_a_passo` (e o gráfico `Lista1._grafico_dft`): DFT em uma frequência, didática | utils (unha: dsp3) | 3 | NumPy | `np.cumsum` (somas acumuladas) | L1 |
| `espectro`: FFT normalizada, sem a média | utils, dsp4 | 4 | pronta | `np.fft.rfft` / `rfftfreq` | L1, L2 (inspeção e rede) |
| `calcular_periodograma`: PSD em ms²/Hz, registro inteiro | g | 5 | pronta | `np.fft.rfft` | L2 |
| `calcular_welch` | g | 5 | pronta | `signal.welch` | L2 |
| `estimar_ar_yule_walker` | g | 5 | pronta | `scipy.linalg.solve_toeplitz` | L2 |
| `calcular_psd_ar` | g | 5 | pronta | `signal.freqz` | L2 |
| `calcular_aic`: ordem do AR | g | 5 | NumPy | — | L2 |
| `calcular_potencias_faixas`: VLF, LF, HF | g | 5 | NumPy | — | L2 |

Existem duas normalizações. `dft_amplitude` e `espectro` dão a **amplitude** de cada senoide (unidade do sinal); `calcular_periodograma`, `calcular_welch` e `calcular_psd_ar` dão **densidade de potência** (unidade²/Hz, com área igual à variância).

## 9. Qualidade do sinal

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `carregar_ecg` | a | 5 | pronta | `np.loadtxt` | L2 |
| `verificar_qualidade`: saturação, trechos parados, rede, deriva | a | 5 | pronta | `signal.butter/filtfilt`, `median_filter`, `find_peaks` | L2 |
| `_trechos_iguais`: valores repetidos em sequência | a | 5 | NumPy | — | L2 |
| `calcular_indices_qualidade`: kSQI, pSQI, basSQI, bSQI | a | 5 | pronta | `stats.kurtosis`, `signal.welch` | L2 |
| `_detectar_qrs_energia`, `_detectar_qrs_banda`: os dois detectores do bSQI | a | 5 | pronta | `find_peaks` | L2 |
| `criar_mascara`: amostras não confiáveis | a | 5 | NumPy | — | L2 |

## 10. ECG: batimentos e promediação

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `calcular_sinal_deteccao`: energia das derivadas, suavizada | b | 5 | NumPy | — | L2 |
| `detectar_batimentos`: limiar robusto e período refratário | b | 5 | unha | parecida com `find_peaks(distance=...)` | L2 |
| `recortar`, `enquadrar` | b | 5 | NumPy | — | L2 |
| `trecho_qrs`, `alinhar` | b | 5 | pronta | `np.corrcoef` | L2 |
| `batimentos_mascarados` | b | 5 | NumPy | — | L2 |
| `rejeitar`: correlação, RMS sem a reta, máscara, prematuridade, decisões manuais | b | 5 | pronta | `np.linalg.lstsq` (reta) | L2 |
| `promediar` | b | 5 | pronta | `np.mean(axis=0)` | L2 |
| `estimar_ruido`: teoria, média alternada, segmento isoelétrico | b | 5 | pronta | `np.polyfit`, `np.std` | L2 |
| `calcular_vetor_magnitude`, `calcular_vetores_magnitude` | b | 5 | pronta | `signal.butter/filtfilt` | L2 |

## 11. ECG: QRS e QT

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `energia_derivadas` | d | 5 | NumPy | `np.convolve` | L2 |
| `inicio_qrs`, `fim_qrs`: anda a partir da marca enquanto a energia está alta | d | 5 | unha | — | L2 |
| `fim_onda_t`: método da tangente | d | 5 | NumPy | `np.convolve` | L2 |
| `calcular_qtc`: Bazett, Fridericia, Framingham, Hodges | d | 5 | NumPy | — | L2 |
| `medir_qt_batimentos` | d | 5 | NumPy | — | L2 |
| `calcular_inclinacao`: QT × RR | d | 5 | pronta | `np.polyfit` | L2 |

## 12. Série RR e variabilidade

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `calcular_instantes`: marca alinhada ou de detecção | c | 5 | NumPy | — | L2 |
| `calcular_intervalos_rr` | c | 5 | pronta | `np.diff` | L2 |
| `identificar_ectopicos`: prematuro e forma; série NN | c | 5 | NumPy | `np.median`, `np.select` | L2 |
| `por_enquadrado` | c | 5 | pronta | `np.searchsorted` | L2 |
| filtro MA, estatísticas, seleção, reamostragem, espectros | e, f, g | 5 | — | ver os temas 1, 2, 3 e 8 | L2 |

## 13. Apoio: sessão, tabelas e gráficos

| Função | Onde | Ex. | Interface |
|---|---|---|---|
| `Parametros`, `Analise` (passos, invalidação, sessão, decisões manuais, salvar) | `dsp5/analise.py` | 5 | L2 |
| `Parametros`, `Lista1` (os 13 passos da Lista 1; sem arquivo nem sessão) | `dsp5/lista1.py` | 1 a 4 | L1 |
| `Lista` (descritor de uma lista para a interface), `trocar_lista` | `dsp5/interface.py` | — | L1, L2 |
| `texto_tabela`, `caminho_sessao` | `dsp5/analise.py` | 5 | L2 |
| `cor_canal`, `quadro_tempo`, `quadro_frequencia`, `plotar_quadro` | a | 5 | L2 |
| `plotar_*` (uma por figura; todas devolvem a figura e aceitam `arquivo=None`) | a a g | 5 | L2 (exceto as que a interface esconde) |
| `termo`: formata H(z) e a equação de diferenças | dsp4, `lista1.py` | 4 | L1 |

---

## Observações para organizar a biblioteca

Pontos que apareceram ao montar o catálogo, com a situação de hoje.

> **Histórico.** Os scripts `dsp1.py` a `dsp4.py` ficam como foram entregues (com uma exceção: o `dsp3.py` e o `dsp4.py` passaram a ter dentro deles as funções na unha que antes importavam do `dsp_utils.py`, e o `dsp4.py` lê o `ECGtest03.txt` da pasta `dados/`). Os pequenos defeitos deles não vão ser corrigidos e podem ser desconsiderados no uso do projeto.

1. **Versões na unha e de biblioteca.** Cada função dos exercícios 1 a 4 existe em duas versões, de propósito: na unha nos scripts (histórico, para ver a conta por dentro) e com NumPy/SciPy no `dsp_utils.py` (usada pela interface). Mudar uma não muda a outra.
2. **Três médias móveis.** `media_movel` (dsp1 e `dsp_utils`: janela encolhe nas pontas), `np.convolve(..., "same")` (exercício 5: pontas puxadas para zero) e `filtrar_media_movel` (causal, com atraso corrigido). Numa biblioteca genérica, seria uma função com a opção de como tratar as pontas.
3. **Duas autocorrelações** (÷ N−k e ÷N), cada uma com seu motivo (tema 4). Numa função só, seria um parâmetro.
4. **Estatística com dois divisores** (÷N no exercício 1, ÷N−1 no 5). Mesmo caso.
5. **Barra de 0 Hz e de Nyquist** em `dft_amplitude` e `espectro`: a divisão por N/2 dobra essas duas barras (a versão de biblioteca manteve o comportamento, para dar os mesmos números). No `espectro` a média é retirada antes, então só a barra de Nyquist fica afetada.
6. **`resposta_frequencia` só vale direto para FIR.** Para IIR, divide-se a resposta do numerador pela do denominador, como no `dsp4.py` e no passo 4.2 da Lista 1. Uma versão com `b` e `a` evitaria repetir isso.
7. **Variáveis globais** (`analisar` e `gerar_x`, no `dsp1.py`): **resolvido** no `dsp_utils.py` (`analisar_autocorrelacao` com parâmetros) e na Lista 1 (`Lista1._gerar_x`).
8. **Contas soltas no corpo dos scripts**: o projeto do FIR pela janela virou **`projetar_fir_janela`** no `dsp_utils.py`; a reamostragem e a resposta do notch viraram os passos 4.1 e 4.2 da Lista 1.
9. **O que a interface usa dos exercícios 1 a 4:** o ECG-3c usa só `espectro` e `resposta_frequencia`; a Lista 1 usa quase todas as funções do `dsp_utils.py`.
