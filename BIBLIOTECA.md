# Catálogo da biblioteca

Todas as funções escritas nos exercícios 1 a 5, organizadas por tema (e não por exercício). O detalhe de cada função está em:

- [`FUNCOES_EX1_A_4.md`](FUNCOES_EX1_A_4.md): exercícios 1 a 4 e `dsp_utils.py`;
- [`dsp5/IMPLEMENTACAO.md`](dsp5/IMPLEMENTACAO.md): exercício 5.

Colunas das tabelas:

- **Onde**: arquivo. `utils` é o `dsp_utils.py` da raiz; `a` a `g` são os `dsp5/item_<x>/utils.py`; `dspN` é o script do exercício N.
- **Ex.**: exercício em que a função nasceu.
- **Feita**: **unha** = laço explícito, sem a função pronta; **NumPy** = vetorizada, com operações básicas de vetor; **pronta** = a conta principal é uma função de biblioteca.
- **Equivalente pronta**: a função de biblioteca que faz a mesma conta (para as feitas na unha) ou a que é usada por dentro (para as prontas).
- **Interface**: ✓ se roda no fluxo do exercício 5 (`analise.py`, e portanto na interface); — se não.

Pastas como `dsp1/` a `dsp4/` são as dos scripts originais; as funções deles não são importadas pelo exercício 5, com exceção das duas do `dsp_utils.py` marcadas com ✓.

---

## 1. Estatística

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `media` | dsp1 | 1 | unha | `np.mean` | — |
| `variancia` (÷N) | dsp1 | 1 | unha | `np.var` | — |
| `desvio_padrao` (÷N) | dsp1 | 1 | unha | `np.std` | — |
| `covariancia` | dsp1 | 1 | unha | `np.cov(..., bias=True)` | — |
| `coef_correlacao` | dsp1 | 1 | unha | `np.corrcoef` | — |
| `calcular_estatisticas`: média, DP e variância amostrais (÷N−1), RMS | e | 5 | pronta | `np.std/np.var(ddof=1)` | ✓ |
| `calcular_estatisticas_por_janela` | e | 5 | NumPy | — | ✓ |
| `selecionar_faixa_desvios`: máscara M ± kσ | f | 5 | NumPy | — | ✓ |
| `resumir_selecao` | f | 5 | NumPy | `pd.DataFrame` | ✓ |

Atenção: os exercícios 1 e 5 usam divisores diferentes. O exercício 1 divide por N (estatística da população); o 5 divide por N − 1 (amostral), como pede a literatura de VFC.

## 2. Operações básicas com sinais

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `gerar_x`: senoide + ruído uniforme | dsp1 | 1 | NumPy | `np.random.default_rng().uniform` | — |
| `atrasar`: desloca k amostras com zeros | dsp1 | 1 | unha | `np.concatenate([np.zeros(k), x[:-k]])` | — |
| `quantizar`: satura, arredonda, reconverte | dsp1 | 1 | unha | `np.clip` + `np.round` | — |
| `derivada`: diferença central, pontas em zero | b | 5 | NumPy | `np.gradient` (pontas diferentes) | ✓ |
| `media_movel`: centrada, janela encolhe nas pontas | dsp1 | 1 | unha | `np.convolve(..., "same")` (pontas com zero) | — |
| média móvel centrada (dentro de várias funções) | a, b, d | 5 | pronta | `np.convolve(x, np.ones(n)/n, "same")` | ✓ |
| `filtrar_media_movel`: causal, com atraso corrigido | e | 5 | pronta | `np.convolve(..., "valid")` | ✓ |

## 3. Reamostragem e interpolação

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| reamostragem 500 → 1200 Hz (no corpo do script) | dsp4 | 4 | pronta | `signal.resample_poly(x, 12, 5)` | — |
| `interpolar_polifasica`: fator inteiro L | a | 5 | pronta | `signal.resample_poly(x, L, 1)` | ✓ |
| `reamostrar_series`: série RR irregular → 4 Hz | g | 5 | pronta | `scipy.interpolate.CubicSpline` | ✓ |

## 4. Correlação

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `correlacao`: soma dos produtos | dsp1 | 1 | unha | `np.dot` | — |
| `autocorrelacao` (÷ N−k, sem viés) | dsp1 | 1 | unha | `np.correlate(x, x, "full")` | — |
| `primeiro_lobulo`, `analisar`: período e potência pela autocorrelação | dsp1 | 1 | unha | — | — |
| `correlacao_freq`: correlação com cos e sen de f | utils | 3 | unha | `abs(np.sum(x·e^(−j2πfn/fs)))` | ✓ (por dentro de `resposta_frequencia`) |
| `alinhar`: deslocamento de máxima correlação com o modelo | b | 5 | pronta | `np.corrcoef` em cada deslocamento | ✓ |
| autocorrelação dentro de `estimar_ar_yule_walker` (÷N, com viés) | g | 5 | NumPy | `np.correlate` | ✓ |

As duas autocorrelações são de propósito diferentes: a sem viés (÷ N−k) do exercício 1 dá o valor certo em média em cada atraso; a com viés (÷N) do exercício 5 garante que o modelo AR saia estável.

## 5. Convolução e filtros FIR

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `convolucao` | utils, dsp2 | 2 | unha | `np.convolve(x, h)` | — |
| projeto FIR pelo método da janela (Hamming, no corpo do script) | dsp3 | 3 | unha | `signal.firwin(N, fc, window="hamming", fs=fs)` | — |
| `resposta_frequencia`: ganho \|H(f)\| de um FIR | utils | 3 | unha | `abs(signal.freqz(h, worN=f, fs=fs)[1])` | ✓ |
| `calcular_resposta_media_movel` | e | 5 | NumPy | usa `resposta_frequencia` | ✓ |

## 6. Filtros IIR

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `expandir`: polinômio a partir das raízes | utils, dsp4 | 4 | unha | `np.poly(raizes)` | — |
| `filtro_iir`: equação de diferenças | utils, dsp4 | 4 | unha | `signal.lfilter(b, a, x)` | — |
| `projetar_notch`: 2 zeros, 2 polos, ganho 1 em 0 Hz | utils, dsp4 | 4 | unha | parecida com `signal.iirnotch` | — |
| resposta do notch \|B(f)\| / \|A(f)\| (no corpo do script) | dsp4 | 4 | unha | `signal.freqz(b, a)` | — |
| Butterworth de fase nula (em `verificar_qualidade`, `_detectar_qrs_banda`, `calcular_vetores_magnitude`) | a, b | 5 | pronta | `signal.butter` + `signal.filtfilt` | ✓ |
| `calcular_psd_ar`: resposta do filtro só de polos | g | 5 | pronta | `signal.freqz([1], A)` | ✓ |

## 7. Filtro adaptativo (rede elétrica)

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `escolher_frequencia_rede`: 50 ou 60 Hz e a frequência exata | a | 5 | NumPy | usa `espectro` | ✓ |
| `mascara_qrs`: onde o LMS não aprende | a | 5 | NumPy | — | ✓ |
| `filtrar_rede_lms`: cancelador LMS de Widrow com referência sintética | a | 5 | unha | não há no NumPy/SciPy | ✓ |
| `_amplitude_rede`: amplitude em f0 com janela de Hann | a | 5 | pronta | `np.fft.rfft` + `np.hanning` | ✓ |

O laço do LMS não pode ser vetorizado: o peso de cada amostra depende do erro da anterior.

## 8. Espectro

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `dft_amplitude`: DFT de 0 a Nyquist | utils | 3 | unha | `np.abs(np.fft.rfft(x)) / (N/2)` | — |
| `dft_passo_a_passo`, `grafico_dft`: DFT em uma frequência, didática | dsp3 | 3 | unha | — | — |
| `espectro`: FFT normalizada, sem a média | utils, dsp4 | 4 | pronta | `np.fft.rfft` / `rfftfreq` | ✓ (inspeção e rede) |
| `calcular_periodograma`: PSD em ms²/Hz, registro inteiro | g | 5 | pronta | `np.fft.rfft` | ✓ |
| `calcular_welch` | g | 5 | pronta | `signal.welch` | ✓ |
| `estimar_ar_yule_walker` | g | 5 | pronta | `scipy.linalg.solve_toeplitz` | ✓ |
| `calcular_psd_ar` | g | 5 | pronta | `signal.freqz` | ✓ |
| `calcular_aic`: ordem do AR | g | 5 | NumPy | — | ✓ |
| `calcular_potencias_faixas`: VLF, LF, HF | g | 5 | NumPy | — | ✓ |

Existem duas normalizações. `dft_amplitude` e `espectro` dão a **amplitude** de cada senoide (unidade do sinal); `calcular_periodograma`, `calcular_welch` e `calcular_psd_ar` dão **densidade de potência** (unidade²/Hz, com área igual à variância).

## 9. Qualidade do sinal

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `carregar_ecg` | a | 5 | pronta | `np.loadtxt` | ✓ |
| `verificar_qualidade`: saturação, trechos parados, rede, deriva | a | 5 | pronta | `signal.butter/filtfilt`, `median_filter`, `find_peaks` | ✓ |
| `_trechos_iguais`: valores repetidos em sequência | a | 5 | NumPy | — | ✓ |
| `calcular_indices_qualidade`: kSQI, pSQI, basSQI, bSQI | a | 5 | pronta | `stats.kurtosis`, `signal.welch` | ✓ |
| `_detectar_qrs_energia`, `_detectar_qrs_banda`: os dois detectores do bSQI | a | 5 | pronta | `find_peaks` | ✓ |
| `criar_mascara`: amostras não confiáveis | a | 5 | NumPy | — | ✓ |

## 10. ECG: batimentos e promediação

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `calcular_sinal_deteccao`: energia das derivadas, suavizada | b | 5 | NumPy | — | ✓ |
| `detectar_batimentos`: limiar robusto e período refratário | b | 5 | unha | parecida com `find_peaks(distance=...)` | ✓ |
| `recortar`, `enquadrar` | b | 5 | NumPy | — | ✓ |
| `trecho_qrs`, `alinhar` | b | 5 | pronta | `np.corrcoef` | ✓ |
| `batimentos_mascarados` | b | 5 | NumPy | — | ✓ |
| `rejeitar`: correlação, RMS sem a reta, máscara, prematuridade, decisões manuais | b | 5 | pronta | `np.linalg.lstsq` (reta) | ✓ |
| `promediar` | b | 5 | pronta | `np.mean(axis=0)` | ✓ |
| `estimar_ruido`: teoria, média alternada, segmento isoelétrico | b | 5 | pronta | `np.polyfit`, `np.std` | ✓ |
| `calcular_vetor_magnitude`, `calcular_vetores_magnitude` | b | 5 | pronta | `signal.butter/filtfilt` | ✓ |

## 11. ECG: QRS e QT

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `energia_derivadas` | d | 5 | NumPy | `np.convolve` | ✓ |
| `inicio_qrs`, `fim_qrs`: anda a partir da marca enquanto a energia está alta | d | 5 | unha | — | ✓ |
| `fim_onda_t`: método da tangente | d | 5 | NumPy | `np.convolve` | ✓ |
| `calcular_qtc`: Bazett, Fridericia, Framingham, Hodges | d | 5 | NumPy | — | ✓ |
| `medir_qt_batimentos` | d | 5 | NumPy | — | ✓ |
| `calcular_inclinacao`: QT × RR | d | 5 | pronta | `np.polyfit` | ✓ |

## 12. Série RR e variabilidade

| Função | Onde | Ex. | Feita | Equivalente pronta | Interface |
|---|---|---|---|---|---|
| `calcular_instantes`: marca alinhada ou de detecção | c | 5 | NumPy | — | ✓ |
| `calcular_intervalos_rr` | c | 5 | pronta | `np.diff` | ✓ |
| `identificar_ectopicos`: prematuro e forma; série NN | c | 5 | NumPy | `np.median`, `np.select` | ✓ |
| `por_enquadrado` | c | 5 | pronta | `np.searchsorted` | ✓ |
| filtro MA, estatísticas, seleção, reamostragem, espectros | e, f, g | 5 | — | ver os temas 1, 2, 3 e 8 | ✓ |

## 13. Apoio: sessão, tabelas e gráficos

| Função | Onde | Ex. | Interface |
|---|---|---|---|
| `Parametros`, `Analise` (passos, invalidação, sessão, decisões manuais, salvar) | `dsp5/analise.py` | 5 | ✓ |
| `texto_tabela`, `caminho_sessao` | `dsp5/analise.py` | 5 | ✓ |
| `cor_canal`, `quadro_tempo`, `quadro_frequencia`, `plotar_quadro` | a | 5 | ✓ |
| `plotar_*` (uma por figura; todas devolvem a figura e aceitam `arquivo=None`) | a a g | 5 | ✓ (exceto as que a interface esconde) |
| `termo`: formata H(z) e a equação de diferenças | dsp4 | 4 | — |

---

## Observações para organizar a biblioteca

Pontos que apareceram ao montar o catálogo. Nada disso foi mudado no código.

> **Histórico.** Os itens 1, 5, 6, 7 e 8 apontam pequenos defeitos nos scripts dos exercícios 1 a 4, que ficam como foram entregues e não vão ser corrigidos: esses itens podem ser desconsiderados no uso do projeto. As funções em si continuam valendo e estão nas tabelas acima. Os itens ficam como lembrete para quando formos montar a bancada genérica, que pode reaproveitar as funções numa versão nova.

1. **Cópias duplicadas.** `convolucao` (no `dsp2.py`) e `espectro`, `expandir`, `filtro_iir` e `projetar_notch` (no `dsp4.py`) existem no script e no `dsp_utils.py`. O código é igual hoje, mas pode divergir. Os scripts poderiam importar do `dsp_utils.py`, como o `dsp3.py` já faz.
2. **Três médias móveis.** `media_movel` (dsp1: janela encolhe nas pontas), `np.convolve(..., "same")` (exercício 5: pontas puxadas para zero) e `filtrar_media_movel` (causal, com atraso corrigido). Numa biblioteca, seria uma função com a opção de como tratar as pontas.
3. **Duas autocorrelações** (÷ N−k e ÷N), cada uma com seu motivo (tema 4). Numa função só, seria um parâmetro.
4. **Estatística com dois divisores** (÷N no exercício 1, ÷N−1 no 5). Mesmo caso.
5. **Barra de 0 Hz e de Nyquist** em `dft_amplitude` e `espectro`: a divisão por N/2 dobra essas duas barras. No `espectro` a média é retirada antes, então só a barra de Nyquist fica afetada.
6. **`resposta_frequencia` só vale direto para FIR.** Para IIR, divide-se a resposta do numerador pela do denominador, como no `dsp4.py`. Uma versão com `b` e `a` evitaria repetir isso.
7. **Funções que dependem de variáveis globais:** `analisar` (`fs`) e `gerar_x` (`f1`, `fs`, `A1`, `A2`), no `dsp1.py`. Para entrarem na biblioteca, precisariam receber esses valores como parâmetros.
8. **Contas que ficaram no corpo dos scripts**, sem função: o projeto do FIR pela janela (dsp3), a reamostragem e a resposta do notch (dsp4). O FIR pela janela é o candidato mais óbvio a virar função (`projetar_fir_janela`), porque a bancada genérica vai precisar dele.
9. **O que a interface usa dos exercícios 1 a 4:** só `espectro` e `resposta_frequencia` (com `correlacao_freq` por dentro). O resto da biblioteca "na unha" fica como material didático e como base para a bancada genérica (filtros FIR/IIR configuráveis, autocorrelação, DFT).
