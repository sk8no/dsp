# Implementação

Este documento complementa o [`RELATORIO.md`](RELATORIO.md), que descreve a metodologia em prosa, sem citar código. A maior parte trata do ECG-3c (a antiga Lista 2, `analise.py`); a Lista 1 (exercícios 1 a 4, `lista1.py`) e a interface estão no fim. Os nomes de arquivo entre parênteses são os gravados por **Salvar resultados**, na subpasta do passo (`02_inspecao/`, `03_rede/`…). Para cada passo, as funções aparecem na ordem em que o método `Analise._passo_<nome>` (em `analise.py`) as chama. O catálogo por tema, com os exercícios 1 a 4, está no [`../BIBLIOTECA.md`](../BIBLIOTECA.md).

Notação:

**`função`** (`pasta`): o que ela faz.  
→ papel dela no passo.  
⇒ figura, quadro ou tabela gravada, quando houver.  
• `função de biblioteca`: o que ela faz ali.  
&emsp;&emsp;↳ **`subfunção`**: função chamada por dentro da anterior.

`a` a `g` são os arquivos `item_<x>/utils.py`; `utils` é o `dsp_utils.py` da raiz.

## Estrutura geral (`analise.py`)

**`Parametros`**: dataclass com tudo o que o usuário pode escolher; cada campo anota o passo em que é usado pela primeira vez (`PASSO_DO_PARAMETRO`).

**`Analise`**: guarda resultados (`r`), figuras, quadros, tabelas, registro, avisos e ações de cada passo.

- **`rodar(passo)`**: exige os anteriores feitos, invalida o passo e os seguintes e chama `_passo_<nome>`.
- **`rodar_tudo()`**: roda os que faltam, em ordem.
- **`alterar(**parametros)`**: muda parâmetros e invalida a partir do primeiro passo afetado.
- **`decidir_batimento(tempo, aceitar)`** / **`decidir_varios`**: decisão manual (uma por batimento, tolerância de 100 ms); invalida a partir da rejeição.
- **`estado(passo)`**: `nao_rodado`, `acao`, `aviso` ou `feito` (os ícones do menu).
- **`restaurar_padrao(passo=None)`**: volta ao padrão os parâmetros de um passo (ou todos); invalida a partir do que mudou.

Sessão, configurações e gravação (todos os arquivos de parâmetros no mesmo formato: agrupados por passo, com `passos_rodados`):

- **`abrir(arquivo)`** / **`salvar_sessao()`**: sessão do registro em `<arquivo>.sessao.json` (ao lado dos dados): descrição, parâmetros e decisões. A interface grava ao fechar ou trocar de arquivo; `abrir` lê e guarda em `passos_da_sessao` até onde tinha rodado.
- **`salvar_parametros(caminho, somente_rodados=False)`** / **`carregar_parametros(caminho)`**: configuração guardada; ao carregar, só os parâmetros diferentes são aplicados (`alterar`), e devolve a lista do que mudou. **`dados_parametros`** monta o dicionário.
- **`salvar(pasta)`**, **`arquivos_a_salvar(passo)`**: uma subpasta por passo feito (**`pasta_do_passo`**: `02_inspecao`…), com figuras em PNG, quadros em PNG e CSV, tabelas em CSV, e o `parametros.json` só com os passos rodados.  
  • `Figure.savefig` (com uma tela `FigureCanvasAgg` nova: a da aba pode já ter sido apagada), `DataFrame.to_csv`.

Funções do módulo, usadas também pela Lista 1:

- **`salvar_passo(analise, passo, subpasta, pasta)`**: grava (ou só lista, com `pasta=None`) figuras, quadros e tabelas de um passo.
- **`montar_parametros_json`** / **`ler_parametros_json`**: escrever e ler o formato dos arquivos de parâmetros; a leitura aceita o formato antigo (lista única), ignora parâmetros que não existem mais e recusa arquivo da outra lista (`"programa"`).  
  • `json`, `dataclasses.asdict`, `datetime`.
- **`caminho_sessao`**, **`pasta_resultados_padrao(nome, base)`** (`<base>/<nome>_<data-hora>`, com `_2`, `_3`… se já existir), **`carimbo`**; constantes **`PASTA_RESULTADOS`** (`DSP/resultados`) e **`PASTA_PARAMETROS`** (`DSP/parametros`).
- **`_log(passo, texto, detalhe=False)`**: linha do registro; com `detalhe=True` vai só para o terminal.

**`texto_tabela(df, casas)`**: tabela em texto com colunas separadas por " | " (o terminal lê; a interface desenha uma tabela).

---

## 1 Carregar arquivo

**1. `carregar_ecg`** (a): lê o arquivo e devolve o eixo de tempo, os canais, fs e a coluna de tempo original.  
→ só o tipo "ECG de 3 canais" está pronto; os outros tipos param com `NotImplementedError`.  
• `np.loadtxt(..., skiprows=1)`: lê as colunas numéricas.

Os canais escolhidos são separados num dicionário (`canais_brutos`); `tem_xyz` diz se o vetor magnitude pode ser calculado.

Na interface, a prévia do arquivo vem de **`ler_previa`** (`interface.py`): as 12 primeiras linhas, o separador detectado e o total de linhas.

## 2 Inspeção

**1. `verificar_qualidade`** (a): testes no tempo e na frequência, por canal.  
→ saturação, trechos parados, saltos, resolução, linha de base, rede em 50 e 60 Hz, potência abaixo de 0,5 Hz e acima de 100 Hz, queda de 10 dB (filtro do aparelho), picos estreitos.  
• `scipy.signal.butter` + `filtfilt`: passa-baixas de 0,5 Hz (linha de base).  
• `scipy.ndimage.median_filter`: nível local do espectro.  
• `scipy.signal.find_peaks`: picos estreitos.  
&emsp;&emsp;↳ **`_trechos_iguais`** (a): trechos com o mesmo valor repetido.  
&emsp;&emsp;↳ **`espectro`** (utils, exercício 4): FFT normalizada.

**2. `calcular_indices_qualidade`** (a): kSQI, pSQI, basSQI e bSQI em janelas de 10 s.  
• `scipy.stats.kurtosis`: curtose (kSQI).  
• `scipy.signal.welch`: potência por faixa (pSQI e basSQI).  
&emsp;&emsp;↳ **`_detectar_qrs_energia`**, **`_detectar_qrs_banda`** (a): os dois detectores do bSQI.

**3. `criar_mascara`** (a): amostras saturadas mais uma folga (`mascara_folga`), por canal.  
→ usada na rejeição (passo 7); o sinal não muda.

⇒ **`plotar_qualidade`** (a): sinal com os problemas marcados e os SQI (`02_inspecao/ecg_qualidade.png`).  
⇒ **`plotar_espectro`** (a): espectro de cada canal (`02_inspecao/ecg_espectro.png`).  
⇒ **`quadro_tempo`**, **`quadro_frequencia`** (a): quadros de verificação (`02_inspecao/verificacoes_tempo`, `verificacoes_frequencia`, PNG e CSV, pelo **`plotar_quadro`**).

## 3 Filtro da rede

**1. `escolher_frequencia_rede`** (a): no modo automático, escolhe 50 ou 60 Hz pela evidência do passo 2 e acha a frequência exata (pico a ±0,5 Hz).  
&emsp;&emsp;↳ **`espectro`** (utils).

**2. `calcular_sinal_deteccao`** e **`detectar_batimentos`** (b): os mesmos do passo 5, aplicados ao sinal bruto.  
→ o LMS precisa saber onde estão os QRS.

**3. `mascara_qrs`** (a): de −100 a +150 ms em volta de cada QRS.  
→ onde o LMS subtrai, mas não aprende.

**4. `filtrar_rede_lms`** (a): cancelador adaptativo LMS de Widrow, com referência cosseno e seno gerada, μ = 1/(τ·fs), pesos atualizados só com a parte rápida do sinal.  
→ remove a rede; daqui em diante, todos os passos usam o sinal limpo.  
• `np.convolve(..., mode="same")`: média móvel de um período da rede (a "parte lenta").  
• Laço explícito amostra a amostra (não pode ser vetorizado: cada peso depende do erro anterior).

**5. `_amplitude_rede`** (a): amplitude em f0 antes e depois, para o registro.  
• `np.fft.rfft` com `np.hanning`.

**6. `verificar_qualidade`** (a): de novo, no sinal limpo.

⇒ **`plotar_lms`** (a): adaptação dos pesos, espectros e um trecho antes e depois (`03_rede/rede_lms.png`).  
⇒ **`plotar_espectro`** (a): espectro depois do filtro (`03_rede/ecg_espectro_sem_rede.png`).  
⇒ **`quadro_frequencia`** (a): `03_rede/verificacoes_frequencia_sem_rede` (PNG e CSV).

## 4 Interpolação

**1. `interpolar_polifasica`** (a): de 1000 para 4000 amostras/s, com a média tirada antes e devolvida depois.  
• `scipy.signal.resample_poly(x, L, 1, padtype="line")`: zeros + passa-baixas FIR.

⇒ **`plotar_janela`** (a): original e interpolado no trecho escolhido e num zoom de 100 ms (`04_interpolacao/ecg_xyz_3m00_3m10.png`, `ecg_xyz_zoom.png`).

## 5 Detecção

**1. `calcular_sinal_deteccao`** (b): soma dos quadrados das derivadas dos canais, suavizada em 40 ms.  
• `np.convolve(..., mode="same")`: média móvel.  
&emsp;&emsp;↳ **`derivada`** (b): diferença central.

**2. `detectar_batimentos`** (b): limiar de 30% da mediana dos máximos de blocos de 2 s; marca no topo de cada região acima do limiar; período refratário de 250 ms.  
• `np.median`.  
• Laço explícito que percorre as regiões acima do limiar.

⇒ **`plotar_deteccao_etapas`** (b): canais, derivadas, soma dos quadrados e sinal suavizado (`05_deteccao/deteccao_etapas.png`).

## 6 Batimentos e RR

**1. `enquadrar`** (b): recorta −250 a +450 ms em volta de cada marca, a 4000 Hz, e descarta os que não cabem na gravação.  
&emsp;&emsp;↳ **`recortar`** (b).  
⇒ **`plotar_enquadramento`** (b) (`06_batimentos/enquadramento_janelas.png`).

**2. `alinhar`** (b): para cada batimento, o deslocamento de −10 a +10 ms que maximiza a correlação do QRS (−50 a +70 ms, canais emendados) com a mediana.  
→ marcas alinhadas (0,25 ms) e a correlação de cada batimento, usada na classificação e na rejeição.  
• `np.median(axis=0)`: modelo.  
• `np.corrcoef`: correlação de Pearson em cada deslocamento.  
&emsp;&emsp;↳ **`trecho_qrs`** (b).  
⇒ **`plotar_alinhamento`** (b): antes e depois, e zoom no QRS (`06_batimentos/alinhamento_antes_depois.png`, `alinhamento_zoom_qrs.png`).  
⇒ **`plotar_alinhamento_exemplo`** (b): um batimento com deslocamento grande, passo a passo (`06_batimentos/alinhamento_exemplo.png`).

**3. `identificar_ectopicos`** (c): prematuro se o RR for menor que (1 − fração) × a mediana de até 5 RR de cada lado; o tipo sai da forma (correlação). Marca os intervalos que saem da série NN.  
• `np.median`, `np.select`.  
&emsp;&emsp;↳ **`calcular_intervalos_rr`** (c).  
⇒ **`plotar_rr`** (c): RR × tempo com o ectópico e os artefatos marcados (`06_batimentos/RR_tempo.png`).

**4. `calcular_instantes`** (c): instante preciso de cada batimento: marca alinhada quando a forma passou, marca da detecção nos demais.

**5. `calcular_intervalos_rr`** (c): RR em ms, cada um no instante do batimento que o termina.  
• `np.diff`.

## 7 Rejeição

**1. `por_enquadrado`** (c): passa a marcação de prematuro (um valor por batimento detectado) para os enquadrados.  
• `np.searchsorted`.

**2. `batimentos_mascarados`** (b): quais batimentos têm amostra mascarada na janela, e quantos ms.

**3. `rejeitar`** (b): quatro critérios (correlação ≥ limiar; RMS da diferença para a mediana, sem a reta de cada batimento, ≤ fator × mediana; sem máscara; não prematuro), gravidade, ordem e as decisões manuais por cima.  
→ define os aceitos, os sugeridos para rejeição, os pendentes e os aceitos perto do limite.  
• `np.linalg.lstsq`: reta de cada diferença.  
• `np.median`, `np.lexsort`.

⇒ **`plotar_criterios`** (b): os critérios ao longo do registro (`07_rejeicao/rejeicao_criterios.png`).  
&emsp;&emsp;↳ **`_eixos_criterios`** (b).  
⇒ **`plotar_rejeicao`** (b): critérios, lista dos rejeitados e o pior batimento (`07_rejeicao/rejeicao.png`, só no arquivo).

Na interface, a aba de revisão é a classe **`AbaRevisao`** (`interface.py`); cada decisão chama `Analise.decidir_batimento` e roda o passo 7 de novo.

## 8 Promediação

**1. `promediar`** (b): média, instante a instante, dos aceitos alinhados.  
• `np.mean(axis=0)`.

**2. `calcular_vetor_magnitude`** (b): √(X² + Y² + Z²), só com os três canais.

⇒ **`plotar_marca_x_picos`** (b): onde a marca cai no promediado (`08_promediacao/marca_x_picos.png`).  
⇒ **`plotar_promediado`** (b): promediado, mediana e um batimento isolado (`08_promediacao/promediado.png`); tabela `08_promediacao/promediado.csv`.

**3. `estimar_ruido`** (b): ruído de um batimento, teoria (÷√N), média com sinais alternados e segmento isoelétrico (−250 a −170 ms, sem a reta).  
• `np.std`, `np.polyfit` / `np.polyval`.  
⇒ **`plotar_ruido`** (b) (`08_promediacao/ruido_residual.png`).

**4. `calcular_vetores_magnitude`** (b): passa-altas Butterworth de 4ª ordem, ida e volta, em 25, 40 e 80 Hz; vetor magnitude e ruído de cada um.  
• `scipy.signal.butter` + `filtfilt`.  
⇒ **`plotar_vetor_magnitude`** (b) (`08_promediacao/vetor_magnitude.png`).

## 9 QRS e QT

**1. `inicio_qrs`** (d): anda para trás a partir da marca enquanto a energia das derivadas passa de 1% do máximo.  
&emsp;&emsp;↳ **`energia_derivadas`** (d): soma dos quadrados das derivadas, suavizada em 5 ms (`np.convolve`).  
⇒ **`plotar_inicio_qrs`** (d) (`09_qrs_qt/qt_inicio_qrs.png`).

**2. `fim_onda_t`** (d), em cada canal: método da tangente (pico da T, descida mais rápida na T suavizada em 20 ms, cruzamento com a linha de base do segmento PR).  
• `np.convolve(..., mode="same")`: suavização.  
&emsp;&emsp;↳ **`derivada`** (b).  
⇒ **`plotar_tangente`** (d) (`09_qrs_qt/qt_tangente_promediado.png`).

**3. `fim_qrs`** (d): anda para a frente a partir da marca, com a mesma energia.

**4. `calcular_qtc`** (d): Bazett, Fridericia, Framingham e Hodges.  
⇒ tabela `09_qrs_qt/qt_promediado.csv`; **`plotar_resumo_promediado`** (d) (`09_qrs_qt/qt_promediado_resumo.png`).

**5. `medir_qt_batimentos`** (d): o fim da T em cada batimento aceito (com o início do QRS do promediado) e o RR anterior.  
&emsp;&emsp;↳ **`fim_onda_t`** (d).  
⇒ tabela `09_qrs_qt/qt_por_batimento.csv`; **`plotar_qt_tempo`** (d) (`09_qrs_qt/qt_batimentos_tempo.png`).

**6. `calcular_inclinacao`** (d): inclinação QT ou QTc × RR, em ms por 100 ms de RR (a melhor correção é a que deixa a inclinação perto de zero).  
• `np.polyfit`.  
⇒ **`plotar_qtc_x_rr`** (d) (`09_qrs_qt/qtc_x_rr.png`).

## 10 Variabilidade: tempo

Tabela `10_vfc_tempo/intervalos_rr.csv` (RR e a marcação dos que envolvem a extrassístole).

**1. `filtrar_media_movel`** (e): média móvel causal de 3 RR, com o atraso de 1 batimento corrigido e o transitório descartado.  
• `np.convolve(..., mode="valid")`.

**2. `calcular_estatisticas_por_janela`** (e): registro inteiro e cada minuto, original e filtrado.  
&emsp;&emsp;↳ **`calcular_estatisticas`** (e): média, `np.std/np.var(ddof=1)` e RMS.  
⇒ tabela `10_vfc_tempo/estatisticas_rr.csv`.  
⇒ **`plotar_rr_filtrado`** (e) (`10_vfc_tempo/rr_filtrado.png`).  
&emsp;&emsp;↳ **`calcular_resposta_media_movel`** (e): ganho do filtro.  
&emsp;&emsp;&emsp;&emsp;↳ **`resposta_frequencia`** (utils, exercício 3).

**3. `resumir_selecao`** (f): seleção M ± 2σ no RR original e no filtrado.  
&emsp;&emsp;↳ **`selecionar_faixa_desvios`** (f).  
⇒ tabela `10_vfc_tempo/resumo_selecao_rr.csv`; **`plotar_selecao`** (f) (`10_vfc_tempo/rr_selecao.png`).

## 11 Variabilidade: frequência

**1. `reamostrar_series`** (g): as séries original, selecionada e NN numa grade comum de 4 Hz.  
• `scipy.interpolate.CubicSpline`.  
⇒ **`plotar_reamostragem`** (g) (`11_vfc_frequencia/rr_reamostrado.png`).

**2. `calcular_periodograma`** (g): FFT do registro inteiro, normalizada para área = variância.  
• `np.fft.rfft`, `np.fft.rfftfreq`.

**3. `calcular_welch`** (g): pedaços com Hann e 50% de sobreposição.  
• `scipy.signal.welch`.

**4. `estimar_ar_yule_walker`** (g) e **`calcular_psd_ar`** (g): modelo AR e sua densidade espectral.  
• `scipy.linalg.solve_toeplitz`; `scipy.signal.freqz([1], A)`.

**5. `calcular_potencias_faixas`** (g): VLF, LF, HF, LF/HF e total.  
⇒ tabela `11_vfc_frequencia/potencias_espectrais.csv`.

**6.** Welch da série NN com pedaços de 32, 64 e 128 s, comparados com o periodograma.  
⇒ tabela `11_vfc_frequencia/welch_tamanho_pedaco_nn.csv`; **`plotar_tamanhos_pedaco`** (g) (`11_vfc_frequencia/rr_welch_tamanhos_nn.png`).

**7. `calcular_aic`** (g): AIC para as ordens 8 a 64.  
&emsp;&emsp;↳ **`estimar_ar_yule_walker`** (g).

⇒ **`plotar_espectros`** (g): periodograma, Welch e AR (`11_vfc_frequencia/rr_periodograma.png`, `rr_welch.png`, `rr_ar.png`).  
&emsp;&emsp;↳ **`_marcar_faixas`** (g).  
⇒ **`plotar_demonstracao_ruido_branco`** (g): periodograma × Welch num ruído branco (`11_vfc_frequencia/welch_ruido_branco.png`).  
⇒ **`plotar_ordem_ar`** (g): efeito da ordem e curvas de AIC (`11_vfc_frequencia/rr_ar_ordem.png`).

## 12 Resultados

Só um resumo no registro (quantas figuras, quadros e tabelas). A gravação é feita por `Analise.salvar`, pelo botão **Salvar resultados** ou pelo `main.py --salvar`.

## `main.py`

Roda o ECG-3c inteiro sem interface. Usa a sessão do registro, se existir; opções (`argparse`): `--arquivo`, `--parametros` (aplica uma configuração com `carregar_parametros`), `--salvar [PASTA]` (sem pasta: `pasta_resultados_padrao`) e `--sem-figuras`. Sem `--salvar`, nada é gravado.

---

## Lista 1 (`lista1.py`)

Mesmo molde do `analise.py`: `Parametros` (dataclass), `PASSOS`, `METODOS`, `PASSO_DO_PARAMETRO`, `ROTULOS` e a classe **`Lista1`**, com os mesmos nomes do `Analise` (`rodar`, `alterar`, `invalidar_a_partir`, `estado`, `feitos`, `figuras`, `registro`…). Diferenças: **`Lista1.necessarios(passo)`** devolve só os passos do mesmo exercício (os exercícios são independentes), e não há arquivo de registro nem sessão. As funções vêm do `dsp_utils.py` (`du`, com NumPy/SciPy); as figuras repetem as dos scripts originais.

Gravação e parâmetros, com as mesmas funções do `analise.py`: **`salvar_parametros`**, **`carregar_parametros`**, **`restaurar_padrao`**, **`salvar(pasta)`** e **`arquivos_a_salvar`**. Cada passo vai para a subpasta **`pasta_do_passo`** (`1.1_sinais`, `3.3_projeto`…), com as figuras e um `resultado.txt` com o texto do registro.

| Passo | Funções | Figuras |
|---|---|---|
| 1.1 Sinais e estatística | `Lista1._gerar_x` (`np.random.default_rng().uniform`), `du.media`, `du.variancia`, `du.desvio_padrao` | `sinais_x1_x2.png` |
| 1.2 Quantização | `du.quantizar` | `x1_quantizado.png` |
| 1.3 Correlação | `du.correlacao`, `du.covariancia`, `du.coef_correlacao`, `du.atrasar` | `x1_atrasado.png` |
| 1.4 Detecção da senoide | `du.autocorrelacao` (↳ `correlacao`, `atrasar`), `du.analisar_autocorrelacao` (↳ `media_movel`, `primeiro_lobulo`) | `autocorrelacao.png`, `autocorrelacao_duracoes.png`, `deteccao.png` |
| 2.1 Convolução | `du.convolucao` | `x_h_y.png` |
| 3.1 Sinal S | `math.gcd` (período da soma) | `senoides_continuas.png`, `sinal_S.png` |
| 3.2 Espectro de S | `du.dft_amplitude` (↳ `correlacao_freq`), `np.fft.rfft` / `rfftfreq`, `du.dft_passo_a_passo` | `espectro_S.png`, `dft_<f>Hz.png` (via `Lista1._grafico_dft`) |
| 3.3 Projeto do FIR | `du.projetar_fir_janela`, `du.resposta_frequencia` | `metodo_janela.png`, `resposta_fir.png` |
| 3.4 Filtragem | `du.convolucao`, `du.dft_amplitude`, `du.resposta_frequencia` | `filtragem_tempo.png`, `espectros_S_y_H.png` |
| 4.1 ECG e reamostragem | `np.loadtxt`, `fractions.Fraction` (razão L/M), `scipy.signal.resample_poly`, `du.espectro` | `ecg_original.png`, `ecg_reamostrado_janela.png`, `ecg_espectro_reamostragem.png` |
| 4.2 Projeto do notch | `du.projetar_notch` (↳ `expandir`), `du.resposta_frequencia` (numerador ÷ denominador) | `polos_zeros.png`, `resposta_notch.png` |
| 4.3 Filtragem do ECG | `du.filtro_iir`, `du.espectro` | `ecg_filtrado_tempo.png`, `ecg_espectro_final.png` |
| 4.4 Notches extras | `du.projetar_notch`, `du.filtro_iir` em cascata | `ecg_notches_extras.png`, `ecg_corrigido.png` |

Auxiliares: **`vetor`** (vetor numa linha, para o registro), **`dB`**.

## Interface (`interface.py`)

| Classe | O que faz |
|---|---|
| `Lista` | descritor de uma lista (nome, passos, métodos, parâmetros, rótulos, `necessarios`, títulos de grupo); `LISTAS` tem a Lista 1 e o ECG-3c |
| `Janela` | janela principal: seletor de lista (`trocar_lista`, `selecionar`), cabeçalho, menu, abas; chama `rodar`, `alterar`, `decidir_batimento` e `salvar` do objeto da lista atual (`Janela.analise` devolve o `Analise` ou o `Lista1`). Também: `salvar_parametros` / `carregar_parametros` (diálogos de arquivo), `valores_padrao(passo=None)` (com confirmação para todos), `_oferecer_sessao` (depois de Carregar arquivo, rodar de novo até onde a sessão tinha rodado) e a gravação da sessão do ECG ao fechar ou trocar de arquivo; `pastas_saida` guarda a pasta-base dos resultados de cada lista |
| `DelegadoMenu` | desenha cada item do menu: ✓ ou ○ à esquerda, o selo "i" ou "!" depois do nome; os títulos de grupo e a linha fina antes da Ajuda |
| `PainelFigura` | aba de uma figura: área com zoom e a barra do Matplotlib, com "⧉ Abrir em janela"; desconecta da figura a barra anterior (as conexões de eventos ficam na figura, não na tela) |
| `FiguraAjustada` | ajusta a figura à área (mantém as polegadas e muda o dpi) e faz o zoom pela rodinha |
| `AbaRevisao` | revisão dos batimentos do passo 7 |
| `VisorDocumento` | uma aba da Ajuda: lê o `.md` direto (`QTextBrowser.setSource`), reduz as figuras largas para 1000 px e trata os links (outro documento → troca de aba; http → navegador) |

• PySide6 (`QMainWindow`, `QListWidget`, `QTabWidget`, `QTextBrowser`, `QTableWidget`…).  
• `matplotlib.backends.backend_qtagg.FigureCanvasQTAgg` e `NavigationToolbar2QT`: figura do Matplotlib dentro da aba.  
• `pickle`: cópia congelada da figura para "Abrir em janela".
