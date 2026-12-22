# Processamento de Sinais: Lista 1 e ECG-3c (projeto pessoal)

A interface tem duas listas de passos, escolhidas no topo da barra lateral:

- **Lista 1**: os exercícios 1 a 4 da disciplina (autocorrelação, convolução, filtro FIR e notch IIR), em passos com parâmetros. Ver a seção "Lista 1", mais abaixo.
- **ECG-3c**: a análise do ECG de 3 canais do exercício 5 (a antiga "Lista 2"), descrita na maior parte deste documento.

O ECG-3c analisa um registro de ECG em 12 passos: inspeção da qualidade, remoção da rede elétrica, detecção e promediação dos batimentos (ECG de alta resolução), intervalos QRS, QT e QTc, e variabilidade da frequência cardíaca no tempo e na frequência. Pode ser usado pela **interface gráfica**, um passo por vez, ou pela **linha de comando**, tudo de uma vez.

O dado de exemplo é o `ECG_XYZ.txt` do professor: 5 minutos, três canais ortogonais X, Y e Z, 1000 amostras/s. O objetivo seguinte é ler o ECG da cinta Polar H10 (um canal).

Documentos (todos também na **Ajuda** da interface, menos o relatório, que fica no passo 12):

| Arquivo | Para quê |
|---|---|
| `README.md` (este) | como instalar, rodar e usar |
| [`RELATORIO.md`](RELATORIO.md) | o que cada passo do ECG-3c faz e por quê, em prosa, com os resultados do registro de exemplo |
| [`IMPLEMENTACAO.md`](IMPLEMENTACAO.md) | as funções chamadas em cada passo (ECG-3c e Lista 1) e as funções de biblioteca usadas |
| [`../BIBLIOTECA.md`](../BIBLIOTECA.md) | catálogo de todas as funções dos exercícios 1 a 5, por tema |
| [`../FUNCOES_EX1_A_4.md`](../FUNCOES_EX1_A_4.md) | funções dos exercícios 1 a 4, como foram entregues (histórico) |

---

## Pastas

```
DSP/
├── dados/              arquivos de entrada (ECG_XYZ.txt, ECGtest03.txt) e as sessões (*.sessao.json, fora do Git)
├── parametros/         configurações guardadas com "Salvar parâmetros…" (versionadas)
├── resultados/         o que "Salvar resultados" grava: uma subpasta por gravação (fora do Git)
├── dsp_utils.py        funções dos exercícios 1 a 4, com NumPy/SciPy (usadas pela interface)
├── dsp1.py … dsp4.py   scripts originais dos exercícios 1 a 4, na unha (histórico; rodam sozinhos)
└── dsp5/               a interface e a análise do ECG
    ├── interface.py, analise.py, lista1.py, main.py
    ├── item_a … item_g/utils.py   funções de cada parte do ECG-3c
    └── relatorio/figuras/         figuras usadas pelo RELATORIO.md (versionadas)
```

O `.gitignore` deixa fora do Git o que é gerado: `resultados/`, as sessões, os PNG que os scripts antigos gravam na raiz, `__pycache__` e `.venv`.

## Instalação

No Windows (PowerShell), a partir da pasta `DSP`:

```powershell
python -m venv .venv                                   # só na primeira vez
.\.venv\Scripts\python.exe -m pip install -r dsp5\requirements.txt
```

No Linux ou macOS: `python3 -m venv .venv` e `.venv/bin/python -m pip install -r dsp5/requirements.txt`.

Dependências: NumPy, SciPy, pandas, Matplotlib e PySide6 (esta só para a interface). As versões estão no `requirements.txt`.

## Como rodar

**Interface** (recomendado):

```powershell
cd dsp5
..\.venv\Scripts\python.exe interface.py                 # já sugere o dados/ECG_XYZ.txt
..\.venv\Scripts\python.exe interface.py ..\dados\outro.txt
```

**Linha de comando** (ECG-3c, todos os passos de uma vez). Sem opções, roda e mostra as figuras, sem gravar nada:

```powershell
cd dsp5
..\.venv\Scripts\python.exe main.py                                  # roda e mostra as figuras
..\.venv\Scripts\python.exe main.py --salvar                         # ... e grava em resultados/ECG_XYZ_<data-hora>
..\.venv\Scripts\python.exe main.py --salvar C:\minha\pasta          # ... e grava na pasta indicada
..\.venv\Scripts\python.exe main.py --parametros ..\parametros\bom.json   # usa uma configuração guardada
..\.venv\Scripts\python.exe main.py --arquivo ..\dados\outro.txt     # outro registro
..\.venv\Scripts\python.exe main.py --sem-figuras                    # não abre as janelas
..\.venv\Scripts\python.exe main.py --help                           # todas as opções
```

Se o registro tiver sessão (gravada pela interface), o `main.py` usa os parâmetros, a descrição e as decisões dela; `--parametros` aplica uma configuração por cima.

Não rode os `item_x/utils.py` diretamente: são bibliotecas de funções, chamadas pelo `analise.py`.

---

## Usando a interface

### A janela

- **Seletor Lista 1 | ECG-3c** no topo da barra lateral: troca os passos mostrados. Cada lista lembra o passo em que você estava, e os resultados de uma não se perdem ao ir para a outra.
- **Cabeçalho**: no ECG-3c, o arquivo de trabalho ("(não carregado)" até o passo 1 rodar); na Lista 1, o nome da lista. Depois que um passo roda, aparecem os parâmetros usados nele.
- **Barra lateral**: os passos, na ordem de processamento. À esquerda de cada um, ✓ verde (já rodou) ou ○ (não rodou). Depois do nome, um selo quando há algo a notar:
  - **i** azul (aviso): um achado nos dados, só para informar (ex.: amostras saturadas, uma extrassístole).
  - **!** laranja (ação): algo para você fazer (ex.: batimentos sugeridos para rejeição esperando revisão).

  No fim da barra, depois de uma linha fina, fica a **Ajuda** (com "?"): uma aba para cada documento (Como usar, Implementação, Biblioteca, Exercícios 1 a 4). Um link para outro documento troca de aba; um link da internet abre no navegador.
- **Abas do passo**:
  - **Parâmetros** (sempre a primeira). À esquerda: os campos, o botão **Executar** e, ao lado, **Valores padrão** (só deste passo), a lista dos métodos fixos e as caixas de ação e aviso. À direita: o resultado do passo (o registro, com as tabelas formatadas) e os quadros de verificação.
  - **Uma aba por figura**. A rodinha do mouse amplia a figura (até 8×, em volta do cursor). Embaixo fica a barra do Matplotlib (mover, zoom numa região, salvar a figura) com **⧉ Abrir em janela**, que abre uma cópia congelada da figura numa janela separada: serve para comparar o antes e o depois de mudar um parâmetro.

Cada passo lembra a última aba aberta. Depois de **Executar**, a tela volta para Parâmetros, para mostrar o resultado.

### Ordem dos passos e parâmetros

Um passo só roda depois dos anteriores; **Executar** roda antes os que faltam. Mudar um parâmetro descarta o passo em que ele é usado e todos os seguintes (o ✓ some): a interface nunca mostra um resultado feito com uma configuração antiga. **Valores padrão** volta os parâmetros do passo ao padrão (fica apagado quando eles já estão no padrão) e não roda nada: depois clique em Executar.

| Passo | O que faz | Parâmetros |
|---|---|---|
| 1 Carregar arquivo | escolhe o arquivo, o tipo de registro e os canais; mostra as primeiras linhas do arquivo | tipo de registro, canais, descrição |
| 2 Inspeção | verificações de qualidade no tempo e na frequência, índices de qualidade (SQI), máscara de saturação | folga da máscara |
| 3 Filtro da rede | detecta a rede (50 ou 60 Hz) e a remove com o filtro adaptativo LMS | frequência da rede (automática, 50, 60, sem filtro), pico mínimo, constante de tempo τ |
| 4 Interpolação | de 1000 para 4000 amostras/s (polifásica) | fator L, trecho mostrado nas figuras |
| 5 Detecção | localiza os batimentos | (métodos fixos) |
| 6 Batimentos e RR | enquadra e alinha os batimentos, classifica cada um (normal, ventricular, supraventricular, artefato) | correlação mínima, fração de prematuridade, janela antes e depois da marca |
| 7 Rejeição | decide quais batimentos entram na média; aba de revisão manual | limite do RMS |
| 8 Promediação | batimento médio, ruído residual, vetor magnitude | — |
| 9 QRS e QT | início e fim do QRS, fim da T, QT e QTc, no promediado e em cada batimento | — |
| 10 Variabilidade: tempo | intervalos RR, filtro de média móvel, estatísticas por minuto, seleção M ± 2σ | reamostragem do RR |
| 11 Variabilidade: frequência | periodograma, Welch e AR; potências VLF, LF e HF | pedaço do Welch, ordem do AR |
| 12 Resultados | onde e o que gravar; **Salvar resultados**, **Salvar parâmetros…**; aba Relatório (exemplo) | pasta de saída |

### Passo 1: carregar

O caminho do `dados/ECG_XYZ.txt` já vem preenchido, mas o arquivo só é lido quando você manda: **Carregar arquivo** (só este passo) ou **Rodar tudo** (todos os passos). Use **Escolher…** para outro arquivo. A prévia mostra as 12 primeiras linhas e o total de linhas, para conferir o formato antes de carregar.

Tipos de registro: "ECG de 3 canais X, Y, Z" é o único pronto. "Cinta Polar H10" e "PPG" aparecem desativados ("em breve").

Formato esperado do ECG de 3 canais: texto, uma linha de cabeçalho, colunas tempo, referência (ignorada), X, Y, Z. A frequência de amostragem sai da coluna de tempo.

Canais: pode escolher um, dois ou os três. O vetor magnitude (passo 8) só é calculado com X, Y e Z juntos.

No bloco **Parâmetros** do passo 1:

- **Carregar parâmetros…**: aplica uma configuração guardada (ver "Sessão e configurações"). Só os passos afetados perdem o ✓, e a barra de status diz o que mudou.
- **Restaurar padrões dos parâmetros**: volta todos os parâmetros ao padrão, depois de confirmar (a lista do que vai mudar aparece na pergunta).

### Passo 7: revisão dos batimentos

A aba **Revisão dos batimentos** tem:

- **Sugeridos para rejeição** (tabela de cima, à esquerda): os batimentos que os critérios automáticos rejeitam, do pior para o menos grave. Colunas: tempo, correlação, RMS, máscara, motivo principal e situação (*pendente*, *aceito* ou *rejeitado*). Embaixo, **Automático: rejeitar todos os pendentes**.
- **Aceitos perto do limite** (tabela de baixo): os aceitos que ficaram mais perto de algum limite, para conferir. Com **Mostrar todos os aceitos**, lista todos.
- À direita: o batimento escolhido desenhado sobre a mediana, canal por canal, todos os motivos, os botões **Aceitar**, **Rejeitar** e **Voltar a pendente**, e ◀ ▶ para passar ao próximo.

Cada decisão vale na hora: o passo 7 roda de novo (menos de 1 s) e os passos seguintes precisam ser refeitos. Enquanto houver pendentes, vale a sugestão automática (rejeitar) e o passo fica com o selo **!**.

### Passo 12: resultados

- **Pasta de saída**: cada gravação cria uma **subpasta nova** `<registro>_<data-hora>` (se já houver uma do mesmo minuto, a nova ganha `_2`, `_3`…), então nada é sobrescrito. O campo mostra o caminho completo; **Escolher…** troca só o lugar onde essas subpastas são criadas (padrão `DSP/resultados/`), e a escolha vale para as próximas gravações.
- **O que será salvo**: a árvore dos arquivos de cada passo. Passos não rodados não são salvos.
- **Salvar resultados**: grava os passos rodados (ver "Arquivos gerados").
- À direita: a tabela de parâmetros (em cinza os de passos não rodados), **Salvar parâmetros…**, a descrição e as decisões manuais.

A aba **Relatório** mostra o `RELATORIO.md`: o relatório de exemplo, feito com o registro do professor e os parâmetros padrão. Os números dele não mudam com a análise aberta; servem de referência para comparar.

---

## Lista 1: exercícios 1 a 4

Os exercícios da Lista 1 (enunciado `PDS_Homework202xA.pdf`) em 13 passos, agrupados por exercício. Funcionam como os do ECG-3c: aba **Parâmetros** com **Executar** e **Valores padrão**, uma aba por figura com zoom e "Abrir em janela", e o resultado formatado à direita. Os passos marcados com ✚ não eram pedidos no enunciado.

| Passo | O que faz | Parâmetros |
|---|---|---|
| **1 Autocorrelação** | | |
| 1.1 Sinais e estatística ✚ | x1 (senoide), x2 (ruído uniforme) e x = x1 + x2; média, variância e desvio padrão | frequência, pico a pico da senoide e do ruído, amostragem, duração (períodos), semente |
| 1.2 Quantização ✚ | x1 quantizado e o erro (máximo Δ/2) | número de bits |
| 1.3 Correlação ✚ | correlação, covariância e coeficiente de correlação de x1 com x1, x2, x, −x1 e 10·x1; exemplo de atraso | atraso de exemplo |
| 1.4 Detecção da senoide | autocorrelação dos três sinais; detecção da senoide (período, amplitude, potências, SNR) para várias durações | média móvel, atrasos, durações testadas |
| **2 Convolução** | | |
| 2.1 Convolução | x(t), h(t) e y(t) = x * h | decaimento de x, duração de x, coeficientes de h |
| **3 Filtro FIR** | | |
| 3.1 Sinal S | as três senoides, contínuo × amostrado | f1, f2, f3, amostragem, duração |
| 3.2 Espectro de S | DFT de um trecho × FFT do sinal inteiro; DFT passo a passo em algumas frequências ✚ | amostras do trecho, frequências do passo a passo |
| 3.3 Projeto do FIR | método da janela (Hamming), coeficientes, resposta em frequência, verificação da especificação | fim da banda de passagem, transição, atenuação mínima |
| 3.4 Filtragem | saída do filtro; espectros de S e da saída sobrepostos à resposta do filtro | — |
| **4 Notch IIR** | | |
| 4.1 ECG e reamostragem | `dados/ECGtest03.txt` (500 Hz), trecho inicial reamostrado para uma frequência múltipla da rede | arquivo, trecho, nova amostragem |
| 4.2 Projeto do notch | polos e zeros, coeficientes, H(z), equação de diferenças, resposta em frequência | frequência do notch, largura de 3 dB |
| 4.3 Filtragem do ECG | original × filtrado, no tempo e no espectro | — |
| 4.4 Notches extras ✚ | outros notches em cascata (harmônicos) | frequências (separadas por ";") |
| **Resultados** (⇩) | pasta de saída, o que será salvo, **Salvar resultados**; **Carregar parâmetros…**, **Salvar parâmetros…**, **Restaurar padrões** | pasta de saída |

Diferenças para o ECG-3c:

- Os exercícios são independentes: **Executar** num passo roda antes os passos que faltam *do mesmo exercício*, e mudar um parâmetro refaz só os passos seguintes daquele exercício.
- Não há arquivo de registro nem sessão: os parâmetros voltam ao padrão quando o programa é aberto de novo, a menos que você os carregue de uma configuração guardada.
- **Resultados** não é um passo que roda (não tem ✓): é a tela de gravação. Como a Lista 1 não tem passo 1, os botões de parâmetros ficam nela.
- Listas de números (coeficientes de h, durações, frequências) são escritas separadas por ";".
- Outro arquivo de ECG para o 4.1 pode ser indicado pelo nome (relativo à pasta `DSP`) ou pelo caminho completo.

As contas usam as funções do `dsp_utils.py`, com NumPy e SciPy. Os scripts originais (`dsp1.py` a `dsp4.py`) guardam as versões na unha e continuam rodando sozinhos; os números conferem com os da Lista 1.

---

## Sessão e configurações

São três arquivos com papéis diferentes, todos no mesmo formato (parâmetros agrupados por passo, com a lista dos passos que tinham rodado):

| | Para quê | Quando grava | Quando lê |
|---|---|---|---|
| **Sessão do registro** (`dados/ECG_XYZ.sessao.json`) | o estado de trabalho *daquele* arquivo: descrição, parâmetros (inclusive o que foi digitado e não executado) e decisões manuais | sozinha, ao fechar o programa ou abrir outro arquivo, se o arquivo tinha sido carregado | sozinha, ao abrir o mesmo arquivo |
| **Configuração guardada** (`parametros/*.json`) | parâmetros para reusar em outras amostras, por exemplo os de um aparelho (`polar_h10.json`) | **Salvar parâmetros…** (passo 12; na Lista 1, em Resultados) | **Carregar parâmetros…** (passo 1; na Lista 1, em Resultados) |
| **`parametros.json` nos resultados** | o registro do que gerou aqueles resultados: só os parâmetros dos passos que rodaram | junto com **Salvar resultados** | — (consulta) |

Ao abrir um arquivo com sessão, os parâmetros e a descrição já aparecem nos campos. Ao clicar em **Carregar arquivo**, se a sessão tinha rodado mais passos, o programa pergunta se deve rodar de novo até lá (Sim é o padrão).

Um arquivo de configuração de uma lista é recusado na outra, com aviso. As configurações e as sessões antigas (formato anterior, sem agrupar por passo) também são lidas.

As decisões manuais ficam guardadas pelo instante do batimento (com tolerância de 100 ms), então continuam valendo mesmo que um parâmetro anterior mude um pouco a posição das marcas.

## Arquivos gerados

Em cada gravação, `resultados/<registro>_<data-hora>/` tem um `parametros.json` e uma subpasta por passo rodado.

**ECG-3c:**

| Subpasta | Arquivos |
|---|---|
| `02_inspecao` | `ecg_qualidade.png`, `ecg_espectro.png`, `verificacoes_tempo` e `verificacoes_frequencia` (.png e .csv) |
| `03_rede` | `rede_lms.png`, `ecg_espectro_sem_rede.png`, `verificacoes_frequencia_sem_rede` (.png e .csv) |
| `04_interpolacao` | `ecg_xyz_3m00_3m10.png`, `ecg_xyz_zoom.png` |
| `05_deteccao` | `deteccao_etapas.png` |
| `06_batimentos` | `enquadramento_janelas.png`, `alinhamento_antes_depois.png`, `alinhamento_zoom_qrs.png`, `alinhamento_exemplo.png`, `RR_tempo.png` |
| `07_rejeicao` | `rejeicao_criterios.png`, `rejeicao.png` (esta só no arquivo; na tela, a aba de revisão faz o papel dela) |
| `08_promediacao` | `marca_x_picos.png`, `promediado.png`, `ruido_residual.png`, `vetor_magnitude.png`, `promediado.csv` |
| `09_qrs_qt` | `qt_inicio_qrs.png`, `qt_tangente_promediado.png`, `qt_promediado_resumo.png`, `qt_batimentos_tempo.png`, `qtc_x_rr.png`, `qt_promediado.csv`, `qt_por_batimento.csv` |
| `10_vfc_tempo` | `rr_filtrado.png`, `rr_selecao.png`, `intervalos_rr.csv`, `estatisticas_rr.csv`, `resumo_selecao_rr.csv` |
| `11_vfc_frequencia` | `rr_reamostrado.png`, `rr_periodograma.png`, `welch_ruido_branco.png`, `rr_welch.png`, `rr_welch_tamanhos_nn.png`, `rr_ar.png`, `rr_ar_ordem.png`, `potencias_espectrais.csv`, `welch_tamanho_pedaco_nn.csv` |

**Lista 1** (pasta `resultados/lista1_<data-hora>/`): uma subpasta por passo rodado (`1.1_sinais`, `1.2_quantizacao`, …, `4.4_extras`), com as figuras do passo e um `resultado.txt` com o texto do registro (na Lista 1, boa parte do resultado são tabelas e números).

As tabelas CSV usam ponto decimal; os quadros de verificação usam vírgula (são textos para leitura).

## Organização do código

| Arquivo | Conteúdo |
|---|---|
| `analise.py` | o núcleo do ECG-3c: `Parametros` (tudo o que pode ser escolhido), `Analise` (um método por passo, invalidação, sessão, configurações, decisões manuais, gravação), `PASSOS`, `METODOS` (os métodos fixos que a interface mostra), `TIPOS_REGISTRO` e as funções de gravação comuns às duas listas |
| `lista1.py` | a Lista 1: `Parametros` e `Lista1` (um método por passo), no mesmo molde do `analise.py` |
| `interface.py` | só mostra e chama o `analise.py` e o `lista1.py` (PySide6 com as figuras do Matplotlib dentro das abas) |
| `main.py` | roda o ECG-3c sem interface |
| `item_a/utils.py` | leitura, qualidade, rede (LMS), interpolação |
| `item_b/utils.py` | detecção, enquadramento, alinhamento, rejeição, promediação, ruído, vetor magnitude |
| `item_c/utils.py` | instantes, intervalos RR, classificação dos batimentos |
| `item_d/utils.py` | QRS, fim da T, QT e QTc |
| `item_e/utils.py` | média móvel do RR e estatísticas |
| `item_f/utils.py` | seleção M ± 2σ |
| `item_g/utils.py` | reamostragem do RR e espectros |
| `../dsp_utils.py` | funções dos exercícios 1 a 4, com NumPy/SciPy (o laço equivalente fica num comentário); a Lista 1 usa quase todas, o ECG-3c usa `espectro` e `resposta_frequencia` |

As funções trazem as decisões de projeto nas docstrings, e as contas compactas têm um comentário com o laço equivalente.

## Limitações conhecidas

- Só o formato do arquivo do professor é lido. Cinta Polar H10 e PPG ainda não (falta um arquivo de exemplo).
- O processamento roda na mesma linha da interface: durante os passos mais longos (rede e batimentos, alguns segundos), a janela não responde.
- Só a frequência fundamental da rede é removida; os harmônicos e um pulso de 248 ms do aparelho ficam no sinal. Foi testado que eles não alteram o QT (ver o `RELATORIO.md`).
- Batimentos de escape (ventriculares, mas atrasados) seriam classificados como "artefato". Não aparecem neste registro.
