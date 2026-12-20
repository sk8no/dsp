# Análise de ECG (exercício 5, agora projeto pessoal)

Programa que analisa um registro de ECG em 12 passos: inspeção da qualidade, remoção da rede elétrica, detecção e promediação dos batimentos (ECG de alta resolução), intervalos QRS, QT e QTc, e variabilidade da frequência cardíaca no tempo e na frequência. Pode ser usado pela **interface gráfica**, um passo por vez, ou pela **linha de comando**, tudo de uma vez.

O dado de exemplo é o `ECG_XYZ.txt` do professor: 5 minutos, três canais ortogonais X, Y e Z, 1000 amostras/s. O objetivo seguinte é ler o ECG da cinta Polar H10 (um canal).

Documentos:

| Arquivo | Para quê |
|---|---|
| `README.md` (este) | como instalar, rodar e usar |
| [`RELATORIO.md`](RELATORIO.md) | o que cada passo faz e por quê, em prosa, com os resultados do registro de exemplo |
| [`IMPLEMENTACAO.md`](IMPLEMENTACAO.md) | as funções chamadas em cada passo e as funções de biblioteca usadas |
| [`../BIBLIOTECA.md`](../BIBLIOTECA.md) | catálogo de todas as funções dos exercícios 1 a 5, por tema |
| [`../FUNCOES_EX1_A_4.md`](../FUNCOES_EX1_A_4.md) | funções dos exercícios 1 a 4 (histórico) |

---

## Instalação

O projeto fica dentro do repositório `DSP`, que tem o `dsp_utils.py` na raiz (funções dos exercícios anteriores, usadas aqui). A pasta `dsp5` precisa continuar dentro dela.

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
..\.venv\Scripts\python.exe interface.py                 # já sugere o ECG_XYZ.txt desta pasta
..\.venv\Scripts\python.exe interface.py outro_arquivo.txt
```

**Linha de comando** (roda todos os passos, grava tudo e abre as figuras no fim):

```powershell
cd dsp5
..\.venv\Scripts\python.exe main.py
```

O `main.py` é curto: escolhe o arquivo e os parâmetros iniciais, chama `rodar_tudo()` e `salvar()`. Se já existir uma sessão salva (ver abaixo), ele usa os parâmetros e as decisões dela.

Não rode os `item_x/utils.py` diretamente: são bibliotecas de funções, chamadas pelo `analise.py`.

---

## Usando a interface

### A janela

- **Cabeçalho**: o arquivo de trabalho ("(não carregado)" até o passo 1 rodar) e, depois que um passo roda, os parâmetros usados nele.
- **Barra lateral**: os 12 passos, na ordem de processamento. À esquerda de cada um, ✓ verde (já rodou) ou ○ (não rodou). Depois do nome, um selo quando há algo a notar:
  - **i** azul (aviso): um achado nos dados, só para informar (ex.: amostras saturadas, uma extrassístole).
  - **!** laranja (ação): algo para você fazer (ex.: batimentos sugeridos para rejeição esperando revisão).

  No fim da barra, depois de uma linha fina, fica a **Ajuda** (com "?", sem número, porque não é um passo): uma aba para cada documento do projeto (Como usar, Implementação, Biblioteca, Exercícios 1 a 4). Funciona mesmo sem arquivo carregado. Um link para outro documento troca de aba; um link da internet abre no navegador.
- **Abas do passo**:
  - **Parâmetros** (sempre a primeira). À esquerda: os campos que você pode mudar, o botão **Executar**, a lista dos métodos fixos do passo e as caixas de ação e aviso. À direita: o resultado do passo (o registro, com as tabelas formatadas) e os quadros de verificação.
  - **Uma aba por figura**. A rodinha do mouse amplia a figura (até 8×, em volta do cursor). Embaixo fica a barra do Matplotlib (mover, zoom numa região, salvar) com **⧉ Abrir em janela**, que abre uma cópia congelada da figura numa janela separada: serve para comparar o antes e o depois de mudar um parâmetro.

Cada passo lembra a última aba aberta. Depois de **Executar**, a tela volta para Parâmetros, para mostrar o resultado.

### Ordem dos passos e parâmetros

Um passo só roda depois dos anteriores. Mudar um parâmetro descarta o passo em que ele é usado e todos os seguintes (o ✓ some): a interface nunca mostra um resultado feito com uma configuração antiga.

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
| 12 Resultados | o que vai ser gravado e onde; **Salvar resultados**; aba Relatório (exemplo) | pasta de saída |

### Passo 1: carregar

O caminho do `ECG_XYZ.txt` já vem preenchido, mas o arquivo só é lido quando você manda (Executar ou **Rodar tudo**). Use **Escolher…** para outro arquivo. A prévia mostra as 12 primeiras linhas e o total de linhas, para conferir o formato antes de carregar.

Tipos de registro: "ECG de 3 canais X, Y, Z" é o único pronto. "Cinta Polar H10" e "PPG" aparecem desativados ("em breve").

Formato esperado do ECG de 3 canais: texto, uma linha de cabeçalho, colunas tempo, referência (ignorada), X, Y, Z. A frequência de amostragem sai da coluna de tempo.

Canais: pode escolher um, dois ou os três. O vetor magnitude (passo 8) só é calculado com X, Y e Z juntos.

**Rodar tudo** roda todos os passos que faltam, em ordem.

### Passo 7: revisão dos batimentos

A aba **Revisão dos batimentos** tem:

- **Sugeridos para rejeição** (tabela de cima, à esquerda): os batimentos que os critérios automáticos rejeitam, do pior para o menos grave. Colunas: tempo, correlação, RMS, máscara, motivo principal e situação (*pendente*, *aceito* ou *rejeitado*). Embaixo, **Automático: rejeitar todos os pendentes**.
- **Aceitos perto do limite** (tabela de baixo): os aceitos que ficaram mais perto de algum limite, para conferir. Com **Mostrar todos os aceitos**, lista todos.
- À direita: o batimento escolhido desenhado sobre a mediana, canal por canal, todos os motivos, os botões **Aceitar**, **Rejeitar** e **Voltar a pendente**, e ◀ ▶ para passar ao próximo.

Cada decisão vale na hora: o passo 7 roda de novo (menos de 1 s) e os passos seguintes precisam ser refeitos. Enquanto houver pendentes, vale a sugestão automática (rejeitar) e o passo fica com o selo **!**.

### Passo 12: resultados

Mostra a pasta de saída (com **Escolher…**), a árvore dos arquivos que vão ser gravados em cada passo, a tabela de parâmetros, a descrição e as decisões manuais. **Salvar resultados** grava tudo.

A aba **Relatório** mostra o `RELATORIO.md`: o relatório de exemplo, feito com o registro do professor e os parâmetros padrão. Os números dele não mudam com a análise aberta; servem de referência para comparar.

---

## Sessão

Ao lado do arquivo de dados fica um arquivo de sessão com o mesmo nome: `ECG_XYZ.txt` → `ECG_XYZ.sessao.json`. Ele guarda a descrição, os parâmetros e as decisões manuais da revisão. É gravado ao fechar a interface e ao salvar os resultados (também pelo `main.py`). Abrir o mesmo registro de novo devolve tudo como estava, e o `main.py` também usa a sessão. Para voltar aos valores padrão, apague o arquivo de sessão.

As decisões manuais ficam guardadas pelo instante do batimento (com tolerância de 100 ms), então continuam valendo mesmo que um parâmetro anterior mude um pouco a posição das marcas.

## Arquivos gerados

Na pasta de saída (por padrão, a pasta do arquivo de dados; no exemplo, a própria `dsp5`), cada passo grava nas subpastas `item_a` a `item_g` (os nomes vêm dos itens do enunciado original):

| Passo | Pasta | Arquivos |
|---|---|---|
| 2 Inspeção | `item_a` | `ecg_qualidade.png`, `ecg_espectro.png`, `verificacoes_tempo` e `verificacoes_frequencia` (.png e .csv) |
| 3 Rede | `item_a` | `rede_lms.png`, `ecg_espectro_sem_rede.png`, `verificacoes_frequencia_sem_rede` (.png e .csv) |
| 4 Interpolação | `item_a` | `ecg_xyz_3m00_3m10.png`, `ecg_xyz_zoom.png` |
| 5 Detecção | `item_b` | `deteccao_etapas.png` |
| 6 Batimentos | `item_b`, `item_c` | `enquadramento_janelas.png`, `alinhamento_antes_depois.png`, `alinhamento_zoom_qrs.png`, `alinhamento_exemplo.png`, `RR_tempo.png` |
| 7 Rejeição | `item_b` | `rejeicao_criterios.png`, `rejeicao.png` (esta só no arquivo; na tela, a aba de revisão faz o papel dela) |
| 8 Promediação | `item_b` | `marca_x_picos.png`, `promediado.png`, `promediado.csv`, `ruido_residual.png`, `vetor_magnitude.png` |
| 9 QRS e QT | `item_d` | `qt_inicio_qrs.png`, `qt_tangente_promediado.png`, `qt_promediado_resumo.png`, `qt_promediado.csv`, `qt_batimentos_tempo.png`, `qtc_x_rr.png`, `qt_por_batimento.csv` |
| 10 VFC tempo | `item_c`, `item_e`, `item_f` | `intervalos_rr.csv`, `rr_filtrado.png`, `estatisticas_rr.csv`, `rr_selecao.png`, `resumo_selecao_rr.csv` |
| 11 VFC frequência | `item_g` | `rr_reamostrado.png`, `rr_periodograma.png`, `welch_ruido_branco.png`, `rr_welch.png`, `rr_welch_tamanhos_nn.png`, `rr_ar.png`, `rr_ar_ordem.png`, `potencias_espectrais.csv`, `welch_tamanho_pedaco_nn.csv` |

As tabelas CSV usam ponto decimal; os quadros de verificação usam vírgula (são textos para leitura).

## Organização do código

| Arquivo | Conteúdo |
|---|---|
| `analise.py` | o núcleo: `Parametros` (tudo o que pode ser escolhido), `Analise` (um método por passo, invalidação, sessão, decisões manuais, gravação), `PASSOS`, `METODOS` (os métodos fixos que a interface mostra) e `TIPOS_REGISTRO` |
| `interface.py` | só mostra e chama o `analise.py` (PySide6 com as figuras do Matplotlib dentro das abas) |
| `main.py` | roda tudo sem interface |
| `item_a/utils.py` | leitura, qualidade, rede (LMS), interpolação |
| `item_b/utils.py` | detecção, enquadramento, alinhamento, rejeição, promediação, ruído, vetor magnitude |
| `item_c/utils.py` | instantes, intervalos RR, classificação dos batimentos |
| `item_d/utils.py` | QRS, fim da T, QT e QTc |
| `item_e/utils.py` | média móvel do RR e estatísticas |
| `item_f/utils.py` | seleção M ± 2σ |
| `item_g/utils.py` | reamostragem do RR e espectros |
| `../dsp_utils.py` | funções dos exercícios anteriores; aqui são usadas `espectro` e `resposta_frequencia` |

As funções trazem as decisões de projeto nas docstrings, e as contas compactas têm um comentário com o laço equivalente.

## Limitações conhecidas

- Só o formato do arquivo do professor é lido. Cinta Polar H10 e PPG ainda não (falta um arquivo de exemplo).
- O processamento roda na mesma linha da interface: durante os passos mais longos (rede e batimentos, alguns segundos), a janela não responde.
- Só a frequência fundamental da rede é removida; os harmônicos e um pulso de 248 ms do aparelho ficam no sinal. Foi testado que eles não alteram o QT (ver o `RELATORIO.md`).
- Batimentos de escape (ventriculares, mas atrasados) seriam classificados como "artefato". Não aparecem neste registro.
