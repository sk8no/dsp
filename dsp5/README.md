# Exercício 5 — ECG de 3 canais (ECG_XYZ)

Análise de um registro de ECG de 5 minutos com três canais ortogonais (X, Y, Z), amostrado a 1000 Hz: interpolação, promediação de batimentos (ECG de alta resolução), intervalos RR, intervalos QT e QTc, estatísticas e espectro da variabilidade da frequência cardíaca.

## Como rodar

```
pip install -r requirements.txt
python main.py
```

O arquivo `ECG_XYZ.txt` precisa estar na mesma pasta do `main.py`. O script imprime os resultados de cada item no terminal, grava as figuras e tabelas na pasta do item e, no fim, abre todas as figuras.

## Organização

- `main.py`: fluxo principal. Roda os itens em ordem, um bloco comentado por item, e grava as saídas.
- `dsp_utils.py`: funções dos exercícios anteriores (convolução, correlação com senoide, DFT, resposta em frequência).
- `item_x/utils.py`: funções de cada item, com docstrings e as decisões de projeto nos comentários.
- `item_x/`: figuras (`.png`) e tabelas (`.csv`) geradas pelo item.

| Item | O que faz | Saídas principais |
|---|---|---|
| a | Leitura do arquivo e interpolação polifásica de 1000 para 4000 amostras/s | gráfico de 3:00 a 3:10 e zoom de 100 ms |
| b | Detecção (energia das derivadas dos 3 canais), enquadramento, alinhamento por correlação, rejeição, promediação, ruído residual (média com sinais alternados) e vetor magnitude com passa-altas de 25, 40 e 80 Hz | figuras de cada etapa, `promediado.csv` |
| c | Intervalos RR a partir das marcas alinhadas e identificação dos batimentos ectópicos | `RR_tempo.png`, `intervalos_rr.csv` |
| d | Início e fim do QRS, fim da onda T pelo método da tangente, QT e QTc (Bazett, Fridericia, Framingham e Hodges) no promediado e em cada batimento, e comparação das correções pela inclinação QTc × RR | `qt_promediado.csv`, `qt_por_batimento.csv` |
| e | Filtro de média móvel de 3 termos com correção do atraso e estatísticas em 5 minutos e por minuto | `rr_filtrado.png`, `estatisticas_rr.csv` |
| f | Seleção dos RR na faixa M ± 2σ | `rr_selecao.png`, `resumo_selecao_rr.csv` |
| g | Reamostragem a 4 Hz e espectro (periodograma, Welch e AR) das séries original, selecionada e NN | espectros, `potencias_espectrais.csv` |

## Dependências

Python 3 com NumPy, SciPy, Matplotlib e pandas (`requirements.txt`).
