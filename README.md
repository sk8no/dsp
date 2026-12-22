# DSP: Processamento Digital de Sinais

Exercícios da disciplina de Processamento Digital de Sinais, reunidos num programa com interface gráfica:

- **Lista 1** (exercícios 1 a 4): autocorrelação, convolução, filtro FIR pelo método da janela e notch IIR por polos e zeros.
- **ECG-3c** (exercício 5, continuado como projeto pessoal): análise de um ECG de 3 canais em 12 passos, com remoção da rede elétrica por filtro adaptativo, ECG de alta resolução, QRS, QT, QTc e variabilidade da frequência cardíaca.

O próximo passo é ler o ECG da cinta Polar H10.

## Começar

No Windows (PowerShell), a partir desta pasta:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r dsp5\requirements.txt
cd dsp5
..\.venv\Scripts\python.exe interface.py
```

Tudo sobre o uso está em [`dsp5/README.md`](dsp5/README.md), que também aparece na **Ajuda** da interface.

## Pastas

| Pasta / arquivo | Conteúdo |
|---|---|
| `dsp5/` | a interface (`interface.py`), a análise do ECG (`analise.py`, `item_a` … `item_g`), a Lista 1 (`lista1.py`) e a linha de comando (`main.py`) |
| `dsp_utils.py` | funções dos exercícios 1 a 4 com NumPy e SciPy, usadas pela interface |
| `dsp1.py` … `dsp4.py` | scripts originais dos exercícios 1 a 4, com as versões na unha (histórico; rodam sozinhos) |
| `dados/` | arquivos de entrada: `ECG_XYZ.txt` (exercício 5) e `ECGtest03.txt` (exercício 4) |
| `parametros/` | configurações de parâmetros guardadas pelo usuário |
| `resultados/` | o que a interface ou o `main.py --salvar` gravam (fora do Git) |

## Documentos

| Documento | Para quê |
|---|---|
| [`dsp5/README.md`](dsp5/README.md) | instalação, uso da interface e da linha de comando, arquivos gerados |
| [`dsp5/RELATORIO.md`](dsp5/RELATORIO.md) | o que cada passo do ECG-3c faz e por quê, com os resultados do registro de exemplo |
| [`dsp5/IMPLEMENTACAO.md`](dsp5/IMPLEMENTACAO.md) | as funções de cada passo e as funções de biblioteca usadas |
| [`BIBLIOTECA.md`](BIBLIOTECA.md) | catálogo de todas as funções, por tema |
| [`FUNCOES_EX1_A_4.md`](FUNCOES_EX1_A_4.md) | as funções dos exercícios 1 a 4, como foram entregues |
