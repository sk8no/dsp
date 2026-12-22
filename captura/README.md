# Captura ao vivo

Programa separado do DSP que só **capta, mostra e grava** o sinal bruto de um sensor. O tratamento do sinal e as métricas ficam no DSP, que lê os arquivos gravados aqui.

```
captura  ──(arquivo em dados/capturas/)──►  DSP: tratamento ──► métricas
```

## Instalar e rodar

A partir da pasta `DSP`, com a mesma `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r captura\requirements.txt
.\.venv\Scripts\python.exe captura\monitor.py               # escolhe o sensor na janela
.\.venv\Scripts\python.exe captura\monitor.py --simulado    # já com o sensor simulado
```

## Sensores

| Sensor | O que é | Observação |
|---|---|---|
| Berry PPG (Bluetooth) | o sensor de PPG do `monitor_ppg` | endereço padrão `00:A0:50:AE:AE:B8`; **Procurar…** lista os aparelhos por perto |
| Simulado (PPG, sem aparelho) | uma onda de pulso artificial a 100 Hz | para testar a tela e a gravação sem o aparelho |
| Polar H10 | ECG da cinta | próxima etapa |

## Usar

1. Escolha o sensor (e o endereço, no Berry) e clique em **Conectar**. O status mostra o que está acontecendo, inclusive o erro real quando a conexão falha; o programa segue tentando até você clicar em **Desconectar**.
2. O gráfico mostra os últimos segundos (**Janela na tela**). Embaixo: amostras por segundo que estão chegando (compare com a nominal), total de amostras e tempo conectado.
3. Escreva uma **descrição** (vai para o arquivo), escolha a **duração** (0 = até clicar em Parar) e clique em **● Gravar**. O botão mostra o tempo; ao parar, a barra de status mostra o arquivo e o resumo.

## Arquivo gravado

`dados/capturas/<sensor>_<AAAA-MM-DD_HHMMSS>.csv` (nunca sobrescreve). Cabeçalho e resumo em linhas com `#`; uma linha por amostra:

| Coluna | O quê |
|---|---|
| `amostra` | número da amostra (0, 1, 2…) |
| `t_s` | tempo da amostra: pelo relógio do sensor, quando ele manda (Polar); senão, `amostra / fs_nominal` (Berry) |
| `t_chegada_s` | quando o bloco dessa amostra chegou ao computador, desde o início da gravação |
| `ppg` (ou `ecg`…) | o valor, na unidade do sensor (está no cabeçalho) |

No fim do arquivo, o resumo: número de amostras, **fs estimada** (reta do tempo de chegada × número da amostra: diz se o sensor amostra mesmo na frequência nominal) e o **maior intervalo entre blocos** (um valor grande indica pacotes perdidos ou conexão engasgando).

## Organização

| Arquivo | Papel |
|---|---|
| `sensores/base.py` | interface comum: `iniciar`, `parar`, `status` e a fila de blocos; a comunicação roda numa thread própria |
| `sensores/berry_ppg.py` | o sensor de PPG (adaptado do `sensor.py` do `monitor_ppg`) e `procurar()` |
| `sensores/simulado.py` | o sensor simulado |
| `gravador.py` | grava o bruto com cabeçalho e resumo |
| `monitor.py` | a janela (PySide6 + pyqtgraph): conectar, ver ao vivo, gravar |
