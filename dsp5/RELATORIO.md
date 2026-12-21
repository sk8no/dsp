# Relatório: análise de ECG

Este relatório explica, em prosa e sem citar código, o que cada passo do programa faz, por que foi feito assim e o que ele dá no registro de exemplo. As funções que implementam cada passo estão no [`IMPLEMENTACAO.md`](IMPLEMENTACAO.md); como usar o programa está no [`README.md`](README.md).

O ponto de partida foi o exercício 5 da disciplina de Processamento Digital de Sinais (enunciado `PDS_Homework202xB.pdf`), feito primeiro em grupo e depois refeito como projeto pessoal. Os itens do enunciado continuam todos cobertos, mas reorganizados nos 12 passos do programa:

| Item do enunciado | Passo |
|---|---|
| a) interpolar para 4000 amostras/s e mostrar de 3:00 a 3:10 | 4 |
| b) detectar, enquadrar, alinhar e promediar; incluídos, rejeitados, ruído residual; vetor magnitude com passa-altas de 25, 40 e 80 Hz | 5 a 8 |
| c) intervalos RR e gráfico RR × tempo | 6 e 10 |
| d) QT nos três canais, QTc (comparando com Bazett), QRS, QT e QTc do promediado | 9 |
| e) média, desvio padrão, variância e RMS do RR original e filtrado (MA de 3 termos), em 5 min e por minuto | 10 |
| f) seleção M − 2σ < RR < M + 2σ | 10 |
| g) espectro do RR original e do selecionado | 11 |

Os passos 2 (inspeção) e 3 (filtro da rede) não eram pedidos. Entraram porque a inspeção mostrou rede elétrica forte no canal Z, e essa rede interferia na medida do QT.

**Registro de exemplo**: `ECG_XYZ.txt`, 299,1 s (5 min), três canais ortogonais X, Y e Z (derivações de Frank), 1000 amostras/s, resolução de 0,001.

Os números abaixo foram obtidos com os parâmetros padrão e sem decisões manuais na revisão.

---

## 1. Carregar arquivo

### Metodologia

O arquivo é lido como texto com uma linha de cabeçalho. A frequência de amostragem é obtida do passo da coluna de tempo, e o eixo de tempo é remontado pelo índice das amostras (evita erros de arredondamento acumulados na coluna). O usuário escolhe quais canais analisar. Todo o programa trata os canais de forma genérica, então a análise funciona com um, dois ou três canais. O vetor magnitude é a exceção: ele é o tamanho do vetor elétrico do coração no espaço, então só faz sentido com as três derivações ortogonais.

### Resultado

299.111 amostras, 1000 Hz, 299,1 s, canais X, Y e Z.

## 2. Inspeção

### Metodologia

Antes de processar, o sinal é examinado para decidir se precisa de algum tratamento. No tempo: valores inválidos; saturação (o valor máximo ou mínimo do canal repetido por 10 ms ou mais, sinal de que o conversor chegou ao limite); trechos parados (o mesmo valor por 20 ms ou mais, típico de eletrodo solto); saltos bruscos (blocos de 2 s com uma variação entre amostras vizinhas maior que o dobro da mediana dos blocos); a resolução; e a faixa ocupada pela linha de base (componente abaixo de 0,5 Hz, obtida com um passa-baixas de fase nula só para medir; o sinal não é alterado).

Na frequência, a partir da FFT do registro inteiro: a rede elétrica (o pico a ±0,5 Hz de 50 e de 60 Hz comparado com o mesmo cálculo feito 1 a 5 Hz ao lado, em dB); a fração de potência abaixo de 0,5 Hz (linha de base) e acima de 100 Hz (ruído); a frequência em que o espectro cai 10 dB (o filtro do aparelho de aquisição); e picos estreitos, separados em harmônicos da rede e "outros".

Também são calculados quatro índices de qualidade de sinal (SQI) da literatura, em janelas de 10 s: kSQI (curtose: o ECG limpo é "pontudo"); pSQI (potência de 5 a 15 Hz sobre a de 5 a 40 Hz: energia na faixa do QRS); basSQI (1 menos a fração da potência abaixo de 0,5 Hz; o limite da literatura é 1 Hz, mas com frequência cardíaca de ~59 bpm o próprio batimento fica abaixo de 1 Hz); e bSQI (concordância entre dois detectores de QRS diferentes).

As amostras saturadas, com uma folga de 50 ms para cada lado, formam uma máscara de "não confiável". A máscara não altera o sinal; ela é usada na rejeição dos batimentos (passo 7).

### Resultados

| Teste | X | Y | Z |
|---|---|---|---|
| Amostras saturadas | 0 | 42 | 0 |
| Trechos parados, saltos bruscos, valores inválidos | 0 | 0 | 0 |
| Faixa da linha de base | 0,52 | 1,37 | 0,63 |
| Rede 50 Hz (dB acima da vizinhança) | 7,9 | 5,4 | 21,9 |
| Rede 60 Hz (dB) | 0,5 | 0,1 | −1,3 |
| Queda de 10 dB (Hz) | 83 | 73 | 82 |
| Outros picos estreitos | 0 | 0 | 66, espaçados de 4,03 Hz |
| kSQI, pSQI, basSQI, bSQI | todas as janelas boas | todas boas | 28 de 29 no pSQI |

A máscara cobriu 0,14 s no canal Y.

### Análise

O sinal é de boa qualidade, com três achados. Primeiro, uma saturação curta no canal Y, perto de 35 s, que coincide com a extrassístole. Segundo, rede de 50 Hz clara nos três canais e forte no Z (22 dB acima da vizinhança). Terceiro, no canal Z, uma série de picos espaçados de 4,03 Hz, que é a assinatura de um pulso que se repete a cada 1/4,03 = 248 ms, provavelmente do próprio aparelho. A queda do espectro por volta de 75 a 83 Hz mostra o filtro passa-baixas do equipamento. Isso importa no passo 8: o passa-altas de 80 Hz do vetor magnitude cai justamente nessa borda.

![Sinal com os problemas marcados](relatorio/figuras/ecg_qualidade.png)

![Espectro de cada canal](relatorio/figuras/ecg_espectro.png)

## 3. Filtro da rede

### Metodologia

**Por que não um notch.** No exercício 4, a rede foi removida com um filtro notch IIR. Aqui o notch foi testado (aplicado nos dois sentidos, para não ter atraso) e descartado. O QRS é rápido e tem energia em 50 Hz. O notch retira essa parte do QRS e, por ser um filtro estreito (resposta ao impulso longa), devolve a energia retirada como uma oscilação de 50 Hz que dura cerca de ±1 s em volta de cada batimento. Essa oscilação está presa ao batimento, então a promediação não a remove: ela aparece no promediado e desloca a medida do fim da onda T. Um passa-baixas que cortasse a rede teria o mesmo problema e ainda cortaria parte do QRS.

**Cancelador adaptativo LMS.** A solução foi o filtro adaptativo de Widrow (Módulo G da disciplina) na configuração de cancelador de interferência. Como a rede não foi gravada separadamente, a referência é gerada pelo programa: um cosseno e um seno na frequência da rede. Com dois pesos, o filtro representa qualquer amplitude e fase. A cada amostra, ele estima a rede como a combinação dos dois, subtrai do sinal, e o resultado (o erro) é a saída. Os pesos são corrigidos na direção que diminui o erro. O passo de adaptação μ foi escolhido pela constante de tempo: μ = 1/(τ·fs), com τ = 1 s. Com τ = 3 s, o filtro não acompanhava as variações da rede no canal Z.

Três ajustes foram necessários para que o LMS não repetisse o defeito do notch:

1. **A frequência exata**: o pico do espectro perto de 50 Hz está em 49,97 Hz. Uma referência em 50,00 Hz giraria de fase em relação à rede real, e o filtro passaria o tempo todo perseguindo essa diferença.
2. **Não aprender durante o QRS**: de −100 a +150 ms em volta de cada batimento, o filtro continua subtraindo a rede estimada, mas não atualiza os pesos. Se aprendesse ali, tomaria a energia de 50 Hz do QRS por rede, e o resultado seria de novo uma oscilação presa ao batimento. As posições dos QRS vêm da mesma detecção do passo 5, aplicada ao sinal bruto.
3. **Aprender só com a parte rápida do sinal**: antes de atualizar os pesos, tira-se do sinal a sua média móvel de exatamente um período da rede (20 ms). Essa média contém a linha de base e a onda T, mas não contém a rede, porque a média de um período inteiro de uma senoide é zero. Sem isso, a onda T "empurraria" os pesos a cada batimento.

Só a frequência fundamental é removida. Os harmônicos (100 a 450 Hz) e o pulso de 248 ms ficam no sinal; o passo 9 mostra por que isso não afeta o QT.

### Resultados

Rede detectada em 50 Hz, frequência exata de 49,97 Hz. O filtro deixou de aprender em 24% das amostras (os trechos de QRS). Amplitude da rede antes e depois, medida pela FFT do registro inteiro (portanto uma média dos 5 minutos): X 0,012 → 0,005, Y 0,010 → 0,005, Z 0,046 → 0,005. A rede não é constante: no canal Z, em janelas de 10 s, ela fica em cerca de 0,014 até perto de 170 s e sobe para cerca de 0,11 depois, como mostra a curva de adaptação dos pesos na figura. Depois do filtro, o pico em 50 Hz ficou no nível da vizinhança: −0,3, −0,5 e 1,2 dB, contra 7,9, 5,4 e 21,9 dB antes.

### Análise

A amplitude residual de 0,005 nos três canais é o nível do próprio espectro do ECG em volta de 50 Hz: o pico da rede desapareceu. O primeiro segundo do registro é o tempo de aprender (os pesos começam em zero). A figura mostra os pesos convergindo e o trecho antes e depois.

O LMS e o notch são equivalentes quando o sinal é estacionário (um LMS de dois pesos com μ fixo se comporta como um notch). A diferença está nos dois ajustes que só o LMS permite: parar de aprender durante o QRS e aprender só com a parte rápida. Um notch é a escolha certa quando a interferência está numa frequência em que o sinal de interesse não tem energia; aqui o QRS tem.

![Filtro LMS: adaptação, espectros, antes e depois](relatorio/figuras/rede_lms.png)

## 4. Interpolação

### Metodologia

O sinal (já sem a rede) é interpolado de 1000 para 4000 amostras/s pelo método polifásico: insere três zeros entre as amostras e aplica um passa-baixas FIR que remove as imagens espectrais criadas pelos zeros. A média de cada canal é tirada antes e devolvida depois, para que o nível DC não gere um transitório nas pontas. A interpolação polifásica foi preferida à linear (usada no trabalho em grupo) porque reconstrói o sinal entre as amostras sem achatar os picos do QRS, desde que o sinal não tenha energia acima de 500 Hz, o que o espectro do passo 2 confirma.

A taxa de 4000 amostras/s (0,25 ms) é usada daqui em diante para o alinhamento e a promediação: um erro de alinhamento de 1 ms no QRS borraria o promediado.

### Resultados

1.196.444 amostras a 4000 Hz. As figuras mostram 3:00 a 3:10 com as amostras originais e as interpoladas, e um zoom de 100 ms.

![Original e interpolado de 3:00 a 3:10](relatorio/figuras/ecg_xyz_3m00_3m10.png)

![Zoom de 100 ms](relatorio/figuras/ecg_xyz_zoom.png)

## 5. Detecção

### Metodologia

A detecção é feita no sinal de 1000 Hz. Para cada canal, calcula-se a derivada (diferença central), que realça as subidas e descidas rápidas do QRS. A soma dos quadrados das derivadas dos canais forma o sinal de detecção. Assim o QRS aparece qualquer que seja a direção da atividade elétrica. Uma média móvel de 40 ms junta os vários picos de um mesmo QRS num "morro" só.

O limiar é robusto: o maior valor de cada bloco de 2 s é quase sempre um QRS; a mediana desses máximos ignora os poucos blocos com artefato, e o limiar é 30% dela. Em cada região acima do limiar, a marca é o ponto mais alto. Depois de um batimento, 250 ms são ignorados (período refratário).

A marca não é o pico do R, mas é o mesmo ponto em todos os batimentos, que é o que importa para enquadrar e para medir o RR.

### Resultados

293 batimentos; frequência cardíaca média de 58,8 bpm; RR de 731 a 1269 ms.

![Etapas da detecção](relatorio/figuras/deteccao_etapas.png)

## 6. Batimentos e RR

### Metodologia

**Enquadramento.** Em volta de cada marca, recorta-se uma janela de 250 ms antes a 450 ms depois, a 4000 Hz, nos três canais. A janela vai do começo da onda P ao fim da onda T. Batimentos que não cabem na gravação são descartados.

**Alinhamento.** A marca da detecção tem precisão de 1 ms e pode variar um pouco de batimento para batimento. Para alinhar, compara-se cada batimento com um modelo, a mediana de todos os recortes (a mediana não é puxada por batimentos muito diferentes). A comparação é feita só no trecho do QRS (−50 a +70 ms), onde um erro de 1 ms muda muito o sinal, com os três canais emendados num vetor só, para que todos recebam o mesmo deslocamento. Testam-se deslocamentos de −10 a +10 ms, de amostra em amostra (0,25 ms), e fica o de maior coeficiente de correlação. Essa correlação máxima diz também quão parecida é a forma do QRS com a dos outros batimentos.

**Classificação.** Quem decide se um batimento é uma extrassístole é o tempo; a forma só diz de que tipo é. Um batimento é prematuro quando o RR que termina nele é mais de 20% menor que a mediana de até 5 RR de cada lado (a mediana não se deixa levar pelo próprio batimento). A forma é diferente quando a correlação com o modelo fica abaixo de 0,98. Combinando os dois: prematuro com forma diferente é uma extrassístole ventricular; prematuro com forma normal, supraventricular (atrial, por exemplo); forma diferente sem ser prematuro é um artefato (um batimento normal com o QRS deformado por ruído).

**Série NN.** Só as extrassístoles tiram intervalos da série de intervalos "normal a normal" (NN), usada na variabilidade: um intervalo é NN quando os batimentos das duas pontas são normais, então cada extrassístole tira dois intervalos, o que termina nela e o que começa nela. Os outros intervalos continuam com os seus instantes reais, então retirar esses dois não desloca em fase as oscilações lentas da série. Um artefato não tira nada: o instante dele é real.

**Instantes precisos.** Para o RR, cada batimento recebe a marca alinhada (0,25 ms) sempre que a forma passou no critério de correlação, mesmo que depois ele seja rejeitado da promediação por ruído. Batimentos com forma diferente ficam com a marca da detecção (1 ms). A classificação usa as marcas da detecção: o critério compara diferenças de cerca de 200 ms, e foi verificado que as marcas alinhadas dão a mesma classificação.

### Resultados

292 batimentos enquadrados (1 descartado na borda). Deslocamentos de alinhamento de −10,00 a +1,25 ms, mediana 0. Correlação com o modelo: mediana 0,9989, mínima 0,0779. Uma extrassístole ventricular, em 35,3 s; nenhum batimento supraventricular nem artefato.

### Análise

A correlação mediana de 0,9989 mostra batimentos muito parecidos entre si. A mínima, 0,078, é a extrassístole, com um QRS completamente diferente; foi ela também que bateu no limite de −10 ms do alinhamento. O gráfico RR × tempo mostra o par típico de uma extrassístole: um intervalo curto (731 ms) seguido de um longo (1269 ms), a pausa compensatória.

![Alinhamento antes e depois](relatorio/figuras/alinhamento_antes_depois.png)

![RR × tempo com o ectópico marcado](relatorio/figuras/RR_tempo.png)

## 7. Rejeição

### Metodologia

Um batimento entra na promediação se passar em quatro critérios, que olham coisas diferentes:

1. **Forma do QRS**: correlação com o modelo de pelo menos 0,98 (valor usual em ECG de alta resolução).
2. **Ruído na janela inteira**: o RMS da diferença entre o batimento e a mediana não pode passar de 2,5 vezes o RMS típico (a mediana dos RMS). A correlação só olha o QRS; este critério pega batimentos com o QRS certo, mas com ruído no resto da janela. Antes de calcular o RMS, tira-se da diferença, em cada canal, a reta que melhor se ajusta a ela. Um deslocamento ou uma inclinação lenta é linha de base, que se decidiu não tratar (o sinal não é alterado; a reta sai só da comparação).
3. **Máscara**: nenhuma amostra da janela pode estar marcada como não confiável (saturação, passo 2).
4. **Tempo**: o batimento não pode ser prematuro (passo 6). Uma extrassístole supraventricular teria o QRS normal e passaria na correlação, mas a onda P é outra e a janela pega a onda T do batimento anterior mais cedo.

Os rejeitados são ordenados pela gravidade, quanto passam do limite. Para a correlação e para o RMS, a razão vale 1 exatamente no limite; a máscara e a prematuridade vão para o topo. Os aceitos mais perto do limite também são listados, para conferência.

Depois dos critérios automáticos, o usuário tem a palavra final: na tela de revisão, cada batimento sugerido para rejeição pode ser aceito ou rejeitado, e qualquer aceito pode ser rejeitado. As decisões ficam guardadas na sessão, pelo instante do batimento. Enquanto não há decisão, vale a sugestão automática.

### Resultados

Limite do RMS: 0,134 (2,5 × 0,054). 290 aceitos, 2 rejeitados:

| Tempo | Correlação | RMS | Máscara | Motivos |
|---|---|---|---|---|
| 35,3 s | 0,078 | 3,057 | 142 ms | correlação, RMS, máscara, prematuro |
| 68,8 s | 0,988 | 0,171 | 0 | RMS |

Aceitos mais perto do limite: 37,5 s, 2,1 s e 36,6 s (RMS de 0,097 a 0,125).

### Análise

O batimento de 35,3 s é a extrassístole, rejeitada pelos quatro critérios. O de 68,8 s tem o QRS normal (correlação 0,988), mas ruído muscular no canal Z depois do QRS: só o critério de RMS o pega, e é para isso que ele existe.

Retirar a reta antes do RMS foi uma correção feita no caminho. Sem ela, o batimento de 195,4 s, de forma normal e com a linha de base 0,5 abaixo no canal Y, era rejeitado. Como se decidiu não corrigir a linha de base, não faz sentido rejeitar por ela; além disso, as diferenças de nível inflavam o RMS típico e o limite, escondendo batimentos com ruído de verdade.

![Critérios de rejeição ao longo do registro](relatorio/figuras/rejeicao_criterios.png)

![Rejeição: critérios, lista e o pior batimento](relatorio/figuras/rejeicao.png)

## 8. Promediação

### Metodologia

O batimento promediado é a média, instante a instante, dos batimentos aceitos e alinhados. Com os batimentos ruins já rejeitados, a média reduz mais o ruído aleatório que a mediana (a mediana deixa cerca de 25% mais ruído). Para ruído aleatório, o RMS do ruído cai com a raiz do número de batimentos.

O ruído residual é estimado de três formas:

1. **Teoria**: o ruído de um batimento isolado (desvio da diferença para o promediado) dividido por √N.
2. **Média com sinais alternados**: os batimentos são somados com sinais +, −, +, −… O PQRST, igual em todos, se cancela, e sobra só o ruído, do mesmo tamanho do que ficou na média normal. Vale para a janela inteira e não supõe que o ruído seja aleatório.
3. **Segmento isoelétrico**: o desvio padrão do promediado entre −250 e −170 ms (antes da onda P), depois de tirar uma reta.

**Vetor magnitude.** Com os três canais, o promediado de cada um é filtrado por um passa-altas Butterworth de 4ª ordem, aplicado nos dois sentidos (fase nula: não desloca o fim do QRS), em 25, 40 e 80 Hz. O vetor magnitude é √(X² + Y² + Z²), instante a instante. O ruído é medido de novo aplicando o mesmo filtro à média alternada.

### Resultados

290 batimentos na média.

| Canal | Ruído de 1 batimento | Teoria (÷√N) | Média alternada | Segmento isoelétrico |
|---|---|---|---|---|
| X | 0,1059 | 0,0062 | 0,0017 | 0,0035 |
| Y | 0,2240 | 0,0132 | 0,0035 | 0,0072 |
| Z | 0,0939 | 0,0055 | 0,0027 | 0,0098 |

Vetor magnitude: pico de 2,952 (25 Hz), 1,512 (40 Hz) e 0,443 (80 Hz); ruído residual de 0,0024, 0,0020 e 0,0016.

### Análise

A média alternada dá um ruído três a quatro vezes menor que a teoria. A teoria usa o "ruído de um batimento", que inclui também a variação real da forma de um batimento para outro (a respiração muda um pouco a amplitude). Essa parte não é ruído e não se cancela na média alternada. O segmento isoelétrico fica entre os dois e, no canal Z, acima, porque o trecho de 80 ms inclui um resto de variação lenta que a reta não tira.

O vetor magnitude com 80 Hz é só informativo: o corte cai na borda do filtro do aparelho (passo 2), onde quase não sobra sinal.

![Promediado, mediana e um batimento isolado](relatorio/figuras/promediado.png)

![Ruído residual pela média alternada](relatorio/figuras/ruido_residual.png)

![Vetor magnitude](relatorio/figuras/vetor_magnitude.png)

## 9. QRS e QT

### Metodologia

**Início e fim do QRS**, no promediado: a energia das derivadas dos canais (soma dos quadrados), suavizada em 5 ms. A partir da marca, anda-se para trás (início) e para a frente (fim) enquanto a energia passa de 1% do máximo. No segmento PR a energia fica em cerca de 0,1% do máximo, então 1% está dez vezes acima do repouso. Com 2% ou 5%, o início pulava a parte lenta do começo do QRS. Usar a energia dos três canais juntos dá um início só: o primeiro instante em que qualquer direção começa a se ativar.

**Fim da onda T** pelo método da tangente, em cada canal: a linha de base é o nível médio do segmento PR (40 a 10 ms antes do início do QRS); o pico da T é o ponto mais afastado dessa linha depois do QRS; depois do pico, procura-se a descida mais rápida em direção à linha de base; o fim da T é onde a reta tangente nesse ponto cruza a linha de base. Antes de derivar, o canal é suavizado com média móvel de 20 ms: a onda T é lenta (~200 ms) e não se deforma, e sai o ruído que a derivada amplificaria.

**QT** vai do início do QRS ao fim da T. O QT global é o maior entre os canais (a repolarização termina quando termina no último canal).

**QTc**: Bazett (QT/√RR), Fridericia (QT/∛RR), Framingham (QT + 154·(1 − RR)) e Hodges (QT + 1,75·(FC − 60)), com o RR médio dos batimentos normais para o promediado.

**QT de cada batimento**: o mesmo método da tangente em cada batimento aceito, com o início do QRS do promediado (os batimentos estão alinhados, e o detector de início falhava em batimentos isolados com ruído). Cada QT é corrigido pelo RR anterior, o ciclo que "preparou" a repolarização; batimentos cujo RR anterior envolve a extrassístole ficam sem QTc. Para comparar as correções, calcula-se a inclinação da reta QTc × RR: uma correção perfeita deixaria o QTc independente do RR (inclinação zero).

### Resultados

Promediado (290 batimentos), RR médio de 1021,3 ms (58,7 bpm):

- início do QRS em −36,50 ms da marca; fim em +53,25 ms; **QRS de 89,8 ms**;
- fim da T em 335,7 (X), 340,6 (Y) e 335,9 ms (Z);

| Canal | QT | Bazett | Fridericia | Framingham | Hodges |
|---|---|---|---|---|---|
| X | 372,2 | 368,3 | 369,6 | 368,9 | 370,0 |
| Y | 377,1 | 373,2 | 374,5 | 373,9 | 374,9 |
| Z | 372,4 | 368,4 | 369,7 | 369,1 | 370,2 |
| **global** | **377,1** | **373,2** | **374,5** | **373,9** | **374,9** |

Por batimento (290 batimentos, 289 com RR anterior válido): QT de 370,7 ± 2,4 ms (X), 376,3 ± 2,1 (Y), 371,0 ± 1,9 (Z); global 376,3 ± 2,1 ms.

| Correção | QTc médio ± desvio (ms) | Inclinação QTc × RR (ms por 100 ms de RR) |
|---|---|---|
| sem correção | 376,3 ± 2,1 | +0,61 |
| Bazett | 372,5 ± 7,2 | −17,54 |
| Fridericia | 373,7 ± 5,0 | −11,54 |
| Framingham | 373,0 ± 6,1 | −14,79 |
| Hodges | 374,2 ± 4,2 | −9,42 |

### Análise

Com o RR médio perto de 1 s, as quatro correções dão valores próximos do QT medido, como esperado: todas valem o próprio QT em RR = 1 s.

O QT dos batimentos isolados quase não muda com o RR de batimento a batimento (inclinação de +0,6 ms por 100 ms). Por isso todas as correções aumentam a dispersão em vez de diminuí-la: elas foram feitas para comparar QT em frequências cardíacas diferentes e estáveis, e o QT leva vários batimentos para se adaptar a uma mudança de RR. Num registro curto e em repouso, como este, a variação do RR vem principalmente da respiração, rápida demais para o QT acompanhar. Entre as correções, Hodges distorce menos e Bazett mais, de acordo com a literatura, que considera Bazett a que mais exagera longe de 60 bpm.

O QT do promediado (377,1 ms) é praticamente a média dos QT por batimento (376,3 ms). No trabalho em grupo, com outro método de fim da T, o promediado dava até 12 ms a mais que a média dos batimentos; o método da tangente se comporta da mesma forma nos dois casos.

**Testes de robustez.** Três testes verificaram que a medida não depende de ruídos que ficaram no sinal:

- *Suavização e rede*: a média móvel de 20 ms também zera os 50 Hz, por coincidência (20 ms é um período da rede). Para confirmar que o resultado não dependia dessa coincidência, a suavização foi trocada por 30 ms sem o filtro LMS: o QT do canal Z depois de 170 s (onde a rede é forte) saiu 3,5 ms mais curto, um erro sistemático. A busca da descida mais rápida escolhe os pontos em que a oscilação da rede se soma à inclinação, e a tangente mais íngreme cruza a linha de base mais cedo. Com o LMS, 20 e 30 ms já não interagem com a rede; a diferença que sobra (1,5 a 2 ms) é o efeito da própria suavização sobre a T.
- *Harmônicos da rede* (100 a 450 Hz, amplitude de 0,001 a 0,004): retirados do sinal, o QT não mudou. A média de 20 ms atenua todos os múltiplos de 50 Hz em 64 dB.
- *Pulso de 248 ms* (~2 ms de largura, 0,08 de pico a pico no canal Z): retirado do sinal, o QT do promediado mudou menos de 0,03 ms. Num batimento isolado, quando o pulso cai na descida da T, o QT muda até 2,8 ms; mas o pulso não tem relação com o batimento, cai cada vez num ponto e se cancela na média.

**Um canal só.** Com o canal Y sozinho, o início do QRS sai em −21,8 ms (contra −36,5 ms com os três) e o QT em 360,4 ms (contra 377,1 ms). O começo do QRS aparece antes em outras direções, e com um canal só ele não é visto. Isso vale para a cinta Polar, que tem um canal: o QT dela vai sair mais curto que o de um registro de três canais.

![Início do QRS no promediado](relatorio/figuras/qt_inicio_qrs.png)

![Método da tangente em cada canal](relatorio/figuras/qt_tangente_promediado.png)

![QT e QTc × RR anterior](relatorio/figuras/qtc_x_rr.png)

## 10. Variabilidade no tempo

### Metodologia

Os intervalos RR são calculados com os instantes precisos do passo 6 (0,25 ms) e associados ao instante do batimento que termina cada intervalo.

**Filtro de média móvel de 3 termos** (item e), na forma causal y[n] = (x[n] + x[n−1] + x[n−2]) / 3. Por ser um FIR simétrico, atrasa (N − 1)/2 = 1 batimento: a saída em n representa o batimento n − 1. O atraso é corrigido associando cada saída ao batimento central, o que equivale a uma média centrada. As duas primeiras saídas (antes de haver três valores reais) são descartadas. O ganho do filtro é |1 + 2·cos(2πf)|/3, com f em ciclos por batimento: 1 em f = 0, 1/3 em f = 1/4 (uma oscilação respiratória típica, cerca de quatro batimentos por ciclo) e 0 em f = 1/3. O filtro preserva as variações lentas e atenua as de batimento a batimento.

**Estatísticas**: média, desvio padrão e variância amostrais (divisão por N − 1) e RMS, no registro inteiro e em cada minuto, para o RR original e o filtrado.

**Seleção M ± 2σ** (item f): ficam os RR estritamente dentro da média ± 2 desvios padrão do registro inteiro, no original e, para comparação, no filtrado.

### Resultados

292 intervalos: média 1021,2 ms, desvio padrão 44,9 ms, de 730,8 a 1269,2 ms. Sem os dois intervalos da extrassístole: desvio padrão 39,0 ms, de 899,7 a 1168,3 ms.

| Janela | N | Média | DP | Variância | RMS | N filtr. | Média filtr. | DP filtr. | Variância filtr. |
|---|---|---|---|---|---|---|---|---|---|
| 0–5 min | 292 | 1021,2 | 44,9 | 2019,6 | 1022,1 | 290 | 1021,1 | 33,0 | 1088,2 |
| 0–1 min | 58 | 1026,9 | 69,6 | 4845,6 | 1029,2 | 57 | 1027,5 | 42,4 | 1801,2 |
| 1–2 min | 58 | 1030,6 | 31,3 | 981,8 | 1031,1 | 58 | 1030,0 | 23,9 | 570,3 |
| 2–3 min | 59 | 1021,4 | 32,9 | 1081,3 | 1022,0 | 59 | 1021,8 | 26,1 | 682,9 |
| 3–4 min | 59 | 1020,8 | 43,8 | 1914,1 | 1021,7 | 59 | 1020,6 | 38,3 | 1467,1 |
| 4–5 min | 58 | 1006,1 | 32,9 | 1079,3 | 1006,6 | 57 | 1005,5 | 25,2 | 633,2 |

(valores em ms e ms²)

| Série | M | σ | Faixa | Selecionados | Removidos | Média após | σ após |
|---|---|---|---|---|---|---|---|
| original | 1021,2 | 44,9 | 931,3 a 1111,0 | 282 | 10 | 1020,6 | 34,6 |
| filtrado | 1021,1 | 33,0 | 955,1 a 1087,1 | 277 | 13 | 1021,0 | 27,3 |

### Análise

As médias do filtrado coincidem com as do original (ganho 1 em frequência zero). O desvio padrão e a variância caem com o filtro, que atenua as oscilações rápidas, principalmente a arritmia sinusal respiratória. A queda é menor que a de um ruído branco (que cairia para 1/3) porque parte da variabilidade é lenta e passa pelo filtro; no minuto 3–4, uma subida lenta do RR mantém 77% da variância. O primeiro minuto tem o maior desvio do original por causa do par da extrassístole; o filtro não remove o ectópico, só o espalha pelos três valores vizinhos.

O RMS fica praticamente igual à média, porque RMS² = média² + variância e a média (~1020 ms) é muito maior que o desvio. Para esta série, o RMS não informa sobre a variabilidade.

A seleção M ± 2σ remove a extrassístole, mas é puramente estatística: remove também intervalos normais nos extremos, como os da turbulência da frequência cardíaca logo depois da extrassístole (uma resposta reflexa normal: o coração acelera e desacelera brevemente). E o próprio ectópico infla o σ e alarga a faixa. Por isso o passo 11 analisa também a série NN, que tira só os dois intervalos da extrassístole, identificada pelo tempo e pela forma.

![RR original e filtrado, efeito do atraso e resposta do filtro](relatorio/figuras/rr_filtrado.png)

![Seleção M ± 2σ](relatorio/figuras/rr_selecao.png)

## 11. Variabilidade em frequência

### Metodologia

São analisadas três séries: a **original** (292 RR), a **selecionada** pela faixa M ± 2σ (282 RR, pedida no enunciado) e a **NN** (sem os dois intervalos da extrassístole, 290 RR).

A série RR tem uma amostra por batimento, em instantes irregulares. Para a FFT, cada série é reamostrada a 4 Hz por spline cúbica, que passa pelos pontos (instante real, RR) e preenche os buracos. Como os instantes são os reais, um intervalo removido não desloca os outros no tempo. A grade é restrita ao trecho comum às três séries, sem extrapolar. 4 Hz fica bem acima do dobro da maior frequência de interesse (0,4 Hz). A média é removida e a densidade espectral é normalizada para que a área seja a variância do sinal (teorema de Parseval).

Três estimadores:

- **Periodograma**: quadrado da FFT do registro inteiro, sem janela. Melhor resolução (1/297 s ≈ 0,0034 Hz), mas cada barra é uma estimativa isolada e muito ruidosa.
- **Welch**: pedaços de 128 s com janela de Hann e 50% de sobreposição, periodogramas promediados. O ruído da estimativa cai com a raiz do número de pedaços, ao custo da resolução (1/128 s ≈ 0,0078 Hz). Os 128 s contêm cerca de cinco ciclos da menor frequência da faixa LF (0,04 Hz, ciclos de 25 s). Para a série NN, comparam-se pedaços de 32, 64 e 128 s.
- **Autorregressivo (AR)**: o sinal é modelado como ruído branco passando por um filtro só de polos; os coeficientes saem das equações de Yule-Walker (um sistema com matriz de Toeplitz montado a partir da autocorrelação, com divisão por N, que garante um modelo estável). Ordem 24, conferida pelo critério de Akaike (AIC) nas ordens 8 a 64.

Potências nas faixas clássicas: VLF (até 0,04 Hz, pouco confiável em 5 minutos), LF (0,04 a 0,15 Hz) e HF (0,15 a 0,40 Hz), e a razão LF/HF.

### Resultados

Grade de 1,12 a 298,12 s, 1189 amostras.

| Método | Série | LF (ms²) | HF (ms²) | LF/HF | Total (ms²) |
|---|---|---|---|---|---|
| Periodograma | original | 413,8 | 632,7 | 0,65 | 1822,7 |
| Periodograma | selecionada | 311,8 | 362,0 | 0,86 | 1245,3 |
| Periodograma | NN | 512,4 | 386,5 | 1,33 | 1537,8 |
| Welch 128 s | original | 403,8 | 543,9 | 0,74 | 1726,2 |
| Welch 128 s | selecionada | 316,5 | 345,7 | 0,92 | 1261,1 |
| Welch 128 s | NN | 484,3 | 368,0 | 1,32 | 1541,6 |
| AR p = 24 | original | 406,6 | 635,4 | 0,64 | 1833,0 |
| AR p = 24 | selecionada | 310,8 | 354,7 | 0,88 | 1260,9 |
| AR p = 24 | NN | 494,6 | 379,3 | 1,30 | 1552,3 |

Série NN, efeito do tamanho do pedaço do Welch:

| Método | Pedaços | Resolução (Hz) | LF | HF | LF/HF |
|---|---|---|---|---|---|
| Welch 32 s | 17 | 0,0312 | 413,4 | 378,7 | 1,09 |
| Welch 64 s | 8 | 0,0156 | 554,1 | 373,7 | 1,48 |
| Welch 128 s | 3 | 0,0078 | 484,3 | 368,0 | 1,32 |
| Periodograma | 1 | 0,0034 | 512,4 | 386,5 | 1,33 |

Menor AIC: ordem 20 na original e 24 na selecionada e na NN.

### Análise

**Os três estimadores concordam** em cada série: LF/HF de 0,64 a 0,74 na original, 0,86 a 0,92 na selecionada e 1,30 a 1,33 na NN. A escolha do estimador muda pouco; a escolha da série muda muito.

**A extrassístole infla a HF.** O par curto-longo é uma perturbação abrupta, que espalha energia por todas as frequências e eleva principalmente a HF da série original (cerca de 630 contra 385 ms² na NN). Com isso, a razão LF/HF cai para a metade. A série NN, que tira só os dois intervalos da extrassístole e mantém os instantes reais, é a que representa a variabilidade do ritmo sinusal.

**A seleção M ± 2σ tira variabilidade real.** A selecionada tem a menor potência total (1245 ms², contra 1538 na NN): além da extrassístole, a regra removeu oito intervalos normais dos extremos, onde estão os picos e vales das oscilações. Isso reduz a LF e a HF e muda a razão. A seleção atende ao enunciado, mas a série NN é a recomendada para a análise.

**O tamanho do pedaço afeta a LF.** A HF fica estável (368 a 387 ms²) com qualquer pedaço, mas a LF varia de 413 a 554 ms². Com 32 s, há pouco mais de um ciclo da menor frequência da LF por pedaço, e a resolução de 0,03 Hz provavelmente espalha parte da LF para a VLF. Os pedaços de 128 s ficam perto do periodograma e do AR, o que confirma a escolha.

**Periodograma × Welch × AR.** O periodograma tem a melhor resolução, mas é serrilhado: o intervalo de confiança de 95% de cada barra vai de 0,27 a 39 vezes o valor estimado. A demonstração com ruído branco (espectro verdadeiro plano e conhecido) mostra picos falsos aparecendo num espectro que deveria ser plano, e o Welch reduzindo esse ruído. O AR produz uma curva lisa usando o registro inteiro, mas depende da ordem: com ordem 8, o pico respiratório se alarga; com 64, surgem picos falsos. O Welch de 128 s é o estimador principal; o AR serve de verificação independente.

![Tacograma reamostrado a 4 Hz](relatorio/figuras/rr_reamostrado.png)

![Demonstração do Welch em ruído branco](relatorio/figuras/welch_ruido_branco.png)

![Welch das três séries](relatorio/figuras/rr_welch.png)

![Efeito do tamanho do pedaço (série NN)](relatorio/figuras/rr_welch_tamanhos_nn.png)

![Espectro AR](relatorio/figuras/rr_ar.png)

![Efeito da ordem do AR e AIC](relatorio/figuras/rr_ar_ordem.png)

---

## Diferenças em relação ao trabalho em grupo

Para quem conhece a versão entregue em grupo, as principais mudanças de método:

| Etapa | Trabalho em grupo | Versão atual | Por quê |
|---|---|---|---|
| Rede elétrica | não tratada | LMS com referência gerada | a rede no canal Z pode deslocar o fim da T (teste de 30 ms, passo 9) |
| Interpolação | linear | polifásica | não achata os picos do QRS |
| Detecção | passa-banda de 5 a 25 Hz no canal Y | energia das derivadas dos três canais | não depende de um canal |
| Alinhamento | pelo pico detectado | máxima correlação do QRS, a 0,25 ms | o promediado fica mais nítido |
| Rejeição | correlação ≥ 0,90 e limite de Tukey (12 rejeitados) | correlação ≥ 0,98, RMS sem a reta, máscara, prematuridade e revisão manual (2 rejeitados) | critérios que olham coisas diferentes; o usuário decide os casos de fronteira |
| Ruído residual | RMS da diferença para a média | média alternada, teoria e segmento isoelétrico | a média alternada separa ruído de variação real da forma |
| Fim da T | limiar da derivada | método da tangente | promediado e batimentos dão o mesmo QT |
| Extrassístole | só a seleção M ± 2σ | classificação por tempo e forma; série NN | a seleção estatística tira também intervalos normais |
| Interface | página web local | programa com barra de passos (PySide6) | um passo por vez, com revisão manual e sessão |
