"""Exercício 5: análise do ECG (ECG_XYZ.txt, 3 canais; ou só os escolhidos em CANAIS), itens a a g.

Roda os itens em ordem. Cada item grava as suas figuras (e tabelas, quando houver)
na própria pasta e imprime um resumo dos resultados.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# O dsp_utils.py fica na raiz do repositório (compartilhado com os outros exercícios):
# põe a pasta de cima no caminho de busca do Python antes de importar os itens.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from item_a import utils as utils_a  # noqa: E402  (imports depois do ajuste do caminho)
from item_b import utils as utils_b
from item_c import utils as utils_c
from item_d import utils as utils_d
from item_e import utils as utils_e
from item_f import utils as utils_f
from item_g import utils as utils_g

# ===================== Parâmetros =====================
# (fixos por enquanto; na interface, viram entradas do usuário)
REDE_FREQUENCIA = "auto"   # "auto" (usa o diagnóstico), 50, 60 ou None (sem filtro)
REDE_LIMIAR_DB = 3.0       # altura mínima do pico de rede para filtrar no modo "auto" (dB)
LMS_TAU = 1.0              # constante de tempo da adaptação do LMS (s): mu = 1 / (tau·fs)
MASCARA_FOLGA = 0.050      # folga em volta das amostras saturadas (s)
CANAIS = ["X", "Y", "Z"]   # canais analisados: os 3 do Frank, ou só um (ex.: ["Y"]; a cinta tem 1)

pasta = Path(__file__).parent
for item in "abcdefg":
    (pasta / f"item_{item}").mkdir(exist_ok=True)
dir_a, dir_b, dir_c, dir_d, dir_e, dir_f, dir_g = (pasta / f"item_{i}" for i in "abcdefg")

# ===================== Item a: leitura e interpolação para 4000 amostras/s =====================
t, canais, fs, t_arquivo = utils_a.carregar_ecg(pasta / "ECG_XYZ.txt")
canais = {nome: canais[nome] for nome in CANAIS}       # daqui em diante, só os escolhidos
# O vetor magnitude só tem sentido com as 3 derivações ortogonais (é o tamanho do vetor
# elétrico do coração no espaço); com outra escolha de canais, essa etapa é pulada.
tem_xyz = set(canais) == {"X", "Y", "Z"}
print(f"{len(t)} amostras | fs = {fs:.0f} Hz | duração = {len(t) / fs:.1f} s ({len(t) / fs / 60:.1f} min)")

# Antes de processar: olhar os dados carregados e o espectro, para decidir se é preciso filtrar
qualidade = utils_a.verificar_qualidade(t_arquivo, canais, fs)
sqi = utils_a.calcular_indices_qualidade(canais, fs)                                    # índices de qualidade
# Máscara: amostras saturadas + uma folga (o sinal não é alterado; usada mais adiante).
# A figura no tempo vem primeiro e mostra o sinal carregado, como a de frequência logo abaixo.
mascara = utils_a.criar_mascara(qualidade, len(t), fs, MASCARA_FOLGA)
print("Máscara (não confiável): " + " | ".join(f"{n} {m.sum() / fs:.2f} s" for n, m in mascara.items()))
utils_a.plotar_qualidade(t, canais, qualidade, sqi, fs, dir_a / "ecg_qualidade.png", mascara)  # testes no tempo
utils_a.plotar_espectro(canais, fs, qualidade, dir_a / "ecg_espectro.png")             # testes em frequência

# ---- Filtro da rede elétrica: cancelador adaptativo LMS (Módulo G) ----
# Por que não um notch: o QRS também tem energia em 50 Hz. O notch tira essa parte
# do QRS e deixa uma oscilação de 50 Hz de ~±1 s presa a cada batimento, que a
# promediação não remove. O LMS com referência gerada (cosseno e seno da rede), sem
# aprender durante o QRS, remove a rede sem deformar o batimento.
f_rede, motivo = utils_a.escolher_frequencia_rede(qualidade, canais, fs, REDE_FREQUENCIA, REDE_LIMIAR_DB)
print(f"Filtro da rede: {motivo}")
if f_rede is not None:
    # O LMS precisa saber onde estão os QRS: detecção no sinal bruto (a média móvel de
    # 40 ms da detecção já atenua a rede, então as marcas não dependem do filtro).
    _, _, s_det_bruto, _ = utils_b.calcular_sinal_deteccao(canais, fs)
    marcas_brutas, _ = utils_b.detectar_batimentos(s_det_bruto, fs)
    congelar = utils_a.mascara_qrs(marcas_brutas, len(t), fs)
    canais_brutos = canais
    canais, amp_rede = utils_a.filtrar_rede_lms(canais_brutos, f_rede, fs, LMS_TAU, congelar)
    print(f"   LMS: tau = {LMS_TAU} s (mu = 1/{LMS_TAU * fs:.0f}) | sem aprender em "
          f"{congelar.mean() * 100:.0f}% das amostras (QRS) | amplitude da rede antes -> depois: " +
          " / ".join(f"{n} {utils_a._amplitude_rede(canais_brutos[n], fs, f_rede):.3f} -> "
                     f"{utils_a._amplitude_rede(canais[n], fs, f_rede):.3f}" for n in canais))
    utils_a.plotar_lms(t, canais_brutos, canais, amp_rede, congelar, f_rede, fs, dir_a / "rede_lms.png")
    # As mesmas verificações em frequência, agora no sinal sem a rede
    qualidade_limpo = utils_a.verificar_qualidade(t_arquivo, canais, fs)
    utils_a.plotar_espectro(canais, fs, qualidade_limpo, dir_a / "ecg_espectro_sem_rede.png",
                            titulo="Espectro de amplitude depois do filtro da rede (LMS)")
    print("   rede depois do filtro: " + " / ".join(
        f"{n} {r['rede_db'][round(f_rede / 10) * 10]:.1f}" for n, r in qualidade_limpo["canais"].items())
        + " dB acima da vizinhança")

# (daqui em diante, "canais" é o sinal sem a rede, e é ele que as figuras mostram)

L = 4                                     # fator de interpolação
fs_novo = fs * L
canais_4k = utils_a.interpolar_polifasica(canais, L)
t_4k = np.arange(len(next(iter(canais_4k.values())))) / fs_novo
print(f"Interpolado: {len(t_4k)} amostras | fs = {fs_novo:.0f} Hz")

utils_a.plotar_janela(t, canais, fs, t_4k, canais_4k, fs_novo, 180, 190,
                      dir_a / "ecg_xyz_3m00_3m10.png", tam_orig=2, tam_novo=1)
utils_a.plotar_janela(t, canais, fs, t_4k, canais_4k, fs_novo, 180.45, 180.55,
                      dir_a / "ecg_xyz_zoom.png", tam_orig=5, tam_novo=3)       # zoom de 100 ms

# ===================== Item b: detectar, enquadrar, alinhar, promediar =====================
# ---- Passo 1: detecção (no sinal original de 1000 Hz) ----
derivadas, s_bruto, s_det, n_media = utils_b.calcular_sinal_deteccao(canais, fs)
picos, limiar = utils_b.detectar_batimentos(s_det, fs)
RR = np.diff(picos) / fs
print(f"\nBatimentos detectados: {len(picos)}")
print(f"Frequência cardíaca média: {60 / np.mean(RR):.1f} bpm | "
      f"RR de {RR.min() * 1000:.0f} a {RR.max() * 1000:.0f} ms")
utils_b.plotar_deteccao_etapas(t, canais, derivadas, s_bruto, s_det, n_media, limiar, picos,
                               180, 190, dir_b / "deteccao_etapas.png")

# ---- Passo 2: enquadramento (no sinal de 4000 Hz) ----
antes, depois = 0.250, 0.450              # s antes e depois da marca
n_antes = int(antes * fs_novo)            # 1000 amostras
n_depois = int(depois * fs_novo)          # 1800 amostras
n_janela = n_antes + n_depois
marcas_4k, quadros, n_descartados = utils_b.enquadrar(canais_4k, picos * L, n_antes, n_depois)
t_quadro = (np.arange(n_janela) - n_antes) / fs_novo * 1000   # eixo do recorte (ms), zero na marca
print(f"\nEnquadramento: janela de -{antes * 1000:.0f} a +{depois * 1000:.0f} ms "
      f"({n_janela} amostras a {fs_novo:.0f} Hz)")
print(f"Batimentos enquadrados: {len(marcas_4k)} | descartados nas bordas: {n_descartados}")
print(f"Matriz de cada canal: {len(marcas_4k)} batimentos x {n_janela} amostras")
utils_b.plotar_enquadramento(t, canais, t_4k, marcas_4k, antes, depois, 180, 190,
                             dir_b / "enquadramento_janelas.png")

# ---- Passo 3: alinhamento fino por correlação ----
qrs_ini = int(-0.050 * fs_novo)           # -200 amostras
qrs_fim = int(0.070 * fs_novo)            # +280 amostras
desloc_max = int(0.010 * fs_novo)         # 40 amostras = 10 ms
alinhamento = utils_b.alinhar(canais_4k, quadros, marcas_4k, n_antes, n_depois,
                              qrs_ini, qrs_fim, desloc_max)
desloc_melhor = alinhamento["desloc_melhor"]
rho_melhor = alinhamento["rho_melhor"]
marcas_alinhadas = alinhamento["marcas_alinhadas"]
quadros_alinhados = alinhamento["quadros_alinhados"]
print(f"\nAlinhamento: deslocamentos de {desloc_melhor.min() / fs_novo * 1000:+.2f} a "
      f"{desloc_melhor.max() / fs_novo * 1000:+.2f} ms | "
      f"mediana {np.median(desloc_melhor) / fs_novo * 1000:+.2f} ms")
print(f"Correlação com o modelo: mediana {np.median(rho_melhor):.4f} | mínima {rho_melhor.min():.4f}")
utils_b.plotar_alinhamento(quadros, quadros_alinhados, t_quadro, dir_b / "alinhamento_antes_depois.png")
utils_b.plotar_alinhamento(quadros, quadros_alinhados, t_quadro, dir_b / "alinhamento_zoom_qrs.png",
                           zoom=(-60, 80))
utils_b.plotar_alinhamento_exemplo(canais_4k, marcas_4k, t_4k, alinhamento, qrs_ini, qrs_fim,
                                   desloc_max, fs_novo, dir_b / "alinhamento_exemplo.png")

# ---- Passo 4: rejeição ----
limiar_rho, fator_rms = 0.98, 2.5
# Instantes, RR e classificação dos batimentos (funções do item c): a rejeição precisa
# saber quais batimentos são prematuros (extrassístoles), e isso depende do RR.
# Marca alinhada (0,25 ms) em todo batimento cuja FORMA passou (correlação): o alinhamento
# só depende da forma do QRS. Um batimento rejeitado por ruído ou máscara continua com a
# marca alinhada; só os de forma diferente (extrassístole) ficam com a marca da detecção.
forma_ok = rho_melhor >= limiar_rho
t_bat, marcas_det_4k = utils_c.calcular_instantes(picos, fs, L, marcas_4k, marcas_alinhadas,
                                                  forma_ok, fs_novo)
RR_ms, t_RR = utils_c.calcular_intervalos_rr(t_bat)
ectopicos, envolve_ext, tipo_bat = utils_c.identificar_ectopicos(t_bat, rho_melhor, limiar_rho,
                                                                marcas_4k, marcas_det_4k)
prematuros = utils_c.por_enquadrado(ectopicos, marcas_4k, marcas_det_4k)
t_bat_enq = t_4k[marcas_4k]               # instante de cada batimento enquadrado (s)
t_bat_alin = t_4k[marcas_alinhadas]       # instante depois do alinhamento (janela de cada batimento)
mascarados, ms_mascarados = utils_b.batimentos_mascarados(mascara, t_bat_alin, antes, depois, fs)
# Decisões manuais (feitas na interface): têm a palavra final sobre os critérios automáticos
decisoes_manuais = utils_b.ler_decisoes_manuais(dir_b / "decisoes_manuais.csv")
rejeicao = utils_b.rejeitar(quadros_alinhados, rho_melhor, limiar_rho, fator_rms, mascarados,
                            t_bat_alin, decisoes_manuais, prematuros=prematuros)
aceitos = rejeicao["aceitos"]
rms_dif = rejeicao["rms_dif"]
mediana_alinhada = rejeicao["mediana_alinhada"]
n_aceitos = int(np.sum(aceitos))
n_rejeitados = len(aceitos) - n_aceitos
print(f"\nRejeição: correlação >= {limiar_rho}, RMS da diferença sem a reta <= {rejeicao['limiar_rms']:.3f} "
      f"({fator_rms} x {np.median(rms_dif):.3f}), nenhuma amostra mascarada na janela e não prematuro"
      f" | decisões manuais: {len(rejeicao['manuais'])}")
print(f"Batimentos aceitos: {n_aceitos} | rejeitados: {n_rejeitados} (do pior para o menos grave)")
for i in rejeicao["ordem"]:
    print(f"   rejeitado: {t_bat_enq[i]:6.1f} s | correlação = {rho_melhor[i]:.4f} | RMS = {rms_dif[i]:.3f}"
          f" | máscara = {ms_mascarados[i]:.0f} ms | motivos: {rejeicao['motivos'][i]}")
for i in rejeicao["perto"]:
    print(f"   aceito perto do limite: {t_bat_enq[i]:6.1f} s | correlação = {rho_melhor[i]:.4f}"
          f" | RMS = {rms_dif[i]:.3f}")
REJEITADO_MOSTRADO = 1                    # qual linha da tabela a tela mostra (1 = o pior); na interface, um seletor
utils_b.plotar_rejeicao(quadros_alinhados, rejeicao, rho_melhor, limiar_rho, ms_mascarados, t_bat_alin,
                        t_quadro, mascara, fs, dir_b / "rejeicao.png", posicao=REJEITADO_MOSTRADO)

# ---- Passo 5: promediação ----
promediado = utils_b.promediar(quadros_alinhados, aceitos)
vm_sem_filtro = utils_b.calcular_vetor_magnitude(promediado) if tem_xyz else None
print(f"\nPromediação: {n_aceitos} batimentos incluídos | {n_rejeitados} rejeitados")
for nome in promediado:
    dif = np.max(np.abs(promediado[nome] - mediana_alinhada[nome]))
    print(f"   canal {nome}: maior diferença entre média e mediana = {dif:.3f}")
utils_b.plotar_marca_x_picos(promediado, vm_sem_filtro, t_quadro, fs_novo, L, dir_b / "marca_x_picos.png")
utils_b.plotar_promediado(quadros_alinhados, mediana_alinhada, promediado, aceitos, t_quadro,
                          dir_b / "promediado.png")
pd.DataFrame({"Tempo_ms": t_quadro, **promediado}).to_csv(dir_b / "promediado.csv", index=False)

# ---- Passo 6: ruído residual ----
ruido = utils_b.estimar_ruido(quadros_alinhados, aceitos, promediado, t_quadro)
print(f"\nRuído residual (N = {n_aceitos} batimentos):")
print("canal | 1 batimento | teoria (/raiz N) | média +/- | segmento isoelétrico")
for nome, r in ruido.items():
    print(f"  {nome}   |   {r['um_batimento']:.4f}    |      {r['teoria']:.5f}     |  {r['valor']:.5f} |"
          f"      {r['isoeletrico']:.5f}")
utils_b.plotar_ruido(promediado, ruido, t_quadro, dir_b / "ruido_residual.png")

# ---- Passo 7: passa-altas e vetor magnitude ----
# (o corte de 80 Hz coincide com a borda de ~80 Hz do aparelho: resultado só informativo)
cortes = [25, 40, 80]
if tem_xyz:
    filtrados, vm, ruido_vm = utils_b.calcular_vetores_magnitude(promediado, ruido, cortes, fs_novo)
    print("\nVetor magnitude (filtro passa-altas Butterworth de 4ª ordem, nos dois sentidos):")
    for fc in cortes:
        print(f"   {fc:2d} Hz: pico do VM = {vm[fc].max():.3f} | ruído residual no VM = {ruido_vm[fc]:.5f}")
    utils_b.plotar_vetor_magnitude(vm_sem_filtro, vm, ruido_vm, t_quadro, dir_b / "vetor_magnitude.png")
else:
    print(f"\nVetor magnitude: pulado (precisa dos canais X, Y e Z; escolhidos: {', '.join(canais)})")

# ===================== Item c: intervalos RR =====================
# (instantes, intervalos e classificação dos batimentos: calculados no item b, antes da
#  rejeição, porque a rejeição usa a prematuridade)
print(f"Batimentos ectópicos (prematuros): {np.sum(ectopicos)}")
for k in np.where(tipo_bat != "normal")[0]:
    print(f"   {t_bat[k]:6.1f} s: {tipo_bat[k]}"
          + (" (sai da série NN)" if ectopicos[k] else " (fica na série NN)"))
print(f"\nIntervalos RR: {len(RR_ms)} intervalos de {len(t_bat)} batimentos")
print(f"   média = {np.mean(RR_ms):.1f} ms | desvio padrão = {np.std(RR_ms):.1f} ms | "
      f"mín = {RR_ms.min():.1f} ms | máx = {RR_ms.max():.1f} ms")
normais = RR_ms[~envolve_ext]
print(f"   sem os 2 intervalos da extrassístole: média = {np.mean(normais):.1f} ms | "
      f"desvio padrão = {np.std(normais):.1f} ms | mín = {normais.min():.1f} | máx = {normais.max():.1f} ms")
pd.DataFrame({"Tempo_s": t_RR, "RR_ms": RR_ms, "EnvolveEctopico": envolve_ext}).to_csv(
    dir_c / "intervalos_rr.csv", index=False)
utils_c.plotar_rr(t_RR, RR_ms, envolve_ext, dir_c / "RR_tempo.png", t_bat, tipo_bat)

# ===================== Item d: QRS, QT e QTc =====================
# ---- Passo 1: início do QRS no promediado ----
k_ini, e_prom, limiar_ini = utils_d.inicio_qrs(promediado, n_antes, fs_novo, L)
t_ini_qrs = t_quadro[k_ini]
print(f"\nInício do QRS no promediado: {t_ini_qrs:.2f} ms em relação à marca")
utils_d.plotar_inicio_qrs(promediado, e_prom, limiar_ini, k_ini, t_quadro, dir_d / "qt_inicio_qrs.png")

# ---- Passo 2: fim da T pela tangente no promediado ----
seg_pr = (t_quadro >= t_ini_qrs - 40) & (t_quadro <= t_ini_qrs - 10)   # segmento PR (linha de base)
pontos_t = {nome: utils_d.fim_onda_t(promediado[nome], t_quadro, seg_pr, fs_novo) for nome in promediado}
fim_t_prom = {nome: p["t_fim"] for nome, p in pontos_t.items()}
print("\nFim da onda T no promediado (método da tangente):")
for nome, p in pontos_t.items():
    print(f"   canal {nome}: pico da T em {t_quadro[p['k_pico']]:.1f} ms | fim da T em {p['t_fim']:.1f} ms | "
          f"QT = {p['t_fim'] - t_ini_qrs:.1f} ms")
qt_prom = max(fim_t_prom.values()) - t_ini_qrs
print(f"   QT global (maior entre os canais) = {qt_prom:.1f} ms")
utils_d.plotar_tangente(promediado, pontos_t, t_quadro, seg_pr, t_ini_qrs, dir_d / "qt_tangente_promediado.png")

# ---- Passo 3: QRS, QT e QTc do promediado ----
t_fim_qrs = t_quadro[utils_d.fim_qrs(promediado, n_antes, fs_novo, L)]
qrs_prom = t_fim_qrs - t_ini_qrs
RR_medio = np.mean(RR_ms[~envolve_ext])   # RR dos batimentos normais (ms)
RR_s = RR_medio / 1000
print(f"\nBatimento promediado ({n_aceitos} batimentos):")
print(f"   início do QRS = {t_ini_qrs:.2f} ms | fim do QRS = {t_fim_qrs:.2f} ms | "
      f"duração do QRS = {qrs_prom:.1f} ms")
print(f"   RR médio = {RR_medio:.1f} ms ({60 / RR_s:.1f} bpm)")
print("   QT e QTc (ms):")
print("   canal  |   QT   | Bazett | Fridericia | Framingham | Hodges")
linhas_qt = []
for nome in list(promediado) + ["global"]:
    qt = (fim_t_prom[nome] - t_ini_qrs) if nome != "global" else qt_prom
    c = utils_d.calcular_qtc(qt, RR_s)
    linhas_qt.append({"Canal": nome, "QT_ms": qt, **{f"QTc_{k}_ms": v for k, v in c.items()}})
    print(f"   {nome:6s} | {qt:6.1f} | {c['Bazett']:6.1f} | {c['Fridericia']:10.1f} | "
          f"{c['Framingham']:10.1f} | {c['Hodges']:6.1f}")
pd.DataFrame(linhas_qt).to_csv(dir_d / "qt_promediado.csv", index=False)
utils_d.plotar_resumo_promediado(promediado, fim_t_prom, t_quadro, t_ini_qrs, t_fim_qrs, qt_prom,
                                 utils_d.calcular_qtc(qt_prom, RR_s)["Bazett"],
                                 dir_d / "qt_promediado_resumo.png")

# ---- Passo 4: QT e QTc de cada batimento ----
medidas = utils_d.medir_qt_batimentos(quadros_alinhados, aceitos, marcas_4k, marcas_det_4k, t_bat, RR_ms,
                                      envolve_ext, t_quadro, seg_pr, fs_novo, t_ini_qrs)
qt_global, rr_ant = medidas["qt_global"], medidas["rr_ant"]
ok = ~np.isnan(rr_ant)
qtc_bat = utils_d.calcular_qtc(qt_global[ok], rr_ant[ok] / 1000)
print(f"\nQT de cada batimento ({len(qt_global)} batimentos; {np.sum(ok)} com RR anterior válido):")
for nome, qt in medidas["qt_bat"].items():
    print(f"   canal {nome}: QT = {np.mean(qt):.1f} ± {np.std(qt):.1f} ms (de {qt.min():.1f} a {qt.max():.1f})")
print(f"   global : QT = {np.mean(qt_global):.1f} ± {np.std(qt_global):.1f} ms")
print("\n   correção   |  QTc médio ± desvio  | inclinação QTc x RR (ms por 100 ms de RR)")
print(f"   (sem)      | {np.mean(qt_global[ok]):6.1f} ± {np.std(qt_global[ok]):4.1f} ms     | "
      f"{utils_d.calcular_inclinacao(rr_ant[ok], qt_global[ok]):+.2f}")
for nome_f, serie in qtc_bat.items():
    print(f"   {nome_f:10s} | {np.mean(serie):6.1f} ± {np.std(serie):4.1f} ms     | "
          f"{utils_d.calcular_inclinacao(rr_ant[ok], serie):+.2f}")
pd.DataFrame({"Tempo_s": medidas["t_qt"], **{f"QT_{n}_ms": q for n, q in medidas["qt_bat"].items()},
              "QT_global_ms": qt_global, "RR_anterior_ms": rr_ant}).to_csv(
    dir_d / "qt_por_batimento.csv", index=False)
utils_d.plotar_qt_tempo(medidas, dir_d / "qt_batimentos_tempo.png")
utils_d.plotar_qtc_x_rr(rr_ant[ok], [("QT sem correção", qt_global[ok])] +
                        [(f"QTc {n}", s) for n, s in qtc_bat.items()], dir_d / "qtc_x_rr.png")

# ===================== Item e: estatísticas do RR original e filtrado (MA-3) =====================
rr_filtrado, t_rr_filtrado, t_rr_filtrado_sem_corr = utils_e.filtrar_media_movel(RR_ms, t_RR, 3)
estatisticas_rr = utils_e.calcular_estatisticas_por_janela(
    {"original": (t_RR, RR_ms), "filtrado": (t_rr_filtrado, rr_filtrado)})
estatisticas_rr.to_csv(dir_e / "estatisticas_rr.csv", index=False)
print(f"\nFiltro MA-3: {len(RR_ms)} RR originais -> {len(rr_filtrado)} filtrados "
      f"(2 transitórios descartados), atraso = 1 batimento")
print(estatisticas_rr.round(1).to_string(index=False))
utils_e.plotar_rr_filtrado(t_RR, RR_ms, rr_filtrado, t_rr_filtrado, t_rr_filtrado_sem_corr, 3,
                           dir_e / "rr_filtrado.png")

# ===================== Item f: seleção na faixa M ± 2σ =====================
series_f = {"original": (t_RR, RR_ms), "filtrado": (t_rr_filtrado, rr_filtrado)}
resumo_selecao, mascaras_selecao = utils_f.resumir_selecao(series_f, 2)
resumo_selecao.to_csv(dir_f / "resumo_selecao_rr.csv", index=False)
print("\nSeleção M ± 2σ:")
print(resumo_selecao.round(1).to_string(index=False))
utils_f.plotar_selecao(series_f, mascaras_selecao, resumo_selecao, 2, dir_f / "rr_selecao.png")

# ===================== Item g: espectro do RR original, selecionado e NN =====================
fs_rr = 4.0                               # Hz
duracao_pedaco_welch = 128                # s (~2 min: mínimo prático para LF)
ordem_ar = 24                             # menor AIC (ver figura da ordem)
ordens_testadas = [8, 12, 16, 20, 24, 32, 48, 64]
sel = mascaras_selecao["original"]
series_g = {"original": (t_RR, RR_ms),
            "selecionado": (t_RR[sel], RR_ms[sel]),
            "NN": (t_RR[~envolve_ext], RR_ms[~envolve_ext])}   # só a extrassístole removida
t_unif, rr_unif = utils_g.reamostrar_series(series_g, fs_rr)
print(f"\nReamostragem a {fs_rr:.0f} Hz: {t_unif[0]:.2f} a {t_unif[-1]:.2f} s -> {len(t_unif)} amostras")
utils_g.plotar_reamostragem(t_unif, rr_unif, series_g, (t_RR[~sel], RR_ms[~sel]), dir_g / "rr_reamostrado.png")

espectro_per = {n: utils_g.calcular_periodograma(x, fs_rr) for n, x in rr_unif.items()}
espectro_welch = {}
for n, x in rr_unif.items():
    f, psd, _ = utils_g.calcular_welch(x, fs_rr, duracao_pedaco_welch)
    espectro_welch[n] = (f, psd)
f_ar = np.linspace(0, fs_rr / 2, 2001)
espectro_ar = {}
for n, x in rr_unif.items():
    a, s2 = utils_g.estimar_ar_yule_walker(x, ordem_ar)
    espectro_ar[n] = (f_ar, utils_g.calcular_psd_ar(a, s2, fs_rr, f_ar))

linhas = []
for metodo, espectros in [("Periodograma", espectro_per), (f"Welch {duracao_pedaco_welch} s", espectro_welch),
                          (f"AR p={ordem_ar}", espectro_ar)]:
    for n, (f, psd) in espectros.items():
        linhas.append({"Metodo": metodo, "Serie": n, **utils_g.calcular_potencias_faixas(f, psd),
                       "VarianciaSinal_ms2": np.var(rr_unif[n])})
potencias = pd.DataFrame(linhas)
potencias.to_csv(dir_g / "potencias_espectrais.csv", index=False)
print("\nPotências por faixa (ms²):")
print(potencias[["Metodo", "Serie", "LF", "HF", "LF/HF", "Total", "VarianciaSinal_ms2"]].round(2)
      .to_string(index=False))

welch_tamanhos = {d: utils_g.calcular_welch(rr_unif["NN"], fs_rr, d) for d in (32, 64, 128)}
tabela_tamanhos = pd.DataFrame(
    [{"Metodo": f"Welch {d} s", "Pedacos": K, "Resolucao_Hz": f[1], **utils_g.calcular_potencias_faixas(f, psd)}
     for d, (f, psd, K) in welch_tamanhos.items()] +
    [{"Metodo": "Periodograma", "Pedacos": 1, "Resolucao_Hz": espectro_per["NN"][0][1],
      **utils_g.calcular_potencias_faixas(*espectro_per["NN"])}])
tabela_tamanhos.to_csv(dir_g / "welch_tamanho_pedaco_nn.csv", index=False)
print("\nNN: efeito do tamanho do pedaço do Welch")
print(tabela_tamanhos[["Metodo", "Pedacos", "Resolucao_Hz", "LF", "HF", "LF/HF"]].round(4).to_string(index=False))

aic = {n: utils_g.calcular_aic(x, ordens_testadas) for n, x in rr_unif.items()}
for n, valores in aic.items():
    print(f"   menor AIC {n}: p = {ordens_testadas[int(np.argmin(valores))]}")

utils_g.plotar_espectros(espectro_per, "Periodograma do RR reamostrado (escala linear)",
                         dir_g / "rr_periodograma.png")
utils_g.plotar_demonstracao_ruido_branco(len(t_unif), fs_rr, 64, dir_g / "welch_ruido_branco.png")
utils_g.plotar_espectros(espectro_welch, f"Welch: pedaços de {duracao_pedaco_welch} s, Hann, 50% de sobreposição",
                         dir_g / "rr_welch.png", espectros_fundo={"NN": espectro_per["NN"]})
utils_g.plotar_tamanhos_pedaco(espectro_per["NN"], welch_tamanhos, dir_g / "rr_welch_tamanhos_nn.png")
utils_g.plotar_espectros(espectro_ar, f"Espectro AR (Yule-Walker, p = {ordem_ar}); linhas finas: Welch",
                         dir_g / "rr_ar.png", espectros_fundo=espectro_welch)
utils_g.plotar_ordem_ar(rr_unif["NN"], fs_rr, [8, 16, ordem_ar, 64], espectro_per["NN"], ordens_testadas,
                        aic, dir_g / "rr_ar_ordem.png")

plt.show()
