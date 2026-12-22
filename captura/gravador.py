"""Gravação do sinal bruto em DSP/dados/capturas/ (fora do Git), num formato próprio, simples de ler.

Como funciona:
    1. Ao clicar em Gravar, os dados vão sendo escritos num arquivo PROVISÓRIO
       (dados/capturas/<nome>.parcial.csv) e guardados na memória. O provisório só serve de
       segurança: se o programa cair no meio, a gravação não se perde.
    2. Durante a gravação dá para MARCAR momentos (ex.: "comecei a respirar devagar").
    3. Ao parar, a janela de revisão mostra o registro inteiro; o usuário escolhe o trecho.
    4. salvar(inicio, fim) grava SÓ o trecho no arquivo final e apaga o provisório;
       descartar() apaga o provisório.

Arquivo final: dados/capturas/<sensor>_<AAAA-MM-DD_HHMMSS>.csv (hora do início da gravação; nunca sobrescreve).

    # sensor: Berry PPG                          <- cabeçalho: linhas começando com "#"
    # canal: ppg (unidade do sensor (0 a 100))
    # fs_nominal: 100
    # relogio_do_sensor: não
    # inicio: 2026-12-21T23:10:05                <- do registro inteiro
    # fim: 2026-12-21T23:20:05
    # descricao: repouso, sentado
    # registro_s: 600.00                         <- duração do registro inteiro
    # fs_estimada: 99.84                         <- medida no registro inteiro
    # maior_intervalo_entre_blocos_s: 0.133
    # corte_s: 12.30 a 312.80                    <- trecho salvo, em tempo do registro inteiro
    # amostras: 30050                            <- do trecho salvo
    # marca: 15.20; comecei a respirar devagar   <- tempo já relativo ao início do trecho
    # extra: spo2 (%)                            <- extras que o aparelho manda (se houver)
    # extra: pulso (bpm)
    # extra: batimento (1 = batimento detectado pelo aparelho)
    # extra: sinal (força 0 a 15)
    amostra,t_s,t_chegada_s,ppg,spo2,pulso,batimento,sinal     <- uma linha por amostra do trecho
    0,0.00000,0.01234,42,97,64,0,8
    1,0.01000,0.01234,44,,,0,8                   <- vazio = valor inválido (ex.: sem dedo)
    ...

Colunas (o trecho começa em amostra 0 e t_s = 0):
    amostra       número da amostra no trecho (0, 1, 2…)
    t_s           tempo da amostra: pelo relógio do sensor, quando ele manda (Polar);
                  senão, amostra / fs_nominal (Berry)
    t_chegada_s   quando o bloco dessa amostra chegou ao computador
                  (todas as amostras de um bloco têm o mesmo valor)
    <canal>       o valor, na unidade do sensor
    extras        uma coluna por extra (vazio = inválido)

A fs_estimada vem da reta (mínimos quadrados) do tempo de chegada × número da amostra:
num registro de minutos, ela diz se o relógio do sensor é mesmo o nominal. Um intervalo
grande entre blocos indica pacotes perdidos ou conexão engasgando.
"""

from datetime import datetime
from pathlib import Path

import numpy as np

PASTA_DADOS = Path(__file__).resolve().parent.parent / "dados" / "capturas"    # fora do Git (.gitignore)


def nome_arquivo(sensor):
    base = "".join(c if c.isalnum() else "_" for c in sensor.nome.lower()).strip("_")
    while "__" in base:
        base = base.replace("__", "_")
    return f"{base}_{datetime.now():%Y-%m-%d_%H%M%S}.csv"


def _txt(x):
    return "" if x is None else f"{x:g}"


def _linhas(amostras, t, tc, v, extras=()):
    # equivale a: for k in range(len(t)): escrever f"{amostra},{t},{chegada},{valor},{extra1},..."
    ex = list(zip(*extras)) if extras else [()] * len(t)
    return "".join(f"{n},{a:.5f},{b:.5f},{c:g}" + "".join("," + _txt(e) for e in es) + "\n"
                   for n, a, b, c, es in zip(amostras, t, tc, v, ex))


class Gravador:
    def __init__(self, sensor, descricao="", pasta=PASTA_DADOS):
        self.sensor = sensor
        self.descricao = descricao.replace("\n", " ")
        self.caminho = Path(pasta) / nome_arquivo(sensor)                   # arquivo final
        self.provisorio = self.caminho.with_suffix(".parcial.csv")
        self.caminho.parent.mkdir(parents=True, exist_ok=True)
        self.inicio = datetime.now()
        self.fim = None
        self.t, self.tc, self.v = [], [], []    # tempo da amostra, chegada do bloco, valor (registro inteiro)
        self.marcas = []                        # (t_s, texto)
        self.nomes_extras = [c.nome for c in sensor.extras]
        self.ex = {nome: [] for nome in self.nomes_extras}   # extras do registro inteiro
        self.chegadas = []                      # (amostra, t_chegada) de cada bloco, para a fs estimada
        self.t0 = None                          # chegada do 1º bloco (relógio do computador)
        self.t0_sensor = None                   # 1º instante do relógio do sensor
        self.arquivo = open(self.provisorio, "w", encoding="utf-8", newline="")
        self.arquivo.write("".join(f"# {k}: {v}\n" for k, v in self._cabecalho_fixo().items()))
        self.arquivo.write(self._colunas())

    def _colunas(self):
        extras = "".join(f"# extra: {c.nome} ({c.unidade})\n" for c in self.sensor.extras)
        return extras + ",".join(["amostra", "t_s", "t_chegada_s", self.sensor.canal.nome] + self.nomes_extras) + "\n"

    def _cabecalho_fixo(self):
        s = self.sensor
        return {"sensor": s.nome, "canal": f"{s.canal.nome} ({s.canal.unidade})", "fs_nominal": f"{s.fs_nominal:g}",
                "relogio_do_sensor": "sim" if s.tem_relogio else "não",
                "inicio": self.inicio.isoformat(timespec="seconds")}

    # ---------------------------------------------------------------- durante a gravação
    def escrever(self, bloco):
        if self.t0 is None:
            self.t0 = bloco.t_chegada
        if bloco.t_sensor is not None and self.t0_sensor is None:
            self.t0_sensor = bloco.t_sensor[0]
        chegada = bloco.t_chegada - self.t0
        n0 = len(self.t)
        self.chegadas.append((n0, chegada))
        for k, v in enumerate(bloco.valores):
            n = n0 + k
            self.t.append(bloco.t_sensor[k] - self.t0_sensor if bloco.t_sensor is not None
                          else n / self.sensor.fs_nominal)
            self.tc.append(chegada)
            self.v.append(v)
        for nome in self.nomes_extras:            # extra que o bloco não trouxe fica inválido
            self.ex[nome].extend(bloco.extras.get(nome, [None] * len(bloco.valores)) if bloco.extras
                                 else [None] * len(bloco.valores))
        self.arquivo.write(_linhas(range(n0, len(self.t)), self.t[n0:], self.tc[n0:], self.v[n0:],
                                   [self.ex[nome][n0:] for nome in self.nomes_extras]))

    def marcar(self, texto=""):
        """Marca o momento atual (tempo da última amostra recebida). Devolve o tempo."""
        t = self.t[-1] if self.t else 0.0
        self.marcas.append((t, texto.strip().replace("\n", " ").replace(";", ",")))
        self.arquivo.write(f"# marca: {t:.2f}; {self.marcas[-1][1]}\n")
        return t

    def duracao(self):
        return self.t[-1] if self.t else 0.0

    def parar(self):
        """Fecha o provisório e devolve o resumo do registro inteiro."""
        self.fim = datetime.now()
        self.arquivo.close()
        return self.resumo()

    def resumo(self):
        r = {"registro_s": f"{self.duracao():.2f}", "amostras": len(self.t)}
        if len(self.chegadas) >= 10:
            amostra, chegada = np.array(self.chegadas).T
            inclinacao = np.polyfit(amostra, chegada, 1)[0]        # segundos por amostra
            r["fs_estimada"] = f"{1 / inclinacao:.2f}"
            r["maior_intervalo_entre_blocos_s"] = f"{np.max(np.diff(chegada)):.3f}"
        return r

    # ---------------------------------------------------------------- depois de parar
    def salvar(self, t_ini=None, t_fim=None):
        """Grava só o trecho [t_ini, t_fim] (em s do registro inteiro) e apaga o provisório."""
        t = np.asarray(self.t)
        t_ini = 0.0 if t_ini is None else t_ini
        t_fim = self.duracao() if t_fim is None else t_fim
        dentro = np.flatnonzero((t >= t_ini - 1e-9) & (t <= t_fim + 1e-9))
        i0, i1 = (dentro[0], dentro[-1] + 1) if len(dentro) else (0, 0)
        ta = t[i0] if i1 > i0 else 0.0                                  # o trecho começa em t = 0
        tc0 = self.tc[i0] if i1 > i0 else 0.0
        resumo = self.resumo()
        cab = self._cabecalho_fixo()
        cab["fim"] = (self.fim or datetime.now()).isoformat(timespec="seconds")
        cab["descricao"] = self.descricao
        cab.update({k: v for k, v in resumo.items() if k != "amostras"})
        cab["corte_s"] = f"{t_ini:.2f} a {t_fim:.2f}"
        cab["amostras"] = i1 - i0
        texto = "".join(f"# {k}: {v}\n" for k, v in cab.items())
        texto += "".join(f"# marca: {tm - ta:.2f}; {txt}\n" for tm, txt in self.marcas if t_ini <= tm <= t_fim)
        texto += self._colunas()
        texto += _linhas(range(i1 - i0), t[i0:i1] - ta, np.asarray(self.tc[i0:i1]) - tc0, self.v[i0:i1],
                         [self.ex[nome][i0:i1] for nome in self.nomes_extras])
        self.caminho.write_text(texto, encoding="utf-8")
        self.provisorio.unlink(missing_ok=True)
        return self.caminho, i1 - i0

    def descartar(self):
        if not self.arquivo.closed:
            self.arquivo.close()
        self.provisorio.unlink(missing_ok=True)
