"""Executa os algoritmos nas três instâncias e guarda os resultados."""
import argparse
import csv
import math
import os
import statistics
import time
from bisect import bisect_right

from algoritmo_genetico import POPULACAO, PC, PM, TAMANHO_TORNEIO, executar_ga
from greedy_descent_random import greedy_inc
from problema import ProblemaManutencao
from simulated_annealing import calibrar_schedule, simulated_annealing

INSTANCIAS = {"pequena": (50_000, 30), "media": (150_000, 30), "grande": (300_000, 10)}
H_OTIMO = 1875
SEED_BASE = 1000
SEED_CALIB = 12345
PONTOS = 400

# Vizinhanças escolhidas para cada método.

GREEDY = {"pequena": ("first", "2opt"), "media": ("first", "2opt"), "grande": ("first", "swap")}
SA_VIZ = {"pequena": "insertion", "media": "insertion", "grande": "insertion"}


def grade(orc):
    return [round(orc * k / PONTOS) for k in range(1, PONTOS + 1)]


def amostrar(historico, xs):
    """Recupera o melhor custo registrado até cada ponto do orçamento."""
    avals = [a for a, _ in historico]
    return [historico[max(bisect_right(avals, x) - 1, 0)][1] for x in xs]


def mediana_colunas(matriz):
    return [statistics.median(col) for col in zip(*matriz)]


def salvar_csv(caminho, linhas):
    if not linhas:
        return
    campos = []
    for l in linhas:
        for c in l:
            if c not in campos:
                campos.append(c)
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, restval="")
        w.writeheader()
        w.writerows(linhas)


def main(pasta, saida, rapido, nomes):
    os.makedirs(saida, exist_ok=True)
    finais, curvas, aceitacao, params, otimos = [], [], [], [], []

    for nome in nomes:
        orc, nexec = INSTANCIAS[nome]
        caminho = os.path.join(pasta, f"manutencao_{nome}.txt")
        if not os.path.exists(caminho):
            print(f"arquivo nao encontrado: {caminho}")
            continue
        if rapido:
            nexec = 3
        xs = grade(orc)
        var_g, viz_g = GREEDY[nome]
        viz_sa = SA_VIZ[nome]

        pb0 = ProblemaManutencao(caminho, seed=SEED_CALIB)
        if nome == "pequena":
            assert pb0._custo(list(range(1, pb0.n + 1))) == 4366, "h(identidade) deveria ser 4366"
        cfg = calibrar_schedule(pb0, orc, vizinhanca=viz_sa)
        params.append({"instancia": nome, "algoritmo": "greedy", "parametros":
                       f"variante={var_g}; vizinhanca={viz_g}"})
        params.append({"instancia": nome, "algoritmo": "SA", "parametros":
                       f"vizinhanca={viz_sa}; T0={cfg['T0']:.2f}; Tf={cfg['Tf']}; alpha={cfg['alpha']:.10f}; "
                       f"p0={cfg['p0']}; delta_medio_amostrado={cfg['delta_medio']:.2f}"})
        params.append({"instancia": nome, "algoritmo": "GA", "parametros":
                       f"N={POPULACAO}; Pc={PC}; Pm={PM}; torneio={TAMANHO_TORNEIO}; OX; mutacao=swap; elitismo=1"})
        print(f"\n=== {nome}: orcamento {orc}, {nexec} execucoes ===", flush=True)
        print(f"  SA ({viz_sa}): T0={cfg['T0']:.1f} Tf={cfg['Tf']} alpha={cfg['alpha']:.8f}", flush=True)

        hist = {a: [] for a in ("greedy", "SA", "GA", "GA sem cruzamento")}
        ga_media = {a: [] for a in ("GA", "GA sem cruzamento")}
        ga_div = {a: [] for a in ("GA", "GA sem cruzamento")}
        acc = []
        uniao = set()

        for r in range(nexec):
            seed = SEED_BASE + r

            # Busca gulosa com reinicializações.
            pb = ProblemaManutencao(caminho, vizinhanca=viz_g, seed=seed)
            t0 = time.perf_counter()
            g = greedy_inc(pb, orc, var_g, guardar_otimos=(nome == "pequena"))
            tempo = time.perf_counter() - t0
            assert g["n_avaliacoes"] == orc and pb._custo(g["melhor_s"]) == g["melhor_h"]
            hist["greedy"].append(amostrar(g["historico"], xs))
            finais.append({"algoritmo": "greedy", "instancia": nome, "execucao": r, "seed": seed,
                           "melhor_h": g["melhor_h"], "avaliacoes": orc, "tempo_s": round(tempo, 4),
                           "passos_melhoria": sum(g["passos_por_restart"]),
                           "restarts": len(g["passos_por_restart"])})
            if nome == "pequena":
                uniao |= g["otimos_distintos"]
                otimos.append({"execucao": r, "seed": seed, "n_otimos_locais": len(g["otimos_locais"]),
                               "n_otimos_distintos": len(g["otimos_distintos"]),
                               "aval_ate_1875": next((a for a, h in g["historico"] if h == H_OTIMO), "")})

            # Simulated Annealing.
            pb = ProblemaManutencao(caminho, seed=seed)
            t0 = time.perf_counter()
            o = simulated_annealing(pb, orc, cfg["T0"], cfg["alpha"], vizinhanca=viz_sa)
            tempo = time.perf_counter() - t0
            assert o["avaliacoes"] == orc and pb._custo(o["melhor_s"]) == o["melhor_h"]
            hist["SA"].append(amostrar(o["curva"], xs))
            acc.append(o["aceitacao"])
            finais.append({"algoritmo": "SA", "instancia": nome, "execucao": r, "seed": seed,
                           "melhor_h": o["melhor_h"], "avaliacoes": orc, "tempo_s": round(tempo, 4)})

            # Algoritmo genético e versão sem cruzamento.
            for rotulo, pc in (("GA", PC), ("GA sem cruzamento", 0.0)):
                pb = ProblemaManutencao(caminho, seed=seed)
                ga = executar_ga(pb, orc, seed, pc=pc)
                assert ga["avaliacoes"] == orc and pb._custo(ga["melhor_solucao"]) == ga["melhor_h"]
                h = ga["historico"]
                hist[rotulo].append(amostrar([(p["avaliacoes"], p["melhor_h"]) for p in h], xs))
                ga_media[rotulo].append(amostrar([(p["avaliacoes"], p["media_populacao"]) for p in h], xs))
                ga_div[rotulo].append(amostrar([(p["avaliacoes"], p["diversidade"]) for p in h], xs))
                finais.append({"algoritmo": rotulo, "instancia": nome, "execucao": r, "seed": seed,
                               "melhor_h": ga["melhor_h"], "avaliacoes": orc,
                               "tempo_s": round(ga["tempo_s"], 4)})
            print(f"  execucao {r + 1}/{nexec}: " + " | ".join(
                f"{f['algoritmo']} {f['melhor_h']}" for f in finais[-4:]), flush=True)

        if nome == "pequena":
            otimos.append({"execucao": "uniao", "n_otimos_locais": sum(o["n_otimos_locais"] for o in otimos),
                           "n_otimos_distintos": len(uniao)})
        for alg, matriz in hist.items():
            med = mediana_colunas(matriz)
            extra = {}
            if alg in ga_media:
                extra = {"mediana_media_populacao": mediana_colunas(ga_media[alg]),
                         "mediana_diversidade": mediana_colunas(ga_div[alg])}
            for k, x in enumerate(xs):
                linha = {"algoritmo": alg, "instancia": nome, "avaliacoes": x, "mediana_melhor_h": med[k]}
                for c, v in extra.items():
                    linha[c] = v[k]
                curvas.append(linha)

        for k in range(len(acc[0])):               # media por janela entre as execucoes
            trocas = [a[k][2] for a in acc if not math.isnan(a[k][2])]
            aceitacao.append({"instancia": nome, "avaliacoes": acc[0][k][0],
                              "T_medio": statistics.mean(a[k][1] for a in acc),
                              "taxa_aceitacao_piora": statistics.mean(trocas) if trocas else "",
                              "taxa_aceitacao_geral": statistics.mean(a[k][3] for a in acc)})

        # Salva os dados ao terminar cada instância.
        salvar_csv(os.path.join(saida, "finais.csv"), finais)
        salvar_csv(os.path.join(saida, "curvas.csv"), curvas)
        salvar_csv(os.path.join(saida, "sa_aceitacao.csv"), aceitacao)
        salvar_csv(os.path.join(saida, "parametros.csv"), params)
        salvar_csv(os.path.join(saida, "otimos_pequena.csv"), otimos)

    print(f"\nResultados salvos em {saida}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pasta", nargs="?", default=".")
    ap.add_argument("--saida", default="resultados")
    ap.add_argument("--rapido", action="store_true", help="3 execucoes por combinacao")
    ap.add_argument("--instancias", nargs="+", default=list(INSTANCIAS), choices=list(INSTANCIAS))
    a = ap.parse_args()
    main(a.pasta, a.saida, a.rapido, a.instancias)
