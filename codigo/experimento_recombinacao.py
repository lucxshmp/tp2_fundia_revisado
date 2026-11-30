"""Compara o cruzamento OX com a mutação e com sequências aleatórias."""
import csv
import os
import random
import statistics
import sys

from scipy.stats import mannwhitneyu

from algoritmo_genetico import ox, mutacao_swap
from incremental import h_inc
from problema import ProblemaManutencao


def otimo_local(pb, tipo="2opt"):
    s = pb.solucao_aleatoria()
    cache = pb.criar_cache(s)
    h = pb.custo_do_cache(cache)
    melhorou = True
    while melhorou:
        melhorou = False
        for i, j in pb._movimentos(tipo):
            h2 = h_inc(pb, s, cache, tipo, i, j)
            if h2 < h:
                s = pb.aplicar(s, tipo, i, j)
                cache = pb.atualizar_cache(s, cache, pb.posicao_inicial(tipo, i, j))
                h = h2
                melhorou = True
                break
    return s, h


def main(pasta="dados/instancias", K=60, M=3000, instancias=("pequena", "media", "grande"), saida="resultados/resultados_recombinacao.csv"):
    linhas = []
    for nome in instancias:
        caminho = os.path.join(pasta, f"manutencao_{nome}.txt")
        k = K if nome != "grande" else max(10, K // 5)
        pb = ProblemaManutencao(caminho, seed=777)
        rng = random.Random(777)
        otimos = [otimo_local(pb) for _ in range(k)]
        c = pb._custo
        razoes = {"OX": [], "swap (mutacao)": [], "aleatoria": []}
        melhor_pai = {m: 0 for m in razoes}
        pior_pai = {m: 0 for m in razoes}
        total = {m: 0 for m in razoes}
        for _ in range(M):
            (a, ha), (b, hb) = rng.sample(otimos, 2)
            ref_min, ref_max = min(ha, hb), max(ha, hb)
            filhos = {"OX": list(ox(a, b, rng)),
                      "swap (mutacao)": [mutacao_swap(a, rng), mutacao_swap(b, rng)],
                      "aleatoria": [pb.solucao_aleatoria(), pb.solucao_aleatoria()]}
            for m, fs in filhos.items():
                for f in fs:
                    hf = c(f)
                    razoes[m].append(hf / ref_min if ref_min else float("inf"))
                    melhor_pai[m] += hf < ref_min
                    pior_pai[m] += hf < ref_max
                    total[m] += 1
        p = mannwhitneyu(razoes["OX"], razoes["swap (mutacao)"], alternative="two-sided").pvalue
        for m in razoes:
            linhas.append({"instancia": nome, "operador": m, "otimos_locais": k, "filhos": total[m],
                           "h_medio_otimos_locais": round(statistics.mean(h for _, h in otimos), 1),
                           "frac_melhor_que_melhor_pai": round(melhor_pai[m] / total[m], 4),
                           "frac_melhor_que_pior_pai": round(pior_pai[m] / total[m], 4),
                           "razao_mediana_filho_melhor_pai": round(statistics.median(razoes[m]), 3),
                           "p_OX_vs_swap": round(float(p), 6) if m == "OX" else ""})
            print(linhas[-1], flush=True)
    pasta_saida = os.path.dirname(saida)
    if pasta_saida:
        os.makedirs(pasta_saida, exist_ok=True)
    with open(saida, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


if __name__ == "__main__":
    a = sys.argv[1:]
    inst = tuple(a[3].split(",")) if len(a) > 3 else ("pequena", "media", "grande")
    out = a[4] if len(a) > 4 else "resultados/resultados_recombinacao.csv"
    main(a[0] if a else ".", int(a[1]) if len(a) > 1 else 60, int(a[2]) if len(a) > 2 else 3000, inst, out)
