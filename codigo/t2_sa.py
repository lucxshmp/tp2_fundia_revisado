"""Compara as três vizinhanças usadas pelo Simulated Annealing."""
import argparse
import csv
import os
import statistics
import sys
from itertools import combinations

from problema import ProblemaManutencao
from simulated_annealing import calibrar_schedule, simulated_annealing

INSTANCIAS = [("pequena", 50_000, 30), ("media", 150_000, 30), ("grande", 300_000, 10)]


def main(pasta, rapido, saida="resultados"):
    os.makedirs(saida, exist_ok=True)
    from scipy.stats import mannwhitneyu
    linhas, testes = [], []
    for nome, orc, nexec in INSTANCIAS:
        caminho = os.path.join(pasta, f"manutencao_{nome}.txt")
        nexec = 3 if rapido else nexec
        valores = {}
        for viz in ProblemaManutencao.VIZINHANCAS:
            cfg = calibrar_schedule(ProblemaManutencao(caminho, seed=12345), orc, vizinhanca=viz)
            hs = []
            for r in range(nexec):
                pb = ProblemaManutencao(caminho, seed=1000 + r)
                hs.append(simulated_annealing(pb, orc, cfg["T0"], cfg["alpha"], vizinhanca=viz)["melhor_h"])
            valores[viz] = hs
            linha = {"instancia": nome, "vizinhanca": viz, "execucoes": nexec, "T0": round(cfg["T0"], 1),
                     "media": round(statistics.mean(hs), 1), "desvio": round(statistics.stdev(hs), 1),
                     "min": min(hs), "mediana": statistics.median(hs)}
            linhas.append(linha)
            print(linha, flush=True)
        for a, b in combinations(ProblemaManutencao.VIZINHANCAS, 2):
            x, y = valores[a], valores[b]
            p = 1.0 if len(set(x) | set(y)) == 1 else float(mannwhitneyu(x, y, alternative="two-sided").pvalue)
            testes.append({"instancia": nome, "comparacao": f"{a} vs {b}", "p_valor": round(p, 6)})
            print(testes[-1])
    for arq, dados in (("resultados_t2_sa.csv", linhas), ("resultados_t2_sa_testes.csv", testes)):
        with open(os.path.join(saida, arq), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dados[0]))
            w.writeheader()
            w.writerows(dados)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compara as vizinhanças do Simulated Annealing.")
    parser.add_argument("pasta", nargs="?", default="dados/instancias")
    parser.add_argument("--saida", default="resultados")
    parser.add_argument("--rapido", action="store_true")
    args = parser.parse_args()
    main(args.pasta, args.rapido, args.saida)
