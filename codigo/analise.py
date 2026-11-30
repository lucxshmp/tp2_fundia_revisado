"""Monta as tabelas e os gráficos a partir dos arquivos gerados pelos testes."""
import csv
import os
import statistics
import sys
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon

H_OTIMO = 1875
PRINCIPAIS = ["greedy", "SA", "GA"]
CONTROLE = "GA sem cruzamento"
ORDEM_INST = ["pequena", "media", "grande"]
REFERENCIA = {"pequena": 1875, "media": 16332, "grande": 60417}
COR = {"greedy": "tab:blue", "SA": "tab:orange", "GA": "tab:green", CONTROLE: "tab:gray"}


def ler(caminho):
    with open(caminho, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def salvar(caminho, linhas):
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def teste_pareado(x, y):
    # As execuções usam seeds correspondentes, por isso o teste é pareado.
    if not x or not y or all(a == b for a, b in zip(x, y)):
        return float("nan"), 1.0
    r = wilcoxon(x, y, alternative="two-sided", zero_method="wilcox", method="auto")
    return float(r.statistic), float(r.pvalue)

def formatar_p(p):
    return "<0.001" if p < 0.001 else f"{p:.4f}"


def main(pasta):
    fig_dir = os.path.join(pasta, "figuras")
    os.makedirs(fig_dir, exist_ok=True)
    finais = ler(os.path.join(pasta, "finais.csv"))
    instancias = [i for i in ORDEM_INST if any(f["instancia"] == i for f in finais)]
    algos = PRINCIPAIS + [CONTROLE]

    dado = {(f["algoritmo"], f["instancia"]): [] for f in finais}
    tempo = {k: [] for k in dado}
    aval = {}
    for f in finais:
        k = (f["algoritmo"], f["instancia"])
        dado[k].append(float(f["melhor_h"]))
        tempo[k].append(float(f["tempo_s"]))
        aval[k] = int(f["avaliacoes"])

    # Resumo das execuções.
    tabela = []
    for inst in instancias:
        for alg in algos:
            v = dado.get((alg, inst))
            if not v:
                continue
            t = statistics.mean(tempo[(alg, inst)])
            linha = {"instancia": inst, "algoritmo": alg, "execucoes": len(v),
                     "media": round(statistics.mean(v), 1),
                     "desvio": round(statistics.stdev(v), 1) if len(v) > 1 else 0,
                     "minimo": int(min(v)), "mediana": statistics.median(v),
                     "referencia": REFERENCIA[inst],
                     "gap_media_vs_ref": round((statistics.mean(v) - REFERENCIA[inst]) / REFERENCIA[inst], 4),
                     "avaliacoes": aval[(alg, inst)], "tempo_medio_s": round(t, 2),
                     "us_por_avaliacao": round(t / aval[(alg, inst)] * 1e6, 2)}
            if inst == "pequena":
                linha["gap_media"] = round((statistics.mean(v) - H_OTIMO) / H_OTIMO, 4)
                linha["gap_minimo"] = round((min(v) - H_OTIMO) / H_OTIMO, 4)
                linha["execucoes_com_h*"] = sum(1 for x in v if x == H_OTIMO)
            tabela.append(linha)
    salvar(os.path.join(pasta, "tabela_principal.csv"), tabela)
    cols = ["instancia", "algoritmo", "media", "desvio", "minimo", "mediana", "gap_media_vs_ref",
            "tempo_medio_s", "avaliacoes", "us_por_avaliacao"]
    with open(os.path.join(pasta, "tabela_principal.md"), "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for l in tabela:
            f.write("| " + " | ".join(str(l.get(c, "")) for c in cols) + " |\n")

    # Comparações estatísticas entre os algoritmos.
    testes = []
    for inst in instancias:
        pares = list(combinations(PRINCIPAIS, 2)) + [("GA", CONTROLE)]
        for a, b in pares:
            x, y = dado.get((a, inst)), dado.get((b, inst))
            if not x or not y:
                continue
            u, p = teste_pareado(x, y)
            ma, mb = statistics.median(x), statistics.median(y)
            testes.append({"instancia": inst, "comparacao": f"{a} vs {b}",
                           "mediana_a": ma, "mediana_b": mb,
                           "menor_mediana": a if ma < mb else (b if mb < ma else "empate"),
                           "W": u, "p_valor": formatar_p(p), "p_valor_numerico": p,
                           "significativo_5%": "sim" if p < 0.05 else "nao",
                           "p_bonferroni_4": formatar_p(min(1.0, p * 4))})
    salvar(os.path.join(pasta, "testes_pareados.csv"), testes)

    # Informações adicionais da instância pequena.
    if "pequena" in instancias:
        resumo = [{"algoritmo": alg, "execucoes_com_1875": sum(1 for x in dado[(alg, "pequena")] if x == H_OTIMO),
                   "execucoes": len(dado[(alg, "pequena")])} for alg in algos if (alg, "pequena") in dado]
        arq = os.path.join(pasta, "otimos_pequena.csv")
        if os.path.exists(arq):
            o = ler(arq)
            por_exec = [r for r in o if r["execucao"] != "uniao"]
            uniao = [r for r in o if r["execucao"] == "uniao"][0]
            resumo.append({"algoritmo": "greedy: ótimos locais encontrados (soma das execuções)",
                           "execucoes_com_1875": uniao["n_otimos_locais"], "execucoes": len(por_exec)})
            resumo.append({"algoritmo": "greedy: ótimos locais DISTINTOS (união das execuções)",
                           "execucoes_com_1875": uniao["n_otimos_distintos"], "execucoes": len(por_exec)})
            resumo.append({"algoritmo": "greedy: ótimos locais distintos por execução (média)",
                           "execucoes_com_1875": round(statistics.mean(int(r["n_otimos_distintos"]) for r in por_exec), 1),
                           "execucoes": len(por_exec)})
        salvar(os.path.join(pasta, "resumo_pequena.csv"), resumo)

    # Gráficos de distribuição dos resultados.
    fig, eixos = plt.subplots(1, len(instancias), figsize=(4.6 * len(instancias), 4.4), squeeze=False)
    for ax, inst in zip(eixos[0], instancias):
        bp = ax.boxplot([dado[(a, inst)] for a in PRINCIPAIS], patch_artist=True)
        ax.set_xticks(range(1, len(PRINCIPAIS) + 1))
        ax.set_xticklabels(PRINCIPAIS)
        for caixa, a in zip(bp["boxes"], PRINCIPAIS):
            caixa.set_facecolor(COR[a])
            caixa.set_alpha(0.55)
        ax.axhline(REFERENCIA[inst], color="tab:red", ls="--", lw=1, label=f"referência {REFERENCIA[inst]}")
        ax.set_title(f"instância {inst}")
        ax.set_ylabel("melhor h encontrado")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "boxplots.png"), dpi=160)
    plt.close()

    # Evolução dos melhores resultados.
    curvas = ler(os.path.join(pasta, "curvas.csv"))
    for inst in instancias:
        plt.figure(figsize=(8.5, 5.2))
        for alg in PRINCIPAIS:
            pts = [c for c in curvas if c["algoritmo"] == alg and c["instancia"] == inst]
            xs = [float(c["avaliacoes"]) for c in pts]
            plt.plot(xs, [float(c["mediana_melhor_h"]) for c in pts], color=COR[alg], lw=2,
                     label=f"{alg} (mediana do melhor h)")
            if alg == "GA":
                plt.plot(xs, [float(c["mediana_media_populacao"]) for c in pts], color=COR[alg],
                         ls="--", lw=1.3, label="GA: média da população (mediana)")
        plt.axhline(REFERENCIA[inst], color="tab:red", ls=":", lw=1, label=f"referência ({REFERENCIA[inst]})")
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("avaliações de h")
        plt.ylabel("h")
        plt.title(f"Convergência, instância {inst}")
        plt.grid(True, alpha=0.3, which="both")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"convergencia_{inst}.png"), dpi=160)
        plt.close()

    # Aceitação de soluções piores no SA.
    arq = os.path.join(pasta, "sa_aceitacao.csv")
    if os.path.exists(arq):
        ac = ler(arq)
        fig, eixos = plt.subplots(1, len(instancias), figsize=(4.8 * len(instancias), 4.2), squeeze=False)
        for ax, inst in zip(eixos[0], instancias):
            pts = [a for a in ac if a["instancia"] == inst and a["taxa_aceitacao_piora"] != ""]
            xs = [float(a["avaliacoes"]) for a in pts]
            ax.plot(xs, [float(a["taxa_aceitacao_piora"]) for a in pts], color="tab:orange", lw=2)
            ax.set_ylim(-0.02, 1.02)
            ax.set_xlabel("avaliações de h")
            ax.set_ylabel("taxa de aceitação de pioras")
            ax.set_title(f"SA, instância {inst}")
            ax.grid(True, alpha=0.3)
            ax2 = ax.twinx()
            ax2.plot(xs, [float(a["T_medio"]) for a in pts], color="tab:purple", ls="--", lw=1)
            ax2.set_yscale("log")
            ax2.set_ylabel("T", color="tab:purple")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, "aceitacao_sa.png"), dpi=160)
        plt.close()

    # Diversidade da população do GA.
    fig, eixos = plt.subplots(1, len(instancias), figsize=(4.8 * len(instancias), 4.2), squeeze=False)
    for ax, inst in zip(eixos[0], instancias):
        for alg in ("GA", CONTROLE):
            pts = [c for c in curvas if c["algoritmo"] == alg and c["instancia"] == inst]
            ax.plot([float(c["avaliacoes"]) for c in pts], [float(c["mediana_diversidade"]) for c in pts],
                    color=COR[alg], lw=2, label=alg)
        ax.set_xscale("log")
        ax.set_xlabel("avaliações de h")
        ax.set_ylabel("cromossomos distintos (de 100)")
        ax.set_title(f"diversidade, instância {inst}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "diversidade_ga.png"), dpi=160)
    plt.close()

    print(open(os.path.join(pasta, "tabela_principal.md"), encoding="utf-8").read())
    for t in testes:
        print(f"{t['instancia']:8s} {t['comparacao']:22s} menor mediana: {t['menor_mediana']:7s} p = {t['p_valor']} (Bonferroni x4: {t['p_bonferroni_4']})")
    print(f"\nArquivos em {pasta}/ e {fig_dir}/")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "resultados")
