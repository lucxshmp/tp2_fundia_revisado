"""Algoritmo genético usado no problema de sequenciamento."""

import argparse
import csv
import random
import statistics
import sys
import time
from pathlib import Path

from problema import ProblemaManutencao


# Parâmetros usados nas execuções.
POPULACAO = 100
PC = 0.90
PM = 0.15
TAMANHO_TORNEIO = 3

ORCAMENTOS = {
    "pequena": 50_000,
    "media": 150_000,
    "grande": 300_000,
}

REPETICOES = {
    "pequena": 30,
    "media": 30,
    "grande": 10,
}


def ox(p1, p2, rng):
    """Combina duas sequências e gera dois filhos."""
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))

    def filho(base, doador):
        f = [None] * n
        f[a:b + 1] = base[a:b + 1]
        usados = set(f[a:b + 1])

        # Completa o filho com os elementos do outro pai.
        genes = doador[b + 1:] + doador[:b + 1]
        posicoes = list(range(b + 1, n)) + list(range(0, a))

        restantes = [gene for gene in genes if gene not in usados]

        for pos, gene in zip(posicoes, restantes):
            f[pos] = gene

        return f

    return filho(p1, p2), filho(p2, p1)


def mutacao_swap(individuo, rng):
    """Troca duas posições do indivíduo."""
    filho = individuo.copy()
    i, j = rng.sample(range(len(filho)), 2)
    filho[i], filho[j] = filho[j], filho[i]
    return filho


def selecao_torneio(populacao, custos, rng):
    """Escolhe o melhor entre três indivíduos sorteados."""
    candidatos = rng.sample(range(len(populacao)), TAMANHO_TORNEIO)
    vencedor = min(candidatos, key=lambda i: custos[i])
    return populacao[vencedor]


def executar_ga(
    pb,
    orcamento,
    seed,
    pc=PC,
    pm=PM,
    tamanho_populacao=POPULACAO,
):
    """
    Executa uma rodada do GA.

    O custo de cada individuo e contabilizado por pb.h().
    O orcamento deve ser divisivel pelo tamanho da populacao.
    """
    if orcamento % tamanho_populacao != 0:
        raise ValueError("Orcamento deve ser divisivel pela populacao.")

    rng = random.Random(seed)
    n = pb.n

    # Cria a população inicial.
    populacao = []
    for _ in range(tamanho_populacao):
        individuo = list(range(1, n + 1))
        rng.shuffle(individuo)
        populacao.append(individuo)

    inicio_tempo = time.perf_counter()
    pb.resetar_contador()

    custos = [pb.h(ind) for ind in populacao]

    melhor_idx = min(range(len(custos)), key=lambda i: custos[i])
    melhor_solucao = populacao[melhor_idx].copy()
    melhor_custo = custos[melhor_idx]

    historico = []

    def registrar():
        historico.append({
            "avaliacoes": pb.n_avaliacoes,
            "melhor_h": melhor_custo,
            "media_populacao": statistics.mean(custos),
            "diversidade": len({tuple(ind) for ind in populacao}),
        })

    registrar()

    while pb.n_avaliacoes < orcamento:
        # Mantém o melhor indivíduo da geração.
        elite_idx = min(range(len(custos)), key=lambda i: custos[i])
        nova_populacao = [populacao[elite_idx].copy()]

        # Gera os novos indivíduos.
        while len(nova_populacao) < tamanho_populacao:
            p1 = selecao_torneio(populacao, custos, rng)
            p2 = selecao_torneio(populacao, custos, rng)

            if rng.random() < pc:
                f1, f2 = ox(p1, p2, rng)
            else:
                f1, f2 = p1.copy(), p2.copy()

            for filho in (f1, f2):
                if rng.random() < pm:
                    filho = mutacao_swap(filho, rng)

                nova_populacao.append(filho)

                if len(nova_populacao) == tamanho_populacao:
                    break

        populacao = nova_populacao

        # Avalia a nova população.
        custos = [pb.h(ind) for ind in populacao]

        idx = min(range(len(custos)), key=lambda i: custos[i])
        if custos[idx] < melhor_custo:
            melhor_custo = custos[idx]
            melhor_solucao = populacao[idx].copy()

        registrar()

    tempo = time.perf_counter() - inicio_tempo

    return {
        "melhor_h": melhor_custo,
        "melhor_solucao": melhor_solucao,
        "avaliacoes": pb.n_avaliacoes,
        "tempo_s": tempo,
        "historico": historico,
    }


def salvar_csv(caminho, linhas):
    if not linhas:
        return

    with open(caminho, "w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(
            arquivo, fieldnames=list(linhas[0].keys())
        )
        escritor.writeheader()
        escritor.writerows(linhas)


def executar_experimentos(pasta="dados/instancias", saida="resultados"):
    pasta = Path(pasta)
    pasta_saida = Path(saida)
    pasta_saida.mkdir(parents=True, exist_ok=True)
    resultados = []
    resumos = []

    for nome in ("pequena", "media", "grande"):
        arquivo = pasta / f"manutencao_{nome}.txt"

        if not arquivo.exists():
            print(f"Arquivo nao encontrado: {arquivo}")
            continue

        orcamento = ORCAMENTOS[nome]
        repeticoes = REPETICOES[nome]

        # A segunda configuração roda sem cruzamento.
        configuracoes = [
            ("OX", PC),
            ("sem_cruzamento", 0.0),
        ]

        for experimento, pc in configuracoes:
            melhores = []

            for rodada in range(repeticoes):
                seed = 10_000 + rodada
                pb = ProblemaManutencao(
                    str(arquivo), seed=seed
                )

                resultado = executar_ga(
                    pb,
                    orcamento=orcamento,
                    seed=seed,
                    pc=pc,
                )

                melhores.append(resultado["melhor_h"])

                for ponto in resultado["historico"]:
                    resultados.append({
                        "instancia": nome,
                        "experimento": experimento,
                        "rodada": rodada + 1,
                        "seed": seed,
                        **ponto,
                    })

                print(
                    f"{nome:8s} | {experimento:16s} | "
                    f"rodada {rodada + 1:2d}/{repeticoes} | "
                    f"melhor h = {resultado['melhor_h']} | "
                    f"avaliacoes = {resultado['avaliacoes']} | "
                    f"tempo = {resultado['tempo_s']:.2f} s"
                )

            resumos.append({
                "instancia": nome,
                "experimento": experimento,
                "n_execucoes": len(melhores),
                "media": statistics.mean(melhores),
                "desvio_padrao": (
                    statistics.stdev(melhores)
                    if len(melhores) > 1 else 0.0
                ),
                "minimo": min(melhores),
                "mediana": statistics.median(melhores),
            })

    salvar_csv(pasta_saida / "resultados_ga.csv", resultados)
    salvar_csv(pasta_saida / "resumo_ga.csv", resumos)

    print("\nArquivos gerados:")
    print(pasta_saida / "resultados_ga.csv")
    print(pasta_saida / "resumo_ga.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Executa o GA com e sem cruzamento.")
    parser.add_argument("pasta", nargs="?", default="dados/instancias")
    parser.add_argument("--saida", default="resultados")
    args = parser.parse_args()
    executar_experimentos(args.pasta, args.saida)
