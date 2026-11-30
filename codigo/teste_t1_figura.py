"""Confere os valores do exemplo de quatro ativos do enunciado."""
from pathlib import Path
import sys
import tempfile

from problema import ProblemaManutencao


def main(pasta: str = ".") -> None:
    pasta = Path(pasta)
    arquivo_pequena = pasta / "manutencao_pequena.txt"
    pb_pequena = ProblemaManutencao(str(arquivo_pequena))
    identidade = list(range(1, pb_pequena.n + 1))
    h_identidade = pb_pequena.h(identidade)
    assert h_identidade == 4366, f"Esperado 4366 para identidade; obtido {h_identidade}"
    print("OK: h(identidade) = 4366")

    # Dados usados no exemplo de quatro ativos do enunciado.
    dados = """4
0 0
3 4 2 10 3
6 0 3 14 1
0 8 1 25 2
6 8 4 20 5
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", encoding="utf-8",
                                     delete=False) as tmp:
        tmp.write(dados)
        caminho = Path(tmp.name)

    try:
        pb = ProblemaManutencao(str(caminho))
        rota_gulosa = [1, 4, 2, 3]
        rota_otima = [1, 4, 3, 2]
        h_gulosa = pb.h(rota_gulosa)
        h_otima = pb.h(rota_otima)
        assert h_gulosa == 39, f"Esperado 39 para (1,4,2,3); obtido {h_gulosa}"
        assert h_otima == 22, f"Esperado 22 para (1,4,3,2); obtido {h_otima}"
        print("OK: h(1, 4, 2, 3) = 39")
        print("OK: h(1, 4, 3, 2) = 22")
        print("Todos os testes de T1 passaram.")
    finally:
        caminho.unlink(missing_ok=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
