# TP2 – Busca Local e Algoritmo Genético

Projeto da disciplina Fundamentos de Inteligência Artificial. O objetivo é encontrar uma boa ordem para atender os ativos de manutenção, reduzindo o atraso total ponderado pela importância de cada ativo.

## Organização das pastas

```text
TP2_Repositorio_Organizado/
├── codigo/                # algoritmos, testes e scripts de análise
├── dados/
│   └── instancias/         # arquivos fornecidos pelo professor
├── resultados/            # arquivos criados durante as execuções
├── README.md
├── requirements.txt
└── .gitignore
```

As instâncias `manutencao_pequena.txt`, `manutencao_media.txt` e `manutencao_grande.txt` são as três instâncias fornecidas pelo professor. Elas foram mantidas sem alterações. Cada uma contém, respectivamente, 12, 50 e 150 ativos.

## Preparar o ambiente no Windows

Abra o PowerShell na pasta principal do projeto e execute:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Se o PowerShell bloquear a ativação do ambiente, execute este comando na mesma janela e tente ativar novamente:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Conferir se está tudo certo

Os testes abaixo verificam a função de custo, os movimentos e a avaliação incremental:

```powershell
python codigo/problema.py dados/instancias
python codigo/teste_incremental.py dados/instancias
python codigo/teste_t1_figura.py dados/instancias
```

O primeiro teste também grava `resultados/resultados_nucleo.csv`.

## Rodar os experimentos principais

Com o ambiente ativado, execute:

```powershell
python codigo/experimentos.py dados/instancias --saida resultados
```

O protocolo completo usa 30 execuções para as instâncias pequena e média e 10 para a grande. O orçamento é de 50.000, 150.000 e 300.000 avaliações, respectivamente. Para uma execução curta de conferência, acrescente `--rapido`:

```powershell
python codigo/experimentos.py dados/instancias --saida resultados --rapido
```

Quando os experimentos terminarem, gere as tabelas e os gráficos:

```powershell
python codigo/analise.py resultados
```

Os principais arquivos ficam em `resultados/`: `finais.csv`, `curvas.csv`, `parametros.csv`, `tabela_principal.csv`, `testes_pareados.csv` e a pasta `figuras/`.

## Testes adicionais das vizinhanças

Para repetir os testes usados na escolha dos movimentos:

```powershell
python codigo/t2.py dados/instancias --saida resultados
python codigo/t2_sa.py dados/instancias --saida resultados
```

Para uma rodada menor desses testes, acrescente `--rapido`.

## Outros experimentos

Os scripts abaixo são complementares. Eles não são necessários para gerar a tabela principal:

```powershell
python codigo/t3_greedy.py dados/instancias --saida resultados
python codigo/algoritmo_genetico.py dados/instancias --saida resultados
python codigo/experimento_recombinacao.py dados/instancias 60 3000 grande resultados/resultados_recombinacao.csv
```

Para criar gráficos a partir do experimento separado do algoritmo genético:

```powershell
python codigo/graficos_ga.py resultados/resultados_ga.csv --saida resultados/graficos_ga
python codigo/testes_estatisticos.py resultados/resultados_ga.csv
```

## Observações

- Execute os comandos a partir da pasta principal do projeto.
- Os arquivos gerados ficam em `resultados/`, separados das instâncias originais.
- Uma nova execução pode substituir arquivos com o mesmo nome. Copie a pasta `resultados/` antes de iniciar outra rodada que queira preservar.
- O código-fonte está em `codigo/`; as instâncias fornecidas pelo professor ficam em `dados/instancias/`.
