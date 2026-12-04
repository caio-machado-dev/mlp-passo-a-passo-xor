# Perceptron multicamadas passo a passo: da entrada à retropropagação

Código complementar do artigo do Tema 26 da disciplina de Machine Learning e Data Science
(Curso de Sistemas de Informação, Universidade Tiradentes — UNIT, Aracaju/SE).

Uma rede 2–2–1 com sigmoide é treinada no problema XOR. O código reproduz todos os
experimentos e números citados no artigo:

| Experimento | O que faz |
|---|---|
| **E1** Época manual | Pesos fixos, vieses nulos, η = 0,5: propagação direta, retropropagação e atualização dos 9 parâmetros |
| **E2** Verificação dos gradientes | Compara os gradientes analíticos de E1 com diferenças finitas centrais (ε = 10⁻⁶) |
| **E3** NumPy × scikit-learn | 30 sementes, 2.000 épocas, com parâmetros iniciais idênticos nas duas implementações |
| **E4** Sensibilidade e diagnóstico | η ∈ {0,1; 0,5; 1,0; 2,0} e treino estendido a 20.000 épocas para as execuções que não convergiram |

## Como reproduzir

Requer Python 3 (testado com 3.14.10).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python experimento_mlp.py      # cerca de 1 minuto
```

O script grava:

- `resultados.json`: todos os valores numéricos citados no artigo
- `figuras/`: as figuras do artigo, em PDF e PNG

## Principais resultados

- As perdas do NumPy e do scikit-learn coincidiram exatamente (diferença máxima nula) nas 30 sementes e 2.000 épocas.
- Gradientes conferidos por diferenças finitas: erro relativo máximo de 8,0 × 10⁻⁷.
- 20 de 30 inicializações convergiram em 2.000 épocas (η = 0,5). No treino estendido, uma convergiu
  tardiamente e nove estagnaram em perda ≈ ln(2)/2, porque a camada oculta saturada dá a mesma
  representação a dois exemplos de classes opostas.

![Curvas de perda](figuras/curva_perda.png)

![Fronteira de decisão e treino estendido](figuras/fronteira_diagnostico.png)

## Ambiente usado no artigo

Apple M5, macOS 27.2.1, Python 3.14.10, NumPy 2.3.5, scikit-learn 1.8.0, Matplotlib 3.11.2.

## Autores

Antonio Henrique Souza De Oliveira, Caio Santos Machado Terto, João Vitor Mendonça Santana,
João Pedro De Oliveira Guimarães, Nycolas Davi Gomes Ribeiro e Yago Santana Costa.

Professor: Sérgio Roberto Santos Santana.
