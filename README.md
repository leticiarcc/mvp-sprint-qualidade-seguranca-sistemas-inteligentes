# Aplicação: classificador de cultivar de vinho

Aplicação desenvolvida como parte do MVP da Sprint 3 (Qualidade de Software, Segurança e Sistemas Inteligentes")
exportado pelo notebook e o **front-end** (HTML, CSS e JavaScript) recebe as 13
medidas químicas de um vinho e mostra o cultivar previsto (1, 2 ou 3).

## O modelo

- **Dataset:** Wine (UCI Machine Learning Repository), 178 amostras, 13 atributos numéricos, 3 classes (cultivares).
- **Algoritmo escolhido:** SVM com kernel RBF, dentro de um `Pipeline` com padronização (`StandardScaler`).
- **Critério de escolha:** maior acurácia na validação cruzada (10 folds) nos dados de treino.
- **Desempenho:** acurácia de 0,9933 na validação cruzada e 0,9722 no conjunto de teste (35 acertos em 36).
- O notebook com todo o processo (carga, análise, treino, comparação e exportação) é o relatório do projeto.

## Notebook Colab
- O notebook com todo o processo (carga, análise, treino, comparação e exportação) é o relatório do projeto: [abrir no Google Colab](https://colab.research.google.com/drive/1wqSUjE0R4trLHPtkHnquje1FKkqscGUx#scrollTo=0ePa6xrEk1Yb).

## Vídeo no Youtube
- O vídeo com a apresentação e a explicação das estruturas Colab, backend e frontend dessa aplicação pode ser acessado em: [abrir no Youtube](https://youtu.be/ubPzXrDhYzk).

## Estrutura

```
wine_app/
├── README.md
├── front/
│   ├── index.html          # página com o formulário
│   ├── style.css           # aparência
│   └── app.js              # envia os dados ao back-end e exibe o resultado
└── backend/
    ├── app.py              # back-end Flask (carrega o modelo, valida, prevê)
    ├── requirements.txt    # dependências com versões fixas
    ├── modelo/
    │   ├── wine_model.joblib   # modelo exportado pelo notebook
    │   └── wine_test_set.csv   # conjunto de teste (usado pelos testes)
    └── tests/
        └── test_modelo.py  # teste automatizado de desempenho (PyTest)
```

## Como executar (Windows)

Todos os comandos são executados a partir da pasta `wine_app`.

1. Abra o terminal dentro da pasta `wine_app`.
2. Crie e ative um ambiente virtual:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
   No Linux/Mac: `source .venv/bin/activate`.
3. Instale as dependências:
   ```
   pip install -r backend/requirements.txt
   ```
4. Confirme que a pasta `backend/modelo/` contém `wine_model.joblib` e
   `wine_test_set.csv`, gerados pelo notebook.
5. Inicie o servidor:
   ```
   python backend/app.py
   ```
6. Abra no navegador: http://127.0.0.1:5000

Use os botões "Exemplo: cultivar 1/2/3" para preencher o formulário com valores
típicos de cada cultivar e testar rapidamente ou inclua valores para que o modelo realize a previsão.

## Como a aplicação funciona

1. Ao iniciar, o `app.py` carrega o modelo **uma única vez** (`load_model`).
2. O navegador abre a página (`GET /`) e o usuário preenche os 13 campos.
3. O `app.js` envia os valores em JSON para `POST /predict`.
4. O back-end valida os dados (13 campos, números, faixas plausíveis) e chama `model.predict(...)`.
5. O resultado volta em JSON e o front-end o exibe na tela.

### Rota `POST /predict`

Entrada (JSON com os 13 atributos):

```json
{"alcohol": 13.75, "malic_acid": 1.77, "ash": 2.44, "alcalinity_of_ash": 16.8,
 "magnesium": 104, "total_phenols": 2.8, "flavanoids": 2.98,
 "nonflavanoid_phenols": 0.29, "proanthocyanins": 1.87, "color_intensity": 5.4,
 "hue": 1.07, "od280_od315": 3.17, "proline": 1095}
```

Resposta de sucesso (200): `{"cultivar": 1, "nome": "Cultivar 1"}`

Resposta com dados inválidos (400): `{"erros": {"alcohol": "Álcool: use um valor entre 10 e 16."}}`

## Testes automatizados (PyTest)

Com o ambiente virtual ativo, na pasta `wine_app`:

```
python -m pytest backend/tests -v
```

O teste carrega o modelo e o conjunto de teste (que o modelo nunca viu no treino) e
exige desempenho mínimo:

| Métrica | Mínimo |
|---|---|
| Acurácia | 0,90 |
| F1 macro | 0,90 |
| Revocação de cada classe | 0,80 |

Se algum teste falhar, o `pytest` termina com código diferente de zero e a
implantação deve ser bloqueada. Assim, um modelo pior não substitui o atual.


## Limitações

- O modelo foi treinado com apenas 178 amostras de um único estudo (vinhos de uma
  região da Itália); não deve ser usado para classificar vinhos de outras origens.
