"""Back-end da aplicação: serve o modelo de classificação de cultivares de vinhos (Wine).

Rotas:
    GET  /          -> página com o formulário (front-end)
    POST /predict   -> recebe os 13 atributos em JSON e devolve o cultivar previsto
"""
import math
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request


# Constantes
BASE_DIR = Path(__file__).resolve().parent   # pasta backend
FRONTEND_DIR = BASE_DIR.parent / "front"     # pasta front
MODEL_PATH = BASE_DIR / "modelo" / "wine_model.joblib"

app = Flask(__name__, template_folder=FRONTEND_DIR, static_folder=FRONTEND_DIR)
FEATURES = [
    ("alcohol", "Álcool", 10.0, 16.0),
    ("malic_acid", "Ácido málico", 0.0, 10.0),
    ("ash", "Cinzas", 1.0, 4.0),
    ("alcalinity_of_ash", "Alcalinidade das cinzas", 5.0, 40.0),
    ("magnesium", "Magnésio", 50.0, 200.0),
    ("total_phenols", "Fenóis totais", 0.5, 5.0),
    ("flavanoids", "Flavonoides", 0.0, 6.0),
    ("nonflavanoid_phenols", "Fenóis não flavonoides", 0.0, 1.0),
    ("proanthocyanins", "Proantocianinas", 0.0, 5.0),
    ("color_intensity", "Intensidade de cor", 1.0, 15.0),
    ("hue", "Matiz", 0.3, 2.0),
    ("od280_od315", "OD280/OD315 de vinhos diluídos", 1.0, 5.0),
    ("proline", "Prolina", 200.0, 2000.0),
]
FEATURE_NAMES = [name for name, _, _, _ in FEATURES]

CLASS_NAMES = {1: "Cultivar 1", 2: "Cultivar 2", 3: "Cultivar 3"}

# Exemplos para testar a aplicação: a mediana de cada cultivar no dataset.
EXEMPLOS = {
    "1": {"alcohol": 13.75, "malic_acid": 1.77, "ash": 2.44, "alcalinity_of_ash": 16.8,
          "magnesium": 104, "total_phenols": 2.8, "flavanoids": 2.98,
          "nonflavanoid_phenols": 0.29, "proanthocyanins": 1.87, "color_intensity": 5.4,
          "hue": 1.07, "od280_od315": 3.17, "proline": 1095},
    "2": {"alcohol": 12.29, "malic_acid": 1.61, "ash": 2.24, "alcalinity_of_ash": 20,
          "magnesium": 88, "total_phenols": 2.2, "flavanoids": 2.03,
          "nonflavanoid_phenols": 0.37, "proanthocyanins": 1.61, "color_intensity": 2.9,
          "hue": 1.04, "od280_od315": 2.83, "proline": 495},
    "3": {"alcohol": 13.16, "malic_acid": 3.26, "ash": 2.38, "alcalinity_of_ash": 21,
          "magnesium": 97, "total_phenols": 1.64, "flavanoids": 0.68,
          "nonflavanoid_phenols": 0.47, "proanthocyanins": 1.1, "color_intensity": 7.55,
          "hue": 0.66, "od280_od315": 1.66, "proline": 627.5},
}



# Carga do modelo (acontece uma única vez, ao iniciar o servidor)

def load_model(path=MODEL_PATH):
    """Carrega o modelo exportado pelo notebook."""
    
    if not path.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em '{path}'. Copie o arquivo wine_model.joblib "
            "gerado pelo notebook para a pasta 'modelo/'."
        )
    return joblib.load(path)


model = load_model()

app = Flask(__name__, template_folder=FRONTEND_DIR, static_folder=FRONTEND_DIR)

# Validação das entradas
def validate_input(data):
    """Valida os dados recebidos. Devolve (valores, erros).

    - valores: lista com os 13 números, na ordem do treino (vazia se houver erro)
    - erros: dicionário {campo: mensagem}
    """
    if not isinstance(data, dict):
        return [], {"_geral": "Envie um objeto JSON com os 13 atributos."}

    values, errors = [], {}
    for name, label, minimum, maximum in FEATURES:
        raw = data.get(name)
        if raw is None or str(raw).strip() == "":
            errors[name] = f"{label}: campo obrigatório."
            continue
        try:
            number = float(str(raw).replace(",", "."))
        except ValueError:
            errors[name] = f"{label}: informe um número."
            continue
        if not math.isfinite(number):
            errors[name] = f"{label}: valor inválido."
        elif not minimum <= number <= maximum:
            errors[name] = f"{label}: use um valor entre {minimum:g} e {maximum:g}."
        else:
            values.append(number)

    return (values if not errors else []), errors



# Rotas
@app.get("/")
def index():
    """Entrega a página com o formulário."""
    return render_template("index.html", features=FEATURES, exemplos=EXEMPLOS)


@app.post("/predict")
def predict():
    """Recebe os atributos de um vinho e devolve o cultivar previsto."""
    data = request.get_json(silent=True)
    values, errors = validate_input(data)
    if errors:
        return jsonify({"erros": errors}), 400

    # DataFrame com os mesmos nomes de coluna usados no treino
    entrada = pd.DataFrame([values], columns=FEATURE_NAMES)
    cultivar = int(model.predict(entrada)[0])

    return jsonify({"cultivar": cultivar, "nome": CLASS_NAMES.get(cultivar, str(cultivar))})


if __name__ == "__main__":
    # debug=False
    app.run(host="127.0.0.1", port=5000, debug=False)
