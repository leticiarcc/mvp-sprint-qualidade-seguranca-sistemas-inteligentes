"""Teste automatizado de desempenho do modelo.

O que é testado:
    1. O arquivo do modelo existe e carrega.
    2. As predições têm formato válido (uma por amostra, só cultivares 1, 2 ou 3).
    3. Desempenho mínimo no conjunto de teste (nunca visto no treino):
       acurácia, F1 macro e revocação de cada classe.
    4. O próprio critério é capaz de reprovar um modelo ruim.
"""
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score


# Constantes
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "modelo" / "wine_model.joblib"
TEST_SET_PATH = BASE_DIR / "modelo" / "wine_test_set.csv"
TARGET = "cultivar"
VALID_CLASSES = {1, 2, 3}

# Requisitos mínimos de desempenho.
# O modelo atual obtém cerca de 0,97 no teste; os limiares ficam abaixo disso
# para dar folga a pequenas variações, mas reprovam modelos claramente piores.
MIN_ACCURACY = 0.90          # acertos gerais
MIN_F1_MACRO = 0.90          # equilíbrio entre precisão e revocação, todas as classes
MIN_RECALL_PER_CLASS = 0.80  # nenhuma classe pode ser "esquecida" pelo modelo



# Funções auxiliares
def compute_metrics(model, X, y):
    """Calcula as métricas de desempenho de um modelo no conjunto (X, y)."""
    y_pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, y_pred),
        "f1_macro": f1_score(y, y_pred, average="macro"),
        "min_recall": recall_score(y, y_pred, average=None).min(),
    }


def meets_requirements(metrics):
    """Diz se as métricas atendem a todos os requisitos mínimos."""
    return (
        metrics["accuracy"] >= MIN_ACCURACY
        and metrics["f1_macro"] >= MIN_F1_MACRO
        and metrics["min_recall"] >= MIN_RECALL_PER_CLASS
    )


# Fixtures: preparam o que os testes precisam (carregados uma vez por arquivo)
@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def test_data():
    data = pd.read_csv(TEST_SET_PATH)
    return data.drop(columns=TARGET), data[TARGET]



# Testes
def test_model_file_exists():
    assert MODEL_PATH.exists(), f"Modelo não encontrado em {MODEL_PATH}"
    assert TEST_SET_PATH.exists(), f"Conjunto de teste não encontrado em {TEST_SET_PATH}"


def test_predictions_have_valid_format(model, test_data):
    X, _ = test_data
    predictions = model.predict(X)
    assert len(predictions) == len(X), "Deve haver uma predição por amostra"
    assert set(predictions) <= VALID_CLASSES, f"Classes inesperadas: {set(predictions)}"


def test_accuracy_above_minimum(model, test_data):
    X, y = test_data
    accuracy = compute_metrics(model, X, y)["accuracy"]
    assert accuracy >= MIN_ACCURACY, f"Acurácia {accuracy:.3f} abaixo do mínimo {MIN_ACCURACY}"


def test_f1_macro_above_minimum(model, test_data):
    X, y = test_data
    f1 = compute_metrics(model, X, y)["f1_macro"]
    assert f1 >= MIN_F1_MACRO, f"F1 macro {f1:.3f} abaixo do mínimo {MIN_F1_MACRO}"


def test_recall_per_class_above_minimum(model, test_data):
    X, y = test_data
    recall = compute_metrics(model, X, y)["min_recall"]
    assert recall >= MIN_RECALL_PER_CLASS, (
        f"Revocação da pior classe {recall:.3f} abaixo do mínimo {MIN_RECALL_PER_CLASS}"
    )


def test_criteria_reject_a_bad_model(test_data):
    """O portão precisa reprovar um modelo ruim: aqui, um que chuta sempre a mesma classe."""
    X, y = test_data
    bad_model = DummyClassifier(strategy="most_frequent").fit(X, y)
    assert not meets_requirements(compute_metrics(bad_model, X, y))