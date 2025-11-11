# flake8: noqa: E501
#
# En este dataset se desea pronosticar el default (pago) del cliente el próximo
# mes a partir de 23 variables explicativas.
#
#   LIMIT_BAL: Monto del credito otorgado. Incluye el credito individual y el
#              credito familiar (suplementario).
#         SEX: Genero (1=male; 2=female).
#   EDUCATION: Educacion (0=N/A; 1=graduate school; 2=university; 3=high school; 4=others).
#    MARRIAGE: Estado civil (0=N/A; 1=married; 2=single; 3=others).
#         AGE: Edad (years).
#       PAY_0: Historia de pagos pasados. Estado del pago en septiembre, 2005.
#       PAY_2: Historia de pagos pasados. Estado del pago en agosto, 2005.
#       PAY_3: Historia de pagos pasados. Estado del pago en julio, 2005.
#       PAY_4: Historia de pagos pasados. Estado del pago en junio, 2005.
#       PAY_5: Historia de pagos pasados. Estado del pago en mayo, 2005.
#       PAY_6: Historia de pagos pasados. Estado del pago en abril, 2005.
#   BILL_AMT1: Historia de pagos pasados. Monto a pagar en septiembre, 2005.
#   BILL_AMT2: Historia de pagos pasados. Monto a pagar en agosto, 2005.
#   BILL_AMT3: Historia de pagos pasados. Monto a pagar en julio, 2005.
#   BILL_AMT4: Historia de pagos pasados. Monto a pagar en junio, 2005.
#   BILL_AMT5: Historia de pagos pasados. Monto a pagar en mayo, 2005.
#   BILL_AMT6: Historia de pagos pasados. Monto a pagar en abril, 2005.
#    PAY_AMT1: Historia de pagos pasados. Monto pagado en septiembre, 2005.
#    PAY_AMT2: Historia de pagos pasados. Monto pagado en agosto, 2005.
#    PAY_AMT3: Historia de pagos pasados. Monto pagado en julio, 2005.
#    PAY_AMT4: Historia de pagos pasados. Monto pagado en junio, 2005.
#    PAY_AMT5: Historia de pagos pasados. Monto pagado en mayo, 2005.
#    PAY_AMT6: Historia de pagos pasados. Monto pagado en abril, 2005.
#
# La variable "default payment next month" corresponde a la variable objetivo.
#
# El dataset ya se encuentra dividido en conjuntos de entrenamiento y prueba
# en la carpeta "files/input/".
#
# Los pasos que debe seguir para la construcción de un modelo de
# clasificación están descritos a continuación.
#
#
# Paso 1.
# Realice la limpieza de los datasets:
# - Renombre la columna "default payment next month" a "default".
# - Remueva la columna "ID".
# - Elimine los registros con informacion no disponible.
# - Para la columna EDUCATION, valores > 4 indican niveles superiores
#   de educación, agrupe estos valores en la categoría "others".
# - Renombre la columna "default payment next month" a "default"
# - Remueva la columna "ID".
#
#
# Paso 2.
# Divida los datasets en x_train, y_train, x_test, y_test.
#
#
# Paso 3.
# Cree un pipeline para el modelo de clasificación. Este pipeline debe
# contener las siguientes capas:
# - Transforma las variables categoricas usando el método
#   one-hot-encoding.
# - Descompone la matriz de entrada usando PCA. El PCA usa todas las componentes.
# - Estandariza la matriz de entrada.
# - Selecciona las K columnas mas relevantes de la matrix de entrada.
# - Ajusta una maquina de vectores de soporte (svm).
#
#
# Paso 4.
# Optimice los hiperparametros del pipeline usando validación cruzada.
# Use 10 splits para la validación cruzada. Use la función de precision
# balanceada para medir la precisión del modelo.
#
#
# Paso 5.
# Guarde el modelo (comprimido con gzip) como "files/models/model.pkl.gz".
# Recuerde que es posible guardar el modelo comprimido usanzo la libreria gzip.
#
#
# Paso 6.
# Calcule las metricas de precision, precision balanceada, recall,
# y f1-score para los conjuntos de entrenamiento y prueba.
# Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# Este diccionario tiene un campo para indicar si es el conjunto
# de entrenamiento o prueba. Por ejemplo:
#
# {'dataset': 'train', 'precision': 0.8, 'balanced_accuracy': 0.7, 'recall': 0.9, 'f1_score': 0.85}
# {'dataset': 'test', 'precision': 0.7, 'balanced_accuracy': 0.6, 'recall': 0.8, 'f1_score': 0.75}
#
#
# Paso 7.
# Calcule las matrices de confusion para los conjuntos de entrenamiento y
# prueba. Guardelas en el archivo files/output/metrics.json. Cada fila
# del archivo es un diccionario con las metricas de un modelo.
# de entrenamiento o prueba. Por ejemplo:
#
# {'type': 'cm_matrix', 'dataset': 'train', 'true_0': {"predicted_0": 15562, "predicte_1": 666}, 'true_1': {"predicted_0": 3333, "predicted_1": 1444}}
# {'type': 'cm_matrix', 'dataset': 'test', 'true_0': {"predicted_0": 15562, "predicte_1": 650}, 'true_1': {"predicted_0": 2490, "predicted_1": 1420}}
#

import pandas as pd
import numpy as np
import os
import gzip
import pickle
import json

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    precision_score, balanced_accuracy_score,
    recall_score, f1_score, confusion_matrix
)

train_file = "files/input/train_data.csv.zip"
test_file = "files/input/test_data.csv.zip"

df_tr = pd.read_csv(train_file, compression="zip")
df_te = pd.read_csv(test_file, compression="zip")

def depurar_dataframe(data):
    datos = data.copy()

    
    if "default payment next month" in datos.columns:
        datos.rename(columns={"default payment next month": "default"}, inplace=True)

    if "ID" in datos.columns:
        datos.drop(columns=["ID"], inplace=True)

   
    datos["EDUCATION"] = datos["EDUCATION"].apply(lambda n: 4 if n > 4 else n)

    
    datos["EDUCATION"] = datos["EDUCATION"].replace({0: np.nan})
    datos["MARRIAGE"] = datos["MARRIAGE"].replace({0: np.nan})

    datos = datos.dropna()

    return datos


df_tr = depurar_dataframe(df_tr)
df_te = depurar_dataframe(df_te)

X_train = df_tr.drop(columns=["default"])
y_train = df_tr["default"]

X_test = df_te.drop(columns=["default"])
y_test = df_te["default"]

cat_cols = ["SEX", "EDUCATION", "MARRIAGE"]
num_cols = [c for c in X_train.columns if c not in cat_cols]

pre_etapa = ColumnTransformer(
    transformers=[
        ("cat_atr", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), cat_cols),
        ("num_atr", StandardScaler(), num_cols),
    ]
)

pipeline_modelo = Pipeline(steps=[
    ("preprocesado", pre_etapa),
    ("reduccion", PCA(n_components=None)),
    ("kbest", SelectKBest(score_func=f_classif)),
    ("clasificador", SVC(random_state=11))
])


parametros = {
    "reduccion__n_components": [None],
    "kbest__k": [10, 15, 20, 25],
    "clasificador__C": [0.1, 1, 5],
    "clasificador__gamma": ["scale", "auto", 0.01, 0.1, 1],
    "clasificador__kernel": ["rbf"]
}

buscador = GridSearchCV(
    pipeline_modelo,
    parametros,
    scoring="balanced_accuracy",
    cv=10,
    n_jobs=-1
)

buscador.fit(X_train, y_train)

os.makedirs("files/models", exist_ok=True)

with gzip.open("files/models/model.pkl.gz", "wb") as f:
    pickle.dump(buscador, f)


def crear_dict_metricas(y_true, y_pred, tipo):
    return {
        "type": "metrics",
        "dataset": tipo,
        "precision": float(precision_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1_score": float(f1_score(y_true, y_pred))
    }


def dict_confusion(y_true, y_pred, tipo):
    cm = confusion_matrix(y_true, y_pred)
    return {
        "type": "cm_matrix",
        "dataset": tipo,
        "true_0": {"predicted_0": int(cm[0, 0]), "predicted_1": int(cm[0, 1])},
        "true_1": {"predicted_0": int(cm[1, 0]), "predicted_1": int(cm[1, 1])},
    }


pred_train = buscador.predict(X_train)
pred_test = buscador.predict(X_test)

met_tr = crear_dict_metricas(y_train, pred_train, "train")
met_te = crear_dict_metricas(y_test, pred_test, "test")

cm_tr = dict_confusion(y_train, pred_train, "train")
cm_te = dict_confusion(y_test, pred_test, "test")


os.makedirs("files/output", exist_ok=True)

with open("files/output/metrics.json", "w", encoding="utf-8") as fw:
    fw.write(json.dumps(met_tr) + "\n")
    fw.write(json.dumps(met_te) + "\n")
    fw.write(json.dumps(cm_tr) + "\n")
    fw.write(json.dumps(cm_te) + "\n")

