import pytest

from src.info_modelo import formatear_info_modelo, validar_paquete


@pytest.fixture
def paquete():
    return {
        "modelo": object(),
        "descripcion": {"paso_temporal": "1 hora", "variable": "demanda_real"},
        "metodo": {
            "nombre": "RandomForest",
            "hiperparametros": {"n_estimators": 100, "random_state": 42},
        },
        "metricas": {"MAE": 1.5, "RMSE": 2.0, "MAPE": 1.8},
    }


def test_muestra_las_tres_secciones(paquete):
    texto = formatear_info_modelo(paquete)
    assert "1 hora" in texto
    assert "demanda_real" in texto
    assert "RandomForest" in texto
    assert "n_estimators: 100" in texto
    assert "MAE" in texto and "RMSE" in texto and "MAPE" in texto


def test_mape_lleva_porcentaje(paquete):
    assert "1.8000 %" in formatear_info_modelo(paquete)


def test_hiperparametros_vacios(paquete):
    paquete["metodo"]["hiperparametros"] = {}
    assert "(ninguno)" in formatear_info_modelo(paquete)


def test_falta_clave_lanza_error(paquete):
    del paquete["metricas"]
    with pytest.raises(ValueError, match="metricas"):
        validar_paquete(paquete)


def test_no_dict_lanza_error():
    with pytest.raises(ValueError):
        validar_paquete("no soy un paquete")