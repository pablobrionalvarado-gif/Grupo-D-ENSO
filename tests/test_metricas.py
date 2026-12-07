import numpy as np
import pytest

from src.metricas import calcular_metricas, mae, mape, rmse


def test_prediccion_perfecta_da_error_cero():
    y = [1.0, 2.0, 3.0]
    assert mae(y, y) == 0
    assert rmse(y, y) == 0
    assert mape(y, y) == 0


def test_mae_valor_conocido():
    # errores: 1, 1, 1 -> MAE = 1
    assert mae([1, 2, 3], [2, 3, 4]) == pytest.approx(1.0)


def test_rmse_valor_conocido():
    # errores: 3 y 4 -> sqrt((9 + 16) / 2)
    assert rmse([0, 0], [3, 4]) == pytest.approx(np.sqrt(12.5))


def test_mape_valor_conocido():
    # |100-110|/100 = 10 %, |200-180|/200 = 10 % -> 10 %
    assert mape([100, 200], [110, 180]) == pytest.approx(10.0)


def test_mape_ignora_ceros_en_real():
    assert mape([0, 100], [5, 110]) == pytest.approx(10.0)


def test_mape_todo_ceros_lanza_error():
    with pytest.raises(ValueError):
        mape([0, 0], [1, 2])


def test_tamanios_distintos_lanza_error():
    with pytest.raises(ValueError):
        mae([1, 2, 3], [1, 2])


def test_series_vacias_lanza_error():
    with pytest.raises(ValueError):
        rmse([], [])


def test_nan_lanza_error():
    with pytest.raises(ValueError):
        mae([1, np.nan], [1, 2])


def test_calcular_metricas_devuelve_las_tres_claves():
    resultado = calcular_metricas([100, 200], [110, 180])
    assert set(resultado) == {"MAE", "RMSE", "MAPE"}