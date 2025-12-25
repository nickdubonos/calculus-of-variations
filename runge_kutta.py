import numpy as np


def rk4_step(f, t, y, h, *args):
    """
    Один шаг метода Рунге-Кутты 4-го порядка
    
    Вычисляет следующее значение решения ОДУ dy/dt = f(t, y)
    с помощью классической схемы РК4.
    
    Parameters
    ----------
    f : callable
        Функция правых частей системы ОДУ: f(t, y, *args) -> array
    t : float
        Текущее время
    y : ndarray
        Текущий вектор состояния, shape (n,)
    h : float
        Шаг интегрирования
    *args : tuple
        Дополнительные параметры для передачи в функцию f
    
    Returns
    -------
    y_next : ndarray
        Следующее значение вектора состояния, shape (n,)
    """
    # Вычисление промежуточных коэффициентов
    k1 = np.array(f(t, y, *args))
    k2 = np.array(f(t + h/2, y + h/2 * k1, *args))
    k3 = np.array(f(t + h/2, y + h/2 * k2, *args))
    k4 = np.array(f(t + h, y + h * k3, *args))
    
    # Взвешенное среднее с весами 1/6, 1/3, 1/3, 1/6
    y_next = y + h/6 * (k1 + 2*k2 + 2*k3 + k4)
    
    return y_next


def rk4_solve(f, t_span, y0, n_steps, *args):
    """
    Решение системы ОДУ методом Рунге-Кутты 4-го порядка
    
    Интегрирует систему ОДУ dy/dt = f(t, y) на заданном интервале
    с постоянным шагом.
    
    Parameters
    ----------
    f : callable
        Функция правых частей системы ОДУ: f(t, y, *args) -> array
    t_span : tuple of float
        Интервал интегрирования (t0, t1)
    y0 : array_like
        Начальные условия, shape (n,)
    n_steps : int
        Число шагов интегрирования
    *args : tuple
        Дополнительные параметры для передачи в функцию f
    
    Returns
    -------
    t : ndarray
        Массив временных точек, shape (n_steps + 1,)
    y : ndarray
        Массив решений в каждой временной точке, shape (n_steps + 1, n)
        Каждая строка y[i] содержит решение в момент времени t[i]
    
    """
    t0, t1 = t_span
    h = (t1 - t0) / n_steps
    
    # Преобразование начальных условий в numpy array
    y0 = np.array(y0, dtype=float)
    n_vars = len(y0)
    
    # Инициализация массивов для хранения решения
    t = np.linspace(t0, t1, n_steps + 1)
    y = np.zeros((n_steps + 1, n_vars))
    y[0] = y0
    
    # Интегрирование методом РК4
    for i in range(n_steps):
        y[i + 1] = rk4_step(f, t[i], y[i], h, *args)
    
    return t, y
