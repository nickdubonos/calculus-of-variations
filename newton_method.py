import numpy as np


def compute_jacobian_2d(func, x, eps, *args):
    """
    Вычисление матрицы Якоби 2x2 численным методом
    
    Использует метод конечных разностей для аппроксимации
    частных производных:
    J_ij = ∂F_i/∂x_j ≈ (F_i(x + ε*e_j) - F_i(x)) / ε
    
    Parameters
    ----------
    func : callable
        Функция, возвращающая вектор невязок [F1, F2]
    x : array_like
        Точка, в которой вычисляется якобиан, shape (2,)
    eps : float
        Шаг для численного дифференцирования
    *args : tuple
        Дополнительные параметры для передачи в func
    
    Returns
    -------
    J : ndarray
        Матрица Якоби, shape (2, 2)
        J[i, j] = ∂F_i/∂x_j
    """
    x = np.array(x, dtype=float)
    
    # Значение функции в текущей точке
    F = np.array(func(x, *args))
    
    # Возмущение по первой переменной
    x_perturbed_1 = x.copy()
    x_perturbed_1[0] += eps
    F_perturbed_1 = np.array(func(x_perturbed_1, *args))
    
    # Возмущение по второй переменной
    x_perturbed_2 = x.copy()
    x_perturbed_2[1] += eps
    F_perturbed_2 = np.array(func(x_perturbed_2, *args))
    
    # Вычисление столбцов якобиана
    J = np.zeros((2, 2))
    J[:, 0] = (F_perturbed_1 - F) / eps  # Первый столбец
    J[:, 1] = (F_perturbed_2 - F) / eps  # Второй столбец
    
    return J


def solve_linear_2x2(A, b):

    det_A = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    
    if abs(det_A) < 1e-14:
        raise ValueError(f"Матрица вырождена: det(A) = {det_A:.2e}")
    
    # Формулы Крамера
    x = np.zeros(2)
    x[0] = (b[0] * A[1, 1] - b[1] * A[0, 1]) / det_A
    x[1] = (A[0, 0] * b[1] - A[1, 0] * b[0]) / det_A
    
    return x


def newton_solve_2d(func, x0, tol=1e-6, max_iter=50, eps=1e-8, verbose=False, *args):
    """
    Решение системы двух нелинейных уравнений методом Ньютона
    
    Находит решение системы F(x) = 0, где F: R^2 -> R^2,
    используя итерационную схему:
    x^(k+1) = x^(k) - J^(-1)(x^(k)) * F(x^(k))
    
    Parameters
    ----------
    func : callable
        Функция, возвращающая вектор невязок [F1, F2]: func(x, *args) -> array
    x0 : array_like
        Начальное приближение [x1_0, x2_0]
    tol : float, optional
        Допустимая норма невязки для остановки (default: 1e-6)
    max_iter : int, optional
        Максимальное число итераций (default: 50)
    eps : float, optional
        Шаг для численного дифференцирования (default: 1e-8)
    verbose : bool, optional
        Печатать информацию о ходе итераций (default: False)
    *args : tuple
        Дополнительные параметры для передачи в func
    
    Returns
    -------
    x : ndarray
        Найденное решение [x1, x2]
    info : dict
        Информация о сходимости:
        - 'converged' : bool - флаг сходимости
        - 'iterations' : int - число итераций
        - 'residual' : float - финальная норма невязки
        - 'residual_history' : list - история норм невязок
    
    Examples
    --------
    >>> def equations(x):
    ...     return [x[0]**2 + x[1]**2 - 1, x[0] - x[1]]
    >>> x, info = newton_solve_2d(equations, [0.5, 0.5])
    >>> print(f"Решение: x = {x}, сошлось: {info['converged']}")
    """
    x = np.array(x0, dtype=float)
    residual_history = []
    
    if verbose:
        print("Метод Ньютона для системы 2x2")
        print(f"Начальное приближение: x0 = {x}")
        print(f"Допустимая невязка: {tol:.2e}")
        print(f"\n{'Итер':>5} {'||F||':>12} {'x1':>12} {'x2':>12}")
        print("-" * 50)
    
    for k in range(max_iter):
        # Вычисление вектора невязок
        F = np.array(func(x, *args))
        residual_norm = np.linalg.norm(F)
        residual_history.append(residual_norm)
        
        if verbose:
            print(f"{k:5d} {residual_norm:12.6e} {x[0]:12.6f} {x[1]:12.6f}")
        
        # Проверка сходимости
        if residual_norm < tol:
            if verbose:
                print(f"\nСходимость достигнута за {k} итераций")
                print(f"Финальная невязка: {residual_norm:.2e}")
            
            return x, {
                'converged': True,
                'iterations': k,
                'residual': residual_norm,
                'residual_history': residual_history
            }
        
        # Вычисление матрицы Якоби
        try:
            J = compute_jacobian_2d(func, x, eps, *args)
        except Exception as e:
            if verbose:
                print(f"\nОшибка при вычислении якобиана: {e}")
            return x, {
                'converged': False,
                'iterations': k,
                'residual': residual_norm,
                'residual_history': residual_history
            }
        
        # Решение линейной системы J * delta = -F
        try:
            delta = solve_linear_2x2(J, -F)
        except ValueError as e:
            if verbose:
                print(f"\nОшибка при решении системы: {e}")
            return x, {
                'converged': False,
                'iterations': k,
                'residual': residual_norm,
                'residual_history': residual_history
            }
        
        # Обновление приближения
        x = x + delta
        
        # Проверка на расходимость (опциональная)
        if k > 5 and residual_norm > 1e10:
            if verbose:
                print(f"\nМетод расходится: невязка = {residual_norm:.2e}")
            return x, {
                'converged': False,
                'iterations': k,
                'residual': residual_norm,
                'residual_history': residual_history
            }
    
    # Достигнуто максимальное число итераций
    F = np.array(func(x, *args))
    residual_norm = np.linalg.norm(F)
    
    if verbose:
        print(f"\nДостигнуто максимальное число итераций: {max_iter}")
        print(f"Финальная невязка: {residual_norm:.2e}")
    
    return x, {
        'converged': False,
        'iterations': max_iter,
        'residual': residual_norm,
        'residual_history': residual_history
    }


