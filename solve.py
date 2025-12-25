import numpy as np
import matplotlib.pyplot as plt
from runge_kutta import rk4_solve
from newton_method import newton_solve_2d


def ode_system(t, y, alpha):
    """
    Правые части системы ОДУ для вариационной задачи
    
    Система получена из принципа максимума Понтрягина
    
    Parameters
    ----------
    t : float
        Текущее время
    y : ndarray
        Вектор состояния [x_1, x_2, p_1, p_2]
    alpha : float
        Параметр задачи
    
    Returns
    -------
    dydt : list
        Производные [x_1', x_2', p_1', p_2']
    """
    x1, x2, p1, p2 = y
    
    # Вычисление управления
    cos_term = np.cos(alpha * x1) + 2
    time_term = 1 + alpha * t**2
    u = p2 * time_term / (2 * cos_term)
    
    # Правые части системы
    dx1dt = x2
    dx2dt = u
    dp1dt = -alpha * u**2 * np.sin(alpha * x1) / time_term
    dp2dt = -p1
    
    return [dx1dt, dx2dt, dp1dt, dp2dt]


def shooting_residual(beta, alpha, n_steps=1000):
    """
    Функция невязок для метода стрельбы
    
    Интегрирует систему ОДУ с начальными условиями
    [0, 1, beta[0], beta[1]] и возвращает невязки
    граничных условий в правом конце.
    
    Parameters
    ----------
    beta : array_like
        Параметры пристрелки [p_1(0), p_2(0)]
    alpha : float
        Параметр задачи
    n_steps : int, optional
        Число шагов интегрирования
    
    Returns
    -------
    residuals : list
        [x_2(1), x_1(1)] - должны быть равны нулю
    """
    y0 = [0.0, 1.0, beta[0], beta[1]]
    
    # Интегрирование системы
    t, y = rk4_solve(ode_system, (0, 1), y0, n_steps, alpha)
    
     # Извлечение значений в конечной точке
    x2_final = y[-1, 1]  
    p1_final = y[-1, 2]  
    
    # Возврат невязок: x₂(1) = 0 и p₁(1) = 0
    return [x2_final, p1_final]


def solve_bvp_shooting(alpha, beta0, n_steps=1000, verbose=False):
    """
    Решение краевой задачи методом стрельбы
    
    Находит параметры p_1(0) и p_2(0), при которых выполняются
    граничные условия x_2(1) = 0 и x_1(1) = 0.
    
    Parameters
    ----------
    alpha : float
        Параметр задачи
    beta0 : array_like
        Начальное приближение [p_1(0), p_2(0)]
    n_steps : int, optional
        Число шагов интегрирования
    verbose : bool, optional
        Печатать информацию о ходе решения
    
    Returns
    -------
    beta_opt : ndarray
        Оптимальные параметры [p_1(0), p_2(0)]
    info : dict
        Информация о сходимости
    """
    # Обертка для функции невязок с фиксированным alpha
    def residual_func(beta):
        return shooting_residual(beta, alpha, n_steps)
    
    # Решение методом Ньютона
    beta_opt, info = newton_solve_2d(
        residual_func, 
        beta0, 
        tol=1e-6, 
        max_iter=50,
        verbose=verbose
    )
    
    return beta_opt, info


def compute_control(x1, p2, t, alpha):
    """
    Вычисление управления u по текущему состоянию
    
    Parameters
    ----------
    x1, p2, t : float or ndarray
        Значения x_1, p_2 и времени
    alpha : float
        Параметр задачи
    
    Returns
    -------
    u : float or ndarray
        Значение управления
    """
    cos_term = np.cos(alpha * x1) + 2
    time_term = 1 + alpha * t**2
    return p2 * time_term / (2 * cos_term)


def compute_functional(t, y, alpha):
    """
    Вычисление значения исследуемого функционала
    Parameters
    ----------
    t : ndarray
        Временные точки
    y : ndarray
        Решение системы ОДУ, shape (n_points, 4)
    alpha : float
        Параметр задачи
    
    Returns
    -------
    J : float
        Значение функционала
    """
    x1 = y[:, 0]
    p2 = y[:, 3]
    
    # Вычисление управления в каждой точке
    u = compute_control(x1, p2, t, alpha)
    
    # Подынтегральное выражение
    cos_term = np.cos(alpha * x1) + 2
    time_term = 1 + alpha * t**2
    integrand = u**2 * cos_term / time_term
    
    # Интегрирование методом трапеций
    J = np.trapezoid(integrand, t)
    
    return J


def get_full_solution(alpha, beta, n_steps=1000):
    """
    Получение полного решения для заданных параметров
    
    Parameters
    ----------
    alpha : float
        Параметр задачи
    beta : array_like
        Параметры [p_1(0), p_2(0)]
    n_steps : int, optional
        Число шагов интегрирования
    
    Returns
    -------
    result : dict
        Словарь с решением, содержащий:
        - 't': временные точки
        - 'x1', 'x2', 'p1', 'p2': компоненты решения
        - 'u': управление
        - 'J': значение функционала
        - 'beta': параметры пристрелки
        - 'residuals': невязки граничных условий
    """
    # Начальные условия
    y0 = [0.0, 1.0, beta[0], beta[1]]
    
    # Интегрирование системы
    t, y = rk4_solve(ode_system, (0, 1), y0, n_steps, alpha)
    
    # Извлечение компонент
    x1 = y[:, 0]
    x2 = y[:, 1]
    p1 = y[:, 2]
    p2 = y[:, 3]
    
    # Вычисление управления
    u = compute_control(x1, p2, t, alpha)
    
    # Вычисление функционала
    J = compute_functional(t, y, alpha)
    
    # Вычисление невязок
    residuals = shooting_residual(beta, alpha, n_steps)
    
    return {
        't': t,
        'x1': x1,
        'x2': x2,
        'p1': p1,
        'p2': p2,
        'u': u,
        'J': J,
        'beta': beta,
        'residuals': residuals
    }


def validate_solution(result, alpha):
    """
    Проверка качества численного решения
    
    Parameters
    ----------
    result : dict
        Результат решения из get_full_solution
    alpha : float
        Параметр задачи
    """
    print("\nПроверка решения:")
    print("-" * 50)
    
    print("\nПроверка решения:")
    print("-" * 50)
    
    # Проверка граничных условий
    x1_0 = result['x1'][0]
    x2_0 = result['x2'][0]
    x1_1 = result['x1'][-1]
    x2_1 = result['x2'][-1]
    p1_1 = result['p1'][-1]
    
    print(f"Граничные условия:")
    print(f"  x_1(0) = {x1_0:.6e} (должно быть 0)")
    print(f"  x_2(0) = {x2_0:.6e} (должно быть 1)")
    print(f"  x_2(1) = {x2_1:.6e} (должно быть 0)")
    print(f"  x_1(1) = {x1_1:.6f} (свободно)")
    print(f"  p_1(1) = {p1_1:.6e} (должно быть 0)")
    
    # Норма невязок
    residual_norm = np.sqrt(result['residuals'][0]**2 + result['residuals'][1]**2)
    print(f"\nНорма невязок: {residual_norm:.6e}")
    
    if residual_norm > 1e-5:
        print("большая невязка")
    else:
        print("приемлимая невязка")
    
    # Свободные граничные значения
    p1_1 = result['p1'][-1]
    print(f"\nСвободные граничные значения:")
    print(f"  p_1(1) = {p1_1:.6f} (свободно)")

def plot_results(results, alphas):
    """
    Построение графиков решений для всех значений a
    
    Parameters
    ----------
    results : dict
        Словарь результатов для каждого a
    alphas : list
        Список значений a
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    
    for i, alpha in enumerate(alphas):
        if alpha not in results:
            continue
        
        result = results[alpha]
        t = result['t']
        x1 = result['x1']
        x2 = result['x2']
        
        # График x(t) и x'(t)
        axes[i].plot(t, x1, 'b-', linewidth=2, label='$x(t)$')
        axes[i].plot(t, x2, 'r--', linewidth=2, label='$\dot{x}(t)$')
        axes[i].axhline(y=0, color='k', linestyle=':', alpha=0.3)
        axes[i].grid(True, alpha=0.3)
        axes[i].set_xlabel('$t$', fontsize=12)
        axes[i].set_ylabel('Значение', fontsize=12)
        axes[i].set_title(f'$\\alpha = {alpha}$', fontsize=14)
        axes[i].legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig('trajectories.png', dpi=300, bbox_inches='tight')
    print(f"\n Графики сохранены в файл 'trajectories.png'")


if __name__ == '__main__':
    
    # Значения параметра a
    alphas = [0.0, 0.1, 1.0, 10.0]
    
    # Начальные приближения для каждого a
    # Подобраны эмпирически для обеспечения сходимости
    initial_guesses = {
        0.0:  [0.0, -3.0],
        0.1:  [0.0, -3.0],
        1.0:  [0.0, -2.5],
        10.0: [0.0, -2.0]
    }
    
    # Словарь для хранения результатов
    results = {}
    
    # Решение для каждого значения a
    for alpha in alphas:
        print(f"\n{'='*60}")
        print(f"Решение для a = {alpha}")
        print(f"{'='*60}")
        print(f"Начальное приближение: b_0 = {initial_guesses[alpha]}")
        
        # Решение краевой задачи методом стрельбы
        try:
            beta_opt, info = solve_bvp_shooting(
                alpha, 
                initial_guesses[alpha],
                n_steps=1000,
                verbose=True
            )
            
            if not info['converged']:
                print(f"Метод не сошелся за {info['iterations']} итераций")
                print(f"Финальная невязка: {info['residual']:.2e}")
            
            # Получение полного решения
            result = get_full_solution(alpha, beta_opt, n_steps=1000)
            
            # Валидация решения
            validate_solution(result, alpha)
            
            
            # Сохранение результата
            results[alpha] = result
            
        except Exception as e:
            print(f"\n✗ Ошибка при решении для a = {alpha}: {e}")
            import traceback
            traceback.print_exc()
    # Построение графиков
    if results:
        print(f"\n{'='*60}")
        print("Построение графиков...")
        print(f"{'='*60}")
        plot_results(results, alphas)
        
        # Сводная таблица
        print(f"\n{'='*60}")
        print("Сводная таблица результатов")
        print(f"{'='*60}")
        print(f"{'a':>6} {'p_1(0)':>12} {'p_2(0)':>12} {'J':>15} {'||F||':>12}")
        print("-" * 60)
        for alpha in alphas:
            if alpha in results:
                r = results[alpha]
                res_norm = np.sqrt(r['residuals'][0]**2 + r['residuals'][1]**2)
                print(f"{alpha:6.1f} {r['beta'][0]:12.6f} {r['beta'][1]:12.6f} "
                        f"{r['J']:15.10f} {res_norm:12.2e}")
    else:
        print("\n✗ Не удалось получить результаты ни для одного значения a")

    print(f"\n{'='*60}")
    print("Решение завершено")
    print(f"{'='*60}")


