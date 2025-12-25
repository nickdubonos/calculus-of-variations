"""
Продолжение по параметру от alpha = 1 до произвольного alpha

Использует гибридную стратегию с разными шагами на разных участках
"""

import numpy as np
import matplotlib.pyplot as plt
from solve import solve_bvp_shooting, get_full_solution


def generate_alpha_sequence(alpha_start, alpha_target):
    """
    Генерация последовательности значений alpha с гибридной стратегией
    
    [1, 2]: шаг 0.1
    [2, 5]: шаг 0.2
    [5, target]: шаг 0.5
    
    Parameters
    ----------
    alpha_start : float
        Начальное значение (обычно 1.0)
    alpha_target : float
        Целевое значение alpha
        
    Returns
    -------
    alphas : list
        Последовательность значений alpha
    """
    if alpha_target < alpha_start:
        raise ValueError(f"alpha_target ({alpha_target}) должно быть >= alpha_start ({alpha_start})")
    
    alphas = []
    alpha = alpha_start
    
    # Участок [1, 2]: мелкий шаг 0.1
    while alpha < min(2.0, alpha_target):
        alphas.append(alpha)
        alpha += 0.1
        alpha = round(alpha, 10)  # Избегаем ошибок округления
    
    # Участок [2, 5]: средний шаг 0.2
    if alpha < alpha_target:
        while alpha < min(5.0, alpha_target):
            alphas.append(alpha)
            alpha += 0.2
            alpha = round(alpha, 10)
    
    # Участок [5, target]: крупный шаг 0.5
    if alpha < alpha_target:
        while alpha < alpha_target:
            alphas.append(alpha)
            alpha += 0.5
            alpha = round(alpha, 10)
    
    # Добавляем целевое значение, если его еще нет
    if len(alphas) == 0 or abs(alphas[-1] - alpha_target) > 1e-9:
        alphas.append(alpha_target)
    
    return alphas


def continuation_to_alpha(alpha_target, beta_start, verbose=True):
    """
    Продолжение по параметру от alpha=1 до заданного alpha
    
    Parameters
    ----------
    alpha_target : float
        Целевое значение alpha
    beta_start : array_like
        Начальное приближение для alpha=1
    verbose : bool
        Выводить ли подробную информацию
        
    Returns
    -------
    beta_final : ndarray
        Найденное начальное приближение для alpha_target
    all_results : list
        Результаты для всех промежуточных alpha
    success : bool
        Успешно ли найдено решение
    """
    # Генерируем последовательность alpha
    alphas = generate_alpha_sequence(1.0, alpha_target)
    
    if verbose:
        print(f"\nПродолжение по параметру: alpha = 1.0 → {alpha_target}")
        print(f"Количество промежуточных шагов: {len(alphas)}")
        print(f"Последовательность: {alphas[:5]}{'...' if len(alphas) > 5 else ''}")
        print()
        print(f"{'a':>6} {'b1':>12} {'b2':>12} {'||F||':>12} {'Итер':>6} {'Статус':>8}")
        print("-" * 62)
    
    results = []
    beta_current = beta_start
    
    for i, a in enumerate(alphas):
        # Решаем задачу для текущего alpha
        beta_opt, info = solve_bvp_shooting(a, beta_current, verbose=False)
        
        if info['converged']:
            # Успех - получаем полное решение
            solution = get_full_solution(a, beta_opt)
            res_norm = np.sqrt(solution['residuals'][0]**2 + solution['residuals'][1]**2)
            
            results.append({
                'a': a,
                'beta': beta_opt,
                'residual': res_norm,
                'iterations': info['iterations'],
                'solution': solution,
                'converged': True
            })
            
            # Обновляем начальное приближение для следующего шага
            beta_current = beta_opt
            
            if verbose:
                print(f"{a:6.3f} {beta_opt[0]:12.6f} {beta_opt[1]:12.6f} "
                      f"{res_norm:12.2e} {info['iterations']:6d}      ОК")
        else:
            # Не сошлось
            results.append({
                'a': a,
                'beta': [np.nan, np.nan],
                'residual': info['residual'] if not np.isnan(info['residual']) else np.inf,
                'iterations': info['iterations'],
                'solution': None,
                'converged': False
            })
            
            if verbose:
                print(f"{a:6.3f} {'---':>12} {'---':>12} "
                      f"{info['residual']:12.2e} {info['iterations']:6d}    ОШИБКА")
                print(f"\nПродолжение прервано на alpha = {a}")
            
            return None, results, False
    
    # Успех - вернуть найденное приближение для целевого alpha
    return beta_current, results, True


def plot_continuation(results):
    """
    Визуализация результатов продолжения
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Извлекаем данные
    alphas = [r['a'] for r in results if r['converged']]
    betas = np.array([r['beta'] for r in results if r['converged']])
    residuals = [r['residual'] for r in results if r['converged']]
    iterations = [r['iterations'] for r in results if r['converged']]
    
    # 1. Параметры пристрелки
    axes[0, 0].plot(alphas, betas[:, 0], 'bo-', label='b1 = p1(0)', markersize=4)
    axes[0, 0].plot(alphas, betas[:, 1], 'rs-', label='b2 = p2(0)', markersize=4)
    axes[0, 0].set_xlabel('α', fontsize=12)
    axes[0, 0].set_ylabel('Параметры', fontsize=12)
    axes[0, 0].set_title('Параметры пристрелки', fontsize=13)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Норма невязки
    axes[0, 1].semilogy(alphas, residuals, 'go-', markersize=4)
    axes[0, 1].axhline(y=1e-6, color='r', linestyle='--', label='Допуск 1e-6')
    axes[0, 1].set_xlabel('α', fontsize=12)
    axes[0, 1].set_ylabel('||F||', fontsize=12)
    axes[0, 1].set_title('Норма невязки', fontsize=13)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Число итераций
    axes[1, 0].plot(alphas, iterations, 'mo-', markersize=4)
    axes[1, 0].set_xlabel('α', fontsize=12)
    axes[1, 0].set_ylabel('Число итераций', fontsize=12)
    axes[1, 0].set_title('Сходимость метода Ньютона', fontsize=13)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Траектории для нескольких alpha
    # Выбираем индексы так, чтобы ОБЯЗАТЕЛЬНО включить последний
    n_plots = min(6, len(results))  # Максимум 6 траекторий
    
    if n_plots == 1:
        # Только одно решение
        indices_to_plot = [len(results) - 1]
    else:
        # Равномерно распределяем + обязательно последний
        step = max(1, (len(results) - 1) // (n_plots - 1))
        indices_to_plot = list(range(0, len(results), step))
        
        # Убедимся, что последний индекс включен
        if indices_to_plot[-1] != len(results) - 1:
            indices_to_plot[-1] = len(results) - 1
    
    # Генерируем цвета
    colors = plt.cm.viridis(np.linspace(0, 1, len(indices_to_plot)))
    
    for i, idx in enumerate(indices_to_plot):
        if results[idx]['converged']:
            sol = results[idx]['solution']
            # Выделяем последнее решение (target_alpha) жирной линией
            linewidth = 2.5 if idx == len(results) - 1 else 1.5
            linestyle = '-' if idx == len(results) - 1 else '--'
            
            axes[1, 1].plot(sol['t'], sol['x1'], 
                          color=colors[i], 
                          linewidth=linewidth,
                          linestyle=linestyle,
                          label=f"α = {results[idx]['a']:.2f}")
    
    axes[1, 1].set_xlabel('t', fontsize=12)
    axes[1, 1].set_ylabel('x(t)', fontsize=12)
    axes[1, 1].set_title('Траектории x(t)', fontsize=13)
    axes[1, 1].legend(fontsize=9)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('continuation_advanced.png', dpi=300)
    print(f"\nГрафики сохранены в 'continuation_advanced.png'")

if __name__ == '__main__':
    print("=" * 70)
    print("Продолжение по параметру для произвольного alpha")
    print("=" * 70)
    
    # Целевое значение alpha (можно изменить)
    alpha_target = 5
    
    # Начальное приближение для alpha = 1
    print("\nШаг 1: Поиск начального решения для α = 1.0")
    beta_init = [0.0, -2.0]
    beta_1, info_1 = solve_bvp_shooting(1.0, beta_init, verbose=False)
    
    if not info_1['converged']:
        print("ОШИБКА: Не сошлось для α = 1.0")
        print("Попробуйте другое начальное приближение")
        exit(1)
    
    print(f"ОК: b1 = {beta_1[0]:.6f}, b2 = {beta_1[1]:.6f}")
    
    # Продолжение по параметру
    print(f"\nШаг 2: Продолжение до α = {alpha_target}")
    beta_final, all_results, success = continuation_to_alpha(
        alpha_target, 
        beta_1, 
        verbose=True
    )
    
    if success:
        print("\n" + "=" * 70)
        print("УСПЕХ!")
        print("=" * 70)
        print(f"\nНайдено начальное приближение для α = {alpha_target}:")
        print(f"  b1 = {beta_final[0]:.8f}")
        print(f"  b2 = {beta_final[1]:.8f}")
        
        # Финальное решение
        print(f"\nПроверка: решение для α = {alpha_target}")
        final_solution = get_full_solution(alpha_target, beta_final)
        print(f"  J = {final_solution['J']:.10f}")
        print(f"  x(1) = {final_solution['x1'][-1]:.6e}")
        print(f"  x'(1) = {final_solution['x2'][-1]:.6e}")
        print(f"  p1(1) = {final_solution['p1'][-1]:.6e}")
        
        # Статистика
        n_steps = len(all_results)
        total_iterations = sum(r['iterations'] for r in all_results if r['converged'])
        avg_iterations = total_iterations / n_steps
        
        print(f"\nСтатистика продолжения:")
        print(f"  Всего шагов: {n_steps}")
        print(f"  Всего итераций метода Ньютона: {total_iterations}")
        print(f"  Среднее число итераций на шаг: {avg_iterations:.1f}")
        
        # Построение графиков
        print("\nШаг 3: Построение графиков")
        plot_continuation(all_results)
        
    else:
        print("\n" + "=" * 70)
        print("НЕУДАЧА: Продолжение прервано")
        print("=" * 70)
    
    print("\n" + "=" * 70)
    print("Программа завершена")
    print("=" * 70)
