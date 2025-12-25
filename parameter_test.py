

import numpy as np
import matplotlib.pyplot as plt
from solve import solve_bvp_shooting, get_full_solution


def test_continuation(alphas, beta_start):
    """
    Тест продолжения для списка значений a
    """
    results = []
    beta_current = beta_start
    
    print(f"{'a':>6} {'b1':>12} {'b2':>12} {'||F||':>12} {'Итер':>6} {'Статус':>8}")
    print("-" * 62)
    
    for a in alphas:
        # Решаем задачу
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
            
            # Используем найденное решение как начальное для следующего
            beta_current = beta_opt
            
            print(f"{a:6.3f} {beta_opt[0]:12.6f} {beta_opt[1]:12.6f} "
                  f"{res_norm:12.2e} {info['iterations']:6d}      ОК")
        else:
            # Не сошлось
            results.append({
                'a': a,
                'beta': [np.nan, np.nan],
                'residual': info['residual'],
                'iterations': info['iterations'],
                'solution': None,
                'converged': False
            })
            
            print(f"{a:6.3f} {'---':>12} {'---':>12} "
                  f"{info['residual']:12.2e} {info['iterations']:6d}    ОШИБКА")
    
    return results


def plot_results(results):
    """
    Построение 4 графиков
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Извлекаем данные
    alphas = [r['a'] for r in results if r['converged']]
    betas = np.array([r['beta'] for r in results if r['converged']])
    residuals = [r['residual'] for r in results if r['converged']]
    
    # 1. Параметры b1 и b2
    axes[0, 0].plot(alphas, betas[:, 0], 'bo-', label='b1 = p1(0)', markersize=8)
    axes[0, 0].plot(alphas, betas[:, 1], 'rs-', label='b2 = p2(0)', markersize=8)
    axes[0, 0].set_xlabel('a', fontsize=12)
    axes[0, 0].set_ylabel('Параметры', fontsize=12)
    axes[0, 0].set_title('Параметры пристрелки', fontsize=13)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Норма невязки
    axes[0, 1].semilogy(alphas, residuals, 'go-', markersize=8)
    axes[0, 1].axhline(y=1e-6, color='r', linestyle='--', label='Допуск 1e-6')
    axes[0, 1].set_xlabel('a', fontsize=12)
    axes[0, 1].set_ylabel('||F||', fontsize=12)
    axes[0, 1].set_title('Норма невязки', fontsize=13)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Траектории x(t)
    colors = ['b', 'g', 'r', 'purple']
    for i, r in enumerate(results):
        if r['converged']:
            sol = r['solution']
            axes[1, 0].plot(sol['t'], sol['x1'], 
                          color=colors[i % len(colors)], 
                          linewidth=2, 
                          label=f"a = {r['a']:.3f}")
    
    axes[1, 0].set_xlabel('t', fontsize=12)
    axes[1, 0].set_ylabel('x(t)', fontsize=12)
    axes[1, 0].set_title('Траектории x(t)', fontsize=13)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Производные x'(t)
    for i, r in enumerate(results):
        if r['converged']:
            sol = r['solution']
            axes[1, 1].plot(sol['t'], sol['x2'], 
                          color=colors[i % len(colors)], 
                          linewidth=2, 
                          label=f"a = {r['a']:.3f}")
    
    axes[1, 1].axhline(y=0, color='k', linestyle=':', alpha=0.3)
    axes[1, 1].set_xlabel('t', fontsize=12)
    axes[1, 1].set_ylabel("x'(t)", fontsize=12)
    axes[1, 1].set_title("Производные x'(t)", fontsize=13)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('continuation_test.png', dpi=300)
    print(f"\nГрафики сохранены в 'continuation_test.png'")


if __name__ == '__main__':
    print("=" * 62)
    print("Тест продолжения по параметру")
    print("=" * 62)
    
    # Значения a для тестирования
    alphas = [1, 1.033, 1.067, 1.1]
    
    # Находим начальное решение для a = 1.0
    print("\nШаг 1: Решение для a = 1.0")
    beta_init = [0.0, -2]
    beta_1, info_1 = solve_bvp_shooting(1, beta_init, verbose=False)
    
    if not info_1['converged']:
        print("Не сошлось для a = 1.0")
        exit(1)
    
    print(f"ОК: b1 = {beta_1[0]:.6f}, b2 = {beta_1[1]:.6f}")
    
    # Продолжение по параметру
    print("\nШаг 2: Продолжение по параметру")
    print()
    
    results = test_continuation(alphas, beta_1)
    
    # Статистика
    n_success = sum(1 for r in results if r['converged'])
    print(f"\nСошлось: {n_success}/{len(alphas)}")
    
    # Детали для каждого a
    print("\nДетали:")
    for r in results:
        if r['converged']:
            sol = r['solution']
            print(f"  a = {r['a']:.3f}: J = {sol['J']:.8f}, "
                  f"x(1) = {sol['x1'][-1]:.6e}, x'(1) = {sol['x2'][-1]:.6e}")
    
    # Графики
    if n_success > 0:
        print("\nШаг 3: Построение графиков")
        plot_results(results)
    
    print("\n" + "=" * 62)
    print("Готово!")
    print("=" * 62)
