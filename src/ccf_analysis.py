import numpy as np
import matplotlib.pyplot as plt
import os
import itertools
import pandas as pd

def calculate_ccf(series1, series2, max_lag=12, adjusted=True):
    """
    Расчёт кросс-корреляционной функции между двумя рядами.

    Параметры:
    -----------
    series1, series2 : array-like
        Временные ряды (должны быть стационарными).
    max_lag : int
        Максимальный лаг для расчёта (положительный и отрицательный).
    adjusted : bool
        Если True, применяется поправка на конечную выборку (деление на n - |k|).

    Возвращает:
    --------
    lags : array of int
        Значения лагов от -max_lag до +max_lag.
    ccf_values : array
        Кросс-корреляция на каждом лаге.
    """
    n = len(series1)
    if len(series2) != n:
        raise ValueError("Ряды должны быть одинаковой длины")

    # Центрирование
    x = series1 - np.mean(series1)
    y = series2 - np.mean(series2)
    std_x = np.std(x, ddof=1)
    std_y = np.std(y, ddof=1)

    lags = np.arange(-max_lag, max_lag + 1)
    ccf_vals = np.zeros(len(lags))

    for i, k in enumerate(lags):
        if k >= 0:
            cov = np.sum(x[k:] * y[:n-k]) / (n - k)
        else:
            cov = np.sum(x[:n+k] * y[-k:]) / (n + k)
        ccf_vals[i] = cov / (std_x * std_y)
    return lags, ccf_vals


def plot_ccf(lags, ccf_vals, title='Кросс-корреляционная функция', 
             conf_level=0.95, ax=None):
    """
    Построение графика кросс-корреляционной функции с доверительными интервалами.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 5))

    ax.stem(lags, ccf_vals, basefmt=" ", use_line_collection=True)
    ax.axhline(0, color='black', linewidth=0.5)
    ax.set_xlabel('Лаг (месяцы)')
    ax.set_ylabel('Кросс-корреляция')
    ax.grid(True, alpha=0.3)
    return ax


def ccf_analysis(series1, series2, max_lag=12,
                 save_path=None, show_plot=True):
    """
    Выполнение анализа кросс-корреляции и построение графика.
    Возвращает фигуру, лаги и значения CCF.
    """
    lags, ccf_vals = calculate_ccf(series1, series2, max_lag)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.stem(lags, ccf_vals, basefmt=" ", linefmt='C0-', markerfmt='C0o')
    ax.axhline(0, color='black', linewidth=0.5)

    # Доверительные интервалы: ± 1.96/√(n-|лаг|)
    n = len(series1)
    conf = 1.96 / np.sqrt(n - np.abs(lags))

    # Заштрихуем доверительную область
    ax.fill_between(lags, -conf, conf, alpha=0.1, color='gray', label='95% ДИ')

    ax.set_xlabel('Лаг (месяцы)')
    ax.set_ylabel('Кросс-корреляция')
    ax.grid(True, alpha=0.3)
    ax.legend()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    # Поиск значимых лагов
    sig_positive = lags[ccf_vals > conf]
    sig_negative = lags[ccf_vals < -conf]
    print("\nЗначимые лаги (вне 95% ДИ):")
    if len(sig_positive) > 0:
        print(f"Положительные: {sig_positive}")
    if len(sig_negative) > 0:
        print(f"Отрицательные: {sig_negative}")

    return fig, lags, ccf_vals


def compute_all_ccf(returns_df, max_lag=24, output_dir='results/ccf'):
    """
    Вычисляет CCF для всех пар индексов в returns_df.
    Сохраняет графики в output_dir и возвращает сводку значимых лагов.
    """
    os.makedirs(output_dir, exist_ok=True)
    indices = returns_df.columns.tolist()
    pairs = list(itertools.combinations(indices, 2))

    summary = []

    for idx1, idx2 in pairs:
        print(f"\n========== {idx1} vs {idx2} ==========")
        series1 = returns_df[idx1].values
        series2 = returns_df[idx2].values

        save_path = os.path.join(output_dir, f"ccf_{idx1}_{idx2}.png")
        fig, lags, ccf_vals = ccf_analysis(series1, series2, max_lag=max_lag,
                                            save_path=save_path, show_plot=False)

        # Собираем значимые лаги
        n = len(series1)
        conf = 1.96 / np.sqrt(n - np.abs(lags))
        sig_positive = lags[ccf_vals > conf].tolist()
        sig_negative = lags[ccf_vals < -conf].tolist()

        summary.append({
            'pair': f"{idx1}_{idx2}",
            'idx1': idx1,
            'idx2': idx2,
            'sig_pos': sig_positive,
            'sig_neg': sig_negative
        })

        # Сохраним также числовые значения CCF
        ccf_df = pd.DataFrame({'lag': lags, 'ccf': ccf_vals})
        ccf_df.to_csv(os.path.join(output_dir, f"ccf_{idx1}_{idx2}.csv"), index=False)

    # Сохраняем сводку
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(os.path.join(output_dir, 'ccf_summary.csv'), index=False)

    print(f"\nРезультаты сохранены в {output_dir}")
    return summary


if __name__ == "__main__":
    # Пример использования: загружаем данные и считаем CCF для всех пар
    from src.data_processor import DataProcessor

    # Загружаем данные (параметры можно настроить под свои файлы)
    df = DataProcessor.load_market_indices(
        folder_path='data',
        file_pattern='*_monthly.csv',
        returns_type='log'
    )

    # Вычисляем CCF для всех пар с лагом до 24 месяцев
    summary = compute_all_ccf(df, max_lag=24, output_dir='results/ccf')

    # Выводим сводку
    print("\nСводка значимых лагов:")
    for item in summary:
        print(f"{item['pair']}: pos={item['sig_pos']}, neg={item['sig_neg']}")
