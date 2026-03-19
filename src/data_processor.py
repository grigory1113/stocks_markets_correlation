import pandas as pd
import numpy as np
from arch import arch_model
from scipy.stats import t, norm
import matplotlib.pyplot as plt
import glob
import os

class DataProcessor:
    """Обработка данных для анализа рубля и инфляции, а также фондовых индексов."""

    @staticmethod
    def estimate_x_variance(x_raw, method='garch', model_params=None):
        """
        Оценка дисперсии ряда x (изменения рубля).
        Методы: 'garch', 'rolling', 'ewma'.
        """
        if method == 'garch':
            if model_params is None:
                model_params = {'p': 1, 'q': 0, 'mean': 'constant', 'dist': 'normal'}
            model = arch_model(x_raw.flatten(), 
                              vol='Garch', 
                              p=model_params.get('p', 1), 
                              q=model_params.get('q', 0), 
                              mean='constant', 
                              dist=model_params.get('dist', 'normal'))
            res = model.fit(disp='off')
            x_variance = res.conditional_volatility ** 2
            return x_variance, {'model': res}
        elif method == 'rolling':
            if model_params is None:
                model_params = {'window': 20}
            window = model_params.get('window', 20)
            x_variance = pd.Series(x_raw.flatten()).rolling(window=window).var().values
            if len(x_variance) > window:
                x_variance[:window] = x_variance[window]
            else:
                x_variance[:] = np.var(x_raw.flatten())
            return x_variance, {}
        elif method == 'ewma':
            if model_params is None:
                model_params = {'alpha': 0.06}
            alpha = model_params.get('alpha', 0.06)
            squared_returns = x_raw.flatten() ** 2
            n = len(squared_returns)
            ewma_variance = np.zeros(n)
            ewma_variance[0] = np.var(x_raw[:min(10, n)])
            for i in range(1, n):
                ewma_variance[i] = (1 - alpha) * ewma_variance[i-1] + alpha * squared_returns[i]
            return ewma_variance, {}
        else:
            raise ValueError(f"Неизвестный метод: {method}")

    @staticmethod
    def estimate_garch_t_model(returns):
        """
        Оценка GARCH-t модели и возврат преобразованных в равномерное распределение данных.
        """
        am = arch_model(returns, dist='t', vol='Garch', p=1, q=1)
        res = am.fit(disp='off', show_warning=False)
        mu = res.params['mu']
        nu = res.params['nu']
        est_r = returns - mu
        h = res.conditional_volatility
        std_res = est_r / h
        udata = t.cdf(std_res, nu)
        return udata, res

    @staticmethod
    def calculate_rolling_correlation(z, x_raw, window=30):
        """
        Расчёт скользящей корреляции между двумя рядами.
        """
        n = len(z)
        correlations = []
        for i in range(n - window):
            corr = np.corrcoef(z[i:i+window].flatten(), 
                              x_raw[i:i+window].flatten())[0, 1]
            correlations.append(corr)
        padding = window // 2
        correlations = [correlations[0]] * padding + correlations + [correlations[-1]] * padding
        return np.array(correlations[:n])

    @staticmethod
    def plot_raw_data(data, price1_key, price2_key,
                    growth1_key, growth2_key,
                    label1, label2,
                    legend_fontsize=10):
        """
        Построение графиков исходных данных (цены и темпы прироста).
        """
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))

        # --- Верхний график: уровни ---
        ax1 = axes[0]
        line1 = ax1.plot(data['dates'], data[price1_key], label=label1, alpha=0.7)[0]
        ax1.set_ylabel('Инфляция, %')
        ax1.grid(True, alpha=0.3)
        ax1.set_title('Значения показателей')

        ax2 = ax1.twinx()
        line2 = ax2.plot(data['dates'], data[price2_key], label=label2, color='red', alpha=0.7)[0]
        ax2.set_ylabel('Курс USD/RUB')

        # Объединённая легенда для обеих осей (размещаем слева сверху)
        lines = [line1, line2]
        labels = [label1, label2]
        ax1.legend(lines, labels, loc='upper left', fontsize=legend_fontsize, frameon=True)

        # Темпы прироста
        axes[1].plot(data['dates'], data[growth1_key], label=f'{label1}', alpha=0.7)
        axes[1].plot(data['dates'], data[growth2_key], label=f'{label2}', alpha=0.7)
        axes[1].set_ylabel('Изменение, %')
        axes[1].set_xlabel('Дата')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[1].set_title('Процентные изменения показателей')

        plt.tight_layout()
        return fig

    @staticmethod
    def load_market_indices(folder_path='data', file_pattern='*_monthly.csv',
                            date_col=None, price_col=None, returns_type='log'):
        """
        Загружает все CSV-файлы из папки, соответствующие шаблону,
        извлекает цену закрытия и вычисляет доходности.
        Предполагается, что в каждом файле первый столбец - дата, второй - цена (или указаны явно).
        Возвращает DataFrame с датами в индексе и колонками-именами индексов (без расширения).
        """
        # Поиск файлов
        search_path = os.path.join(folder_path, file_pattern)
        files = glob.glob(search_path)
        if not files:
            raise FileNotFoundError(f"Файлы не найдены по шаблону: {search_path}")

        df_combined = None
        for file in files:
            # Имя индекса - имя файла без суффикса _monthly.csv и пути
            base = os.path.basename(file)
            name = base.replace('_monthly.csv', '').replace('.csv', '')
            
            # Чтение CSV
            df = pd.read_csv(file)
            
            # Определение колонок
            if date_col is None:
                date_col = df.columns[0]
            if price_col is None:
                # Ищем колонку, похожую на цену: 'Close', 'Price', 'value', или вторая колонка
                candidates = ['Close', 'close', 'PRICE', 'Price', 'price', 'Value', 'value']
                found = None
                for col in candidates:
                    if col in df.columns:
                        found = col
                        break
                if found is None:
                    # Если не нашли, берём вторую колонку
                    price_col = df.columns[1]
                else:
                    price_col = found
            
            # Оставляем нужные колонки, удаляем пропуски
            df = df[[date_col, price_col]].dropna()
            # Преобразование даты с явным форматом
            try:
                # Сначала пробуем заданный формат (по умолчанию день.месяц.год)
                df[date_col] = pd.to_datetime(df[date_col], format='%d.%m.%Y', errors='raise')
            except:
                # Если не получается, пробуем стандартные методы
                try:
                    df[date_col] = pd.to_datetime(df[date_col])
                except:
                    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True)
            
            df = df.sort_values(date_col).set_index(date_col)
            df.columns = [name]  # переименовываем колонку с ценой в имя индекса
            
            # Вычисление доходностей
            if returns_type == 'log':
                returns = np.log(df[name] / df[name].shift(1)) * 100
            else:  # 'pct'
                returns = df[name].pct_change() * 100
            returns = returns.dropna()
            returns.name = name
            
            # Объединение с общим DataFrame
            if df_combined is None:
                df_combined = returns.to_frame()
            else:
                df_combined = df_combined.join(returns, how='inner')
        
        if df_combined is None or df_combined.empty:
            raise ValueError("Не удалось загрузить данные ни по одному индексу.")
        print(df_combined.head(10))

        
        return df_combined
