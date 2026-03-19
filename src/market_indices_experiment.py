import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import json
import itertools
from datetime import datetime

from src.config_market_indices import MarketIndicesConfig
from src.data_processor import DataProcessor
from tvp_correlation.main import Model
from src.utils.dcc_garch import DCCGARCH
from src.ccf_analysis import calculate_ccf  # предполагаем, что функция доступна

class MarketIndicesExperiment:
    """
    Эксперимент по анализу попарных корреляций между фондовыми индексами.
    Для каждой пары рассчитываются:
      - TVP-корреляция (предложенный алгоритм)
      - DCC-GARCH корреляция (t-копула)
      - скользящая корреляция
      - кросс-корреляционная функция (CCF)
    """

    def __init__(self, config):
        self.config = config
        self.returns_df = None          # DataFrame с доходностями всех индексов
        self.dates = None                # индекс дат

    def load_data(self):
        """Загрузка доходностей всех индексов из папки."""
        print("Загрузка данных для индексов...")
        self.returns_df = DataProcessor.load_market_indices(
            folder_path=self.config.DATA_FOLDER,
            file_pattern=self.config.FILE_PATTERN,
            date_col=self.config.DATE_COL,
            price_col=self.config.PRICE_COL,
            returns_type=self.config.RETURNS_TYPE
        )
        self.dates = self.returns_df.index
        indices = list(self.returns_df.columns)
        print(f"Загружено индексов: {indices}")
        print(f"Период: {self.dates[0]} - {self.dates[-1]}, наблюдений: {len(self.dates)}")
        return self.returns_df

    def _get_tvp_params(self):
        """Подготовка параметров для TVP-модели из конфига."""
        prior = self.config.PriorParams
        return {
            'num_iters': self.config.MCMC_ITERATIONS,
            'burn_in': int(self.config.BURN_IN_RATIO * self.config.MCMC_ITERATIONS),
            'mu0': prior.mu0,
            'sigma_init': prior.sigma_init,
            'sigma2_eta_init': prior.sigma2_eta_init,
            'gamma_init': prior.gamma_init,
            'phi_init': prior.phi_init,
            'sample_phi': prior.sample_phi,
            'sample_gamma': prior.sample_gamma,
            'alpha_phi0': prior.alpha_phi0,
            'beta_phi0': prior.beta_phi0,
            'nu0_sigma2_eta': prior.nu0_sigma2_eta,
            'V0_sigma2_eta': prior.V0_sigma2_eta,
            'gamma_0': prior.gamma_0,
            'V0_gamma': prior.V0_gamma,
            'seed': 42
        }

    def run_for_pair(self, idx1, idx2):
        """
        Выполнить полный анализ для одной пары индексов.
        Возвращает словарь с результатами.
        """
        print(f"\n--- Анализ пары: {idx1} & {idx2} ---")
        
        # Извлечение рядов
        z = self.returns_df[idx1].values.reshape(-1, 1)   # зависимая переменная
        x_raw = self.returns_df[idx2].values.reshape(-1, 1)  # регрессор
        n = len(z)
        # Добавление константы в матрицу X
        x = np.concatenate([np.ones((n, 1)), x_raw], axis=1)

        # Оценка дисперсии x (нужна для TVP-корреляции)
        x_variance, _ = DataProcessor.estimate_x_variance(
            x_raw,
            method=self.config.ESTIMATE_X_VARIANCE_METHOD,
            model_params=self.config.GARCH_PARAMS
        )

        # --- TVP-алгоритм ---
        print("  Запуск TVP-алгоритма...")
        tvp_params = self._get_tvp_params()
        tvp_model = Model(**tvp_params)
        tvp_results_raw = tvp_model.run(z=z, x=x, progress_bar=False)
        tvp_corr, tvp_low, tvp_up = tvp_model.compute_correlation(
            results=tvp_results_raw,
            burn_in=tvp_params['burn_in'],
            x_variance=x_variance
        )

        # --- DCC-GARCH ---
        print("  Запуск DCC-GARCH...")
        rets_pair = pd.DataFrame({idx1: z.flatten(), idx2: x_raw.flatten()}, index=self.dates)
        dcc = DCCGARCH()
        dcc_results = dcc.fit_both_models(rets_pair)
        dcc_corr = dcc_results['t_copula']['dcc_corr'][:n]  # обрезаем до длины n

        # --- Скользящая корреляция ---
        print("  Расчёт скользящей корреляции...")
        rolling_corr = DataProcessor.calculate_rolling_correlation(
            z, x_raw, window=self.config.ROLLING_WINDOW
        )

        # --- Кросс-корреляционная функция ---
        print("  Расчёт CCF...")
        lags, ccf_vals = calculate_ccf(z.flatten(), x_raw.flatten(), max_lag=24)

        return {
            'pair': (idx1, idx2),
            'tvp_corr': tvp_corr,
            'tvp_low': tvp_low,
            'tvp_up': tvp_up,
            'dcc_corr': dcc_corr,
            'rolling_corr': rolling_corr,
            'ccf_lags': lags,
            'ccf_vals': ccf_vals,
            'dcc_model': dcc_results   # на всякий случай
        }

    def run_all_pairs(self):
        """Запуск для всех уникальных пар индексов."""
        indices = self.returns_df.columns.tolist()
        pairs = list(itertools.combinations(indices, 2))
        results = {}
        for idx1, idx2 in pairs:
            res = self.run_for_pair(idx1, idx2)
            pair_key = f"{idx1}_{idx2}"
            results[pair_key] = res
        return results

    def plot_pair_results(self, pair_results, save_dir='results/market_indices'):
        """
        Построить график доходностей и корреляций для одной пары.
        """
        idx1, idx2 = pair_results['pair']
        fig, axes = plt.subplots(2, 1, figsize=(15, 10))
        
        # Верхний график: доходности
        ax1 = axes[0]
        print(self.dates)
        print(self.returns_df[idx1])
        ax1.plot(self.dates, self.returns_df[idx1], label=idx1, alpha=0.7, linewidth=1)
        ax1.plot(self.dates, self.returns_df[idx2], label=idx2, alpha=0.7, linewidth=1)
        ax1.set_ylabel('Доходность, %')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)
        ax1.set_title(f'Доходности {idx1} и {idx2}')

        # Нижний график: корреляции
        ax2 = axes[1]
        ax2.plot(self.dates, pair_results['tvp_corr'], label='TVP', 
                 color=self.config.COLORS['tvp'], linewidth=2)
        ax2.fill_between(self.dates, pair_results['tvp_low'], pair_results['tvp_up'],
                         alpha=0.2, color=self.config.COLORS['ci'], label='95% ДИ TVP')
        ax2.plot(self.dates, pair_results['dcc_corr'], label='DCC-GARCH (t-копула)',
                 color=self.config.COLORS['dcc'], linestyle='--', linewidth=1.5)
        ax2.plot(self.dates, pair_results['rolling_corr'], 
                 label=f'Скользящее окно ({self.config.ROLLING_WINDOW} мес.)',
                 color=self.config.COLORS['rolling'], linestyle=':', linewidth=1.5)

        ax2.set_ylabel('Корреляция')
        ax2.set_xlabel('Дата')
        ax2.legend(loc='upper right')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(-1.1, 1.1)
        ax2.axhline(0, color='black', linewidth=0.5, alpha=0.5)
        ax2.set_title(f'Корреляция между {idx1} и {idx2}')

        plt.tight_layout()

        # Сохранение
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{idx1}_{idx2}_corr.png")
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return fig

    def plot_ccf(self, pair_results, save_dir='results/market_indices'):
        """
        Построить график CCF для пары.
        """
        idx1, idx2 = pair_results['pair']
        lags = pair_results['ccf_lags']
        ccf_vals = pair_results['ccf_vals']
        n = len(self.returns_df)
        conf = 1.96 / np.sqrt(n - np.abs(lags))  # простой доверительный интервал

        fig, ax = plt.subplots(figsize=(10,5))
        ax.stem(lags, ccf_vals, basefmt=" ", linefmt='C0-', markerfmt='C0o')
        ax.axhline(0, color='black', linewidth=0.5)
        ax.plot(lags, conf, 'r--', alpha=0.7, label='95% ДИ')
        ax.plot(lags, -conf, 'r--', alpha=0.7)
        ax.set_xlabel('Лаг (месяцы)')
        ax.set_ylabel('Кросс-корреляция')
        ax.set_title(f'CCF: {idx1} vs {idx2}')
        ax.grid(True, alpha=0.3)
        ax.legend()

        plt.tight_layout()
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f"{idx1}_{idx2}_ccf.png")
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        return fig

    def save_results(self, all_results, save_dir='results/market_indices'):
        """
        Сохранить числовые результаты в CSV и JSON.
        """
        data_dir = os.path.join(save_dir, 'data')
        os.makedirs(data_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        for pair_key, res in all_results.items():
            idx1, idx2 = res['pair']
            # Корреляции
            df_corr = pd.DataFrame({
                'date': self.dates,
                'tvp_corr': res['tvp_corr'],
                'tvp_lower': res['tvp_low'],
                'tvp_upper': res['tvp_up'],
                'dcc_corr': res['dcc_corr'],
                'rolling_corr': res['rolling_corr']
            })
            df_corr.to_csv(os.path.join(data_dir, f"{idx1}_{idx2}_corr_{timestamp}.csv"), index=False)

            # CCF
            df_ccf = pd.DataFrame({
                'lag': res['ccf_lags'],
                'ccf': res['ccf_vals']
            })
            df_ccf.to_csv(os.path.join(data_dir, f"{idx1}_{idx2}_ccf_{timestamp}.csv"), index=False)

        # Сохраним также общую информацию
        info = {
            'indices': list(self.returns_df.columns),
            'period_start': str(self.dates[0]),
            'period_end': str(self.dates[-1]),
            'n_obs': len(self.dates),
            'config': {
                'returns_type': self.config.RETURNS_TYPE,
                'rolling_window': self.config.ROLLING_WINDOW,
                'estimate_x_variance_method': self.config.ESTIMATE_X_VARIANCE_METHOD,
                'garch_params': self.config.GARCH_PARAMS
            }
        }
        with open(os.path.join(data_dir, f'experiment_info_{timestamp}.json'), 'w', encoding='utf-8') as f:
            json.dump(info, f, indent=2, ensure_ascii=False)

        print(f"\nРезультаты сохранены в {data_dir}")

    def run_full_experiment(self):
        """Запуск полного эксперимента."""
        print("=" * 70)
        print("ЭКСПЕРИМЕНТ: ПОПАРНЫЕ КОРРЕЛЯЦИИ ФОНДОВЫХ ИНДЕКСОВ")
        print("=" * 70)

        # 1. Загрузка данных
        self.load_data()

        # 2. Запуск для всех пар
        all_results = self.run_all_pairs()

        # 3. Построение графиков для каждой пары
        for pair_key, res in all_results.items():
            self.plot_pair_results(res)
            self.plot_ccf(res)

        # 4. Сохранение результатов
        self.save_results(all_results)

        print("\n" + "=" * 70)
        print("ЭКСПЕРИМЕНТ ЗАВЕРШЁН")
        print("=" * 70)

        return all_results

def main():
    config = MarketIndicesConfig()
    experiment = MarketIndicesExperiment(config)
    results = experiment.run_full_experiment()
    return results

if __name__ == "__main__":
    results = main()
