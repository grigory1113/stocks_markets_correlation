import numpy as np

class MarketIndicesConfig:
    """
    Конфигурация для эксперимента по анализу попарных корреляций фондовых индексов.
    """
    # Список индексов (будет определён автоматически по файлам)
    INDICES = []  # Например, ['Bovespa', 'EuroStoxx50', 'IMOEX', 'MSCI_EM', 'SP500']

    # Параметры загрузки данных
    DATA_FOLDER = 'data'
    FILE_PATTERN = '*_monthly.csv'          # шаблон для поиска файлов
    DATE_COL = None                          # если None, используется первый столбец
    PRICE_COL = None                          # если None, используется второй столбец или 'Close'
    RETURNS_TYPE = 'log'                      # 'log' или 'pct'

    # Параметры для оценки дисперсии x (используется в TVP)
    ESTIMATE_X_VARIANCE_METHOD = 'garch'     # 'garch', 'rolling', 'ewma'

    GARCH_PARAMS = {
        'p': 1,
        'q': 1,
        'mean': 'constant',
        'dist': 't'
    }

    # Окно для скользящей корреляции
    ROLLING_WINDOW = 36                       # 3 года для месячных данных

    # Параметры MCMC для TVP-модели
    MCMC_ITERATIONS = 2000
    BURN_IN_RATIO = 0.9

    # Априорные распределения (оставлены как в оригинале)
    class PriorParams:
        mu0 = 10000
        nu0 = 0.5
        V0 = 0.5
        nu0_sigma2_eta = 2
        V0_sigma2_eta = 1
        alpha_phi0 = 0.5
        beta_phi0 = 0.5
        gamma_0 = 2.1
        V0_gamma = 0.5
        sigma_init = np.array([[0.015, 0], [0, 0.015]])
        sigma2_eta_init = 0.1
        phi_init = 1.0
        gamma_init = 1.0
        sample_phi = False
        sample_gamma = False

    # Цвета для графиков
    COLORS = {
        'tvp': '#7570b3',
        'dcc': '#e7298a',
        'rolling': '#66a61e',
        'ci': 'lightblue'
    }
