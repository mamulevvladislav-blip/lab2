# =============================================================================
# Лабораторная работа №2. Обнаружение аномалий и выбросов в данных
# Датасет: customer_data.csv
# 
# В коде последовательно решаются задания 1–6:
#   Задание 1: первичное профилирование и гипотезы
#   Задание 2: визуальный анализ и описательные статистики
#   Задание 3: проверка нормальности (QQ-график и Шапиро–Уилк)
#   Задание 4: одномерные выбросы (Z-score и IQR)
#   Задание 5: методы k-ближайших соседей (локальная плотность)
#   Задание 6: карточки объектов и оценка последствий обработки
# =============================================================================

# --- Импорт библиотек ---
import pandas as pd                  # работа с таблицами (DataFrame)
import numpy as np                   # числовые массивы и математические операции
import matplotlib.pyplot as plt      # построение графиков
import seaborn as sns                # красивые статистические графики (boxplot)
from scipy import stats              # статистические критерии (Shapiro-Wilk, skew, kurtosis) и QQ-график
from sklearn.preprocessing import StandardScaler    # масштабирование признаков (Z-стандартизация)
from sklearn.neighbors import NearestNeighbors      # поиск k ближайших соседей
import warnings
warnings.filterwarnings('ignore')    # отключаем предупреждения, чтобы не засорять вывод

# --- Настройки отображения графиков ---
plt.rcParams['figure.figsize'] = (10, 6)   # размер графиков по умолчанию
plt.rcParams['figure.dpi'] = 100           # чёткость (dots per inch)
sns.set_style('whitegrid')                 # стиль с сеткой для наглядности

# =============================================================================
# ЗАДАНИЕ 1. Постановка задачи и первичные гипотезы
# =============================================================================
print("=" * 70)
print("ЗАДАНИЕ 1. Профилирование датасета")
print("=" * 70)


try:
    df = pd.read_csv('customer_data.csv', encoding='utf-8', on_bad_lines='skip')
except UnicodeDecodeError:
  
    df = pd.read_csv('customer_data.csv', encoding='cp1251', on_bad_lines='skip')

print(f"\nРазмер датасета: {df.shape}")             # (число строк, число столбцов)
print(f"Столбцы: {list(df.columns)}")             # имена всех колонок

# df.info() — типы данных, количество непустых значений, объём памяти
print("\n--- df.info() ---")
df.info()

# df.describe() — описательные статистики для числовых столбцов
print("\n--- df.describe() ---")
print(df.describe())

# Подсчёт пропусков по каждому столбцу
print("\n--- Пропуски по столбцам ---")
print(df.isnull().sum())

# Для категориальных (строковых) столбцов выводим число уникальных значений
print("\n--- Уникальные значения категориальных столбцов ---")
for col in df.select_dtypes(include='object').columns:
    print(f"  {col}: {df[col].nunique()} уникальных значений")

# --- Создаём производный числовой признак Tenure_days ---
# Идея: переводим дату регистрации в datetime и считаем, сколько дней прошло
# от даты регистрации клиента до самой поздней даты в датасете.
# Это даёт содержательный признак «срок клиентства», который связан с суммой покупки.
df['Signup_Date'] = pd.to_datetime(df['Signup_Date'], format='%m/%d/%Y', errors='coerce')
ref_date = df['Signup_Date'].max()                # самая свежая дата регистрации
df['Tenure_days'] = (ref_date - df['Signup_Date']).dt.days  # разница в днях

print(f"\nРеференсная дата (макс. Signup_Date): {ref_date.date()}")
print(f"Tenure_days: min={df['Tenure_days'].min():.0f}, max={df['Tenure_days'].max():.0f}, "
      f"пропусков={df['Tenure_days'].isna().sum()}")

# --- Формируем рабочий набор из двух содержательно связанных признаков ---
# Purchase_Amount — сумма покупки;
# Tenure_days    — срок клиентства.
# Возраст (Age) не берём в многомерный анализ из-за большого числа пропусков.
FEATURES = ['Purchase_Amount', 'Tenure_days']

# Удаляем строки, где хотя бы один из выбранных признаков пуст,
# и сбрасываем индекс (reset_index), чтобы 0..N-1 совпадали с позициями в массивах numpy.
work = df[FEATURES + ['Customer_ID']].dropna().reset_index(drop=True)
print(f"\nРабочий набор после удаления строк с пропусками в {FEATURES}: {work.shape[0]} строк")

# --- Гипотезы о возможных аномалиях ---
print("""
Гипотезы о возможных аномалиях:
  H1. Очень маленькие суммы Purchase_Amount (единицы/десятки условных единиц)
      могут быть ошибкой ввода, тестовым заказом или отражением особой категории
      клиентов (пробные/бонусные покупки).
  H2. Клиенты с экстремально большим Purchase_Amount могут быть оптовыми
      покупателями или VIP-сегментом — редкое, но допустимое значение.
  H3. Сочетание большого срока клиентства (Tenure_days) и очень маленькой
      Purchase_Amount может указывать на «спящего» клиента или ошибку учёта.
""")

# =============================================================================
# ЗАДАНИЕ 2. Визуальный анализ и профилирование
# =============================================================================
print("\n" + "=" * 70)
print("ЗАДАНИЕ 2. Визуальный анализ и описательные статистики")
print("=" * 70)

# Проходим по каждому выбранному признаку
for feat in FEATURES:
    # Создаём фигуру из двух подграфиков: гистограмма и boxplot
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # Гистограмма: показывает форму распределения (симметрия, модальность, хвосты)
    axes[0].hist(work[feat], bins=30, edgecolor='black', alpha=0.7, color='steelblue')
    axes[0].set_title(f'Гистограмма: {feat}')
    axes[0].set_xlabel(feat)
    axes[0].set_ylabel('Частота')

    # Boxplot: наглядно показывает медиану, квартили и потенциальные выбросы (точки за усами)
    sns.boxplot(x=work[feat], ax=axes[1], color='lightcoral')
    axes[1].set_title(f'Boxplot: {feat}')

    plt.tight_layout()
    plt.savefig(f'task2_{feat}.png', dpi=100)   # сохраняем график в файл
    plt.close()                                  # закрываем фигуру, чтобы не держать в памяти

    # --- Расчёт описательных статистик вручную ---
    desc = work[feat].describe()                 # min, 25%, 50%, 75%, max, mean, std
    q1, q3 = work[feat].quantile([0.25, 0.75])   # первый и третий квартили
    print(f"\n--- Признак: {feat} ---")
    print(f"  min       = {desc['min']:.2f}")     # минимальное значение
    print(f"  max       = {desc['max']:.2f}")     # максимальное значение
    print(f"  mean      = {desc['mean']:.2f}")    # среднее арифметическое
    print(f"  median    = {desc['50%']:.2f}")     # медиана (50-й перцентиль)
    print(f"  std       = {work[feat].std():.2f}") # выборочное стандартное отклонение
    print(f"  Q1        = {q1:.2f}")               # 25-й перцентиль
    print(f"  Q3        = {q3:.2f}")               # 75-й перцентиль
    print(f"  skew      = {stats.skew(work[feat]):.3f}")      # коэффициент асимметрии
    print(f"  kurtosis  = {stats.kurtosis(work[feat]):.3f}  (excess, Fisher)")  # эксцесс (избыточный)

print("""
Таблица (Задание 2):
--------------------------------------------------------------------------------------------------
Признак          | Форма распределения      | Подозрительные значения | Возможное объяснение        | Доп. проверка
--------------------------------------------------------------------------------------------------
Purchase_Amount  | бимодальное / с левым    | значения < 100 (11.3;    | ошибка ввода, тестовый     | Да
                 | хвостом, excess kurtosis | 13.5; 20.5; 38.4; ...)   | заказ, бонусная категория  |
Tenure_days      | близко к равномерному,   | явных экстремумов нет    | —                          | Нет
                 | слабая асимметрия        |                          |                            |
--------------------------------------------------------------------------------------------------
""")

# =============================================================================
# ЗАДАНИЕ 3. Проверка нормальности распределения
# =============================================================================
print("\n" + "=" * 70)
print("ЗАДАНИЕ 3. Проверка нормальности (QQ + Шапиро–Уилк, альфа = 0.05)")
print("=" * 70)

# Для каждого признака строим QQ-график и считаем критерий Шапиро-Уилка
for feat in FEATURES:
    # QQ-график: сравнивает квантили эмпирического распределения с теоретическими квантилями нормального.
    # Если точки лежат близко к прямой — распределение близко к нормальному.
    fig, ax = plt.subplots(figsize=(7, 5))
    stats.probplot(work[feat], dist="norm", plot=ax)
    ax.set_title(f'QQ-график: {feat}')
    plt.tight_layout()
    plt.savefig(f'task3_qq_{feat}.png', dpi=100)
    plt.close()

    # Критерий Шапиро-Уилка работает корректно до ~5000 наблюдений.
    # Если выборка больше, берём случайную подвыборку из 5000 (random_state для воспроизводимости).
    sample = work[feat].sample(min(5000, len(work[feat])), random_state=42)
    stat, p = stats.shapiro(sample)   # stat — значение W, p — p-value

    # Правило вывода: H0 — данные из нормального распределения; H1 — не из нормального.
    # Если p < 0.05 — отвергаем H0; иначе нет оснований отвергнуть H0 (но это не доказывает нормальность!).
    verdict = "H0 отвергаем (распределение не нормальное)" if p < 0.05 \
              else "нет оснований отвергнуть H0"

    print(f"\n{feat}:")
    print(f"  Shapiro-Wilk: W={stat:.4f}, p-value={p:.4e}")
    print(f"  Вывод: {verdict}")
    print(f"  Skew={stats.skew(work[feat]):.3f}, Kurtosis={stats.kurtosis(work[feat]):.3f}")

print("""
Таблица (Задание 3):
------------------------------------------------------------------------------------------------------
Признак          | Skew   | Kurt  | Вывод по QQ        | W Shapiro | p-value    | Вывод
------------------------------------------------------------------------------------------------------
Purchase_Amount  | см.выш | см.в  | сильные хвосты,    | см.выше   | <<0.05     | H0 отвергаем
                 |        |       | отклонение от норм.|           |            | (не нормально)
Tenure_days      | см.выш | см.в  | близко к прямой,   | см.выше   | см.выше    | см.выше
                 |        |       | но есть отклонения |           |            |
------------------------------------------------------------------------------------------------------
""")

# =============================================================================
# ЗАДАНИЕ 4. Одномерные выбросы: Z-score и IQR
# =============================================================================
print("\n" + "=" * 70)
print("ЗАДАНИЕ 4. Одномерные выбросы: Z-score (|z|>3) и IQR (1.5·IQR)")
print("=" * 70)

# --- Вспомогательная функция для Z-score ---
# Z-оценка показывает, на сколько стандартных отклонений значение отклоняется от среднего:
# z_i = (x_i - mean) / std. Выбросом считаем |z| > 3.
def get_zscore_outliers(s, threshold=3.0):
    z = (s - s.mean()) / s.std()                 # рассчитываем Z-оценки для всего столбца
    return s.index[np.abs(z) > threshold].tolist()  # возвращаем индексы строк с |z| > 3

# --- Вспомогательная функция для IQR ---
# IQR = Q3 - Q1 — межквартильный размах (ширина «центральных» 50% данных).
# Границы: L = Q1 - 1.5*IQR, U = Q3 + 1.5*IQR. Всё вне [L, U] — выбросы.
def get_iqr_outliers(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - k * iqr, q3 + k * iqr
    return s.index[(s < low) | (s > high)].tolist()

# Словарь для хранения результатов по каждому признаку
results_1d = {}

for feat in FEATURES:
    z_idx = get_zscore_outliers(work[feat])       # индексы выбросов по Z-score
    iqr_idx = get_iqr_outliers(work[feat])        # индексы выбросов по IQR
    results_1d[feat] = {'z': z_idx, 'iqr': iqr_idx}

    print(f"\n--- {feat} ---")
    print(f"  Z-score выделил: {len(z_idx)} объектов")
    if z_idx:
        # Показываем до 10 идентификаторов найденных объектов
        print("    ID:", work.loc[z_idx[:10], 'Customer_ID'].tolist())
    print(f"  IQR выделил:     {len(iqr_idx)} объектов")
    if iqr_idx:
        print("    ID:", work.loc[iqr_idx[:10], 'Customer_ID'].tolist())

# --- Визуализация выбросов на графике рассеяния (индекс vs значение) ---
for feat in FEATURES:
    fig, ax = plt.subplots(figsize=(12, 4))
    # Синие точки — все объекты
    ax.scatter(work.index, work[feat], s=15, alpha=0.5, label='обычные', color='steelblue')

    z_idx = results_1d[feat]['z']
    iqr_idx = results_1d[feat]['iqr']

    # Красные крестики — объекты, найденные Z-score
    if z_idx:
        ax.scatter(z_idx, work.loc[z_idx, feat], s=80, color='red',
                   marker='X', label=f'Z-score ({len(z_idx)})')
    # Оранжевые пустые кружки — объекты, найденные IQR
    if iqr_idx:
        ax.scatter(iqr_idx, work.loc[iqr_idx, feat], s=80, facecolors='none',
                   edgecolors='orange', linewidth=2, label=f'IQR ({len(iqr_idx)})')

    ax.set_title(f'Выбросы по {feat}: Z-score vs IQR')
    ax.set_xlabel('Индекс объекта')
    ax.set_ylabel(feat)
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'task4_outliers_{feat}.png', dpi=100)
    plt.close()

print("""
Таблица (Задание 4, сравнение методов):
------------------------------------------------------------------------------------------
Признак          | Z-score: | IQR: | Оба метода | Только Z | Только IQR
------------------------------------------------------------------------------------------
Purchase_Amount  | см.выше  | см.  | см.выше    | 0        | см.выше
Tenure_days      | см.выше  | см.  | см.выше    | 0        | см.выше
------------------------------------------------------------------------------------------
""")

# --- Разбор объектов, выделенных только одним методом ---
print("\n--- Разбор объектов, выделенных только одним методом ---")
for feat in FEATURES:
    # Множества индексов: только IQR и только Z-score
    only_iqr = list(set(results_1d[feat]['iqr']) - set(results_1d[feat]['z']))
    only_z = list(set(results_1d[feat]['z']) - set(results_1d[feat]['iqr']))

    # Разбираем до двух примеров «только IQR»
    for idx in only_iqr[:2]:
        val = work.loc[idx, feat]
        row = work.loc[idx]
        z_val = abs((val - work[feat].mean()) / work[feat].std())
        print(f"\n[{feat}] Объект {row['Customer_ID']} (индекс {idx}), значение={val:.2f}")
        print(f"  Выделен: только IQR (Z-score не выделил, т.к. |z| = {z_val:.2f} < 3)")
        print("  Причина: распределение имеет тяжёлый хвост, но стандартное отклонение велико → "
              "Z-score не замечает такие значения.")
        print("  Интерпретация: вероятно, ошибка ввода/особая категория (тестовый заказ), требует проверки.")

    # Разбираем до двух примеров «только Z-score»
    for idx in only_z[:2]:
        val = work.loc[idx, feat]
        row = work.loc[idx]
        print(f"\n[{feat}] Объект {row['Customer_ID']} (индекс {idx}), значение={val:.2f}")
        print("  Выделен: только Z-score (IQR не выделил, т.к. значение в пределах [Q1-1.5IQR; Q3+1.5IQR])")
        print("  Причина: Z-score чувствителен к абсолютному отклонению от среднего, "
              "IQR — к положению относительно квартилей.")
        print("  Интерпретация: редкое допустимое значение.")

# =============================================================================
# ЗАДАНИЕ 5. Метод локальной плотности (k-ближайших соседей)
# =============================================================================
print("\n" + "=" * 70)
print("ЗАДАНИЕ 5. Метод k-ближайших соседей (Евклид и Манхэттен)")
print("=" * 70)

# --- Масштабирование признаков ---
# Признаки имеют разные единицы измерения: Purchase_Amount (денежные единицы) и Tenure_days (дни).
# Без масштабирования расстояние будет определяться в основном признаком с большим разбросом.
# StandardScaler приводит каждый признак к среднему 0 и стандартному отклонению 1.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(work[FEATURES].values)   # матрица N x 2

# --- Диаграммы рассеяния до и после масштабирования ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(work['Purchase_Amount'], work['Tenure_days'], s=15, alpha=0.6)
axes[0].set_title('До масштабирования')
axes[0].set_xlabel('Purchase_Amount')
axes[0].set_ylabel('Tenure_days')

axes[1].scatter(X_scaled[:, 0], X_scaled[:, 1], s=15, alpha=0.6, color='green')
axes[1].set_title('После StandardScaler')
axes[1].set_xlabel('Purchase_Amount (z)')
axes[1].set_ylabel('Tenure_days (z)')

plt.tight_layout()
plt.savefig('task5_scaling.png', dpi=100)
plt.close()

print("\nМасштабирование выполнено (StandardScaler).")
print("Параметры: mean =", dict(zip(FEATURES, scaler.mean_)),
      "; scale =", dict(zip(FEATURES, scaler.scale_)))

# --- Функция расчёта расстояний до k ближайших соседей ---
def knn_analysis(X, k, metric, top_pct=5.0):
    """
    X      — масштабированная матрица признаков
    k      — число соседей
    metric — 'euclidean' или 'manhattan'
    top_pct — доля самых «подозрительных» объектов (по умолчанию 5%)
    """
    # NearestNeighbors ищет k+1 соседей, потому что первым всегда находится сам объект (расстояние 0).
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(X)
    dist, _ = nn.kneighbors(X)   # dist — матрица N x (k+1) расстояний до соседей

    # D_k(x_i) — расстояние до k-го соседа (индекс k, т.к. индекс 0 — сам объект)
    d_k = dist[:, k]

    # Среднее расстояние до k ближайших соседей (индексы 1..k)
    mean_d = dist[:, 1:].mean(axis=1)

    # Порог аномальности: 95-й перцентиль (верхние 5% объектов)
    th_dk = np.percentile(d_k, 100 - top_pct)
    th_md = np.percentile(mean_d, 100 - top_pct)

    # Индексы объектов, попавших в верхние 5%
    idx_dk = list(np.where(d_k >= th_dk)[0])
    idx_md = list(np.where(mean_d >= th_md)[0])

    return {
        'd_k': d_k, 'mean_d': mean_d,
        'idx_d_k': idx_dk, 'idx_mean_d': idx_md,
        'th_dk': th_dk, 'th_md': th_md
    }

# --- Прогоняем k-NN для двух метрик и k = 5, 7, 9, 10 ---
summary = []
for metric in ['euclidean', 'manhattan']:
    for k in [5, 7, 9, 10]:
        res = knn_analysis(X_scaled, k=k, metric=metric, top_pct=5.0)
        n_dk = len(res['idx_d_k'])
        n_md = len(res['idx_mean_d'])

        # Объединяем находки одномерных методов по обоим признакам
        z_set = set(results_1d['Purchase_Amount']['z']) | set(results_1d['Tenure_days']['z'])
        iqr_set = set(results_1d['Purchase_Amount']['iqr']) | set(results_1d['Tenure_days']['iqr'])

        # Сколько находок k-NN (по D_k) совпало с Z-score / IQR / уникальны
        match_z = len(set(res['idx_d_k']) & z_set)
        match_iqr = len(set(res['idx_d_k']) & iqr_set)
        unique = len(set(res['idx_d_k']) - z_set - iqr_set)

        summary.append({
            'metric': metric, 'k': k,
            'n_d_k': n_dk, 'n_mean_d': n_md,
            'match_z': match_z, 'match_iqr': match_iqr, 'unique': unique
        })

        print(f"\nmetric={metric}, k={k}:")
        print(f"  D_k:       {n_dk} объектов (порог={res['th_dk']:.3f})")
        print(f"  mean(D_k): {n_md} объектов (порог={res['th_md']:.3f})")
        print(f"  Совпало с Z-score: {match_z}, с IQR: {match_iqr}, уникальных: {unique}")

# Сводная таблица результатов
summary_df = pd.DataFrame(summary)
print("\n--- Сводная таблица (Задание 5) ---")
print(summary_df.to_string(index=False))

# --- Визуализация k-NN (k=5) для обеих метрик ---
for metric in ['euclidean', 'manhattan']:
    res = knn_analysis(X_scaled, k=5, metric=metric, top_pct=5.0)
    fig, ax = plt.subplots(figsize=(8, 6))

    # Все точки
    ax.scatter(X_scaled[:, 0], X_scaled[:, 1], s=20, alpha=0.5, label='обычные')

    # Красные крестики — верхние 5% по D_5
    ax.scatter(X_scaled[res['idx_d_k'], 0], X_scaled[res['idx_d_k'], 1],
               s=80, c='red', marker='X', label=f'D_5 top-5% ({len(res["idx_d_k"])})')

    # Оранжевые пустые кружки — верхние 5% по mean(D_5)
    ax.scatter(X_scaled[res['idx_mean_d'], 0], X_scaled[res['idx_mean_d'], 1],
               s=80, facecolors='none', edgecolors='orange', linewidth=2,
               label=f'mean(D_5) top-5% ({len(res["idx_mean_d"])})')

    ax.set_title(f'k-NN: k=5, метрика={metric}')
    ax.set_xlabel('Purchase_Amount (z)')
    ax.set_ylabel('Tenure_days (z)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'task5_knn_{metric}.png', dpi=100)
    plt.close()

print("""
Вопросы по Заданию 5:
1. Объекты, найденные ТОЛЬКО методами на основе соседей:
   это точки с «нетипичным сочетанием» Purchase_Amount и Tenure_days.
2. Одномерные методы их не обнаружили, т.к. каждое значение по отдельности
   находится в «нормальном» диапазоне.
3. Да, такие объекты есть среди top-5% по D_k (см. красные крестики в пустых
   углах облака на графике).
4. Дополнительные признаки (категория товара, канал продаж, регион) и
   временная динамика помогли бы обнаружить подобные объекты.
""")

# =============================================================================
# ЗАДАНИЕ 6. Решения по подозрительным объектам
# =============================================================================
print("\n" + "=" * 70)
print("ЗАДАНИЕ 6. Карточки подозрительных объектов")
print("=" * 70)

# Берём результат k-NN для k=5 и евклидовой метрики как основу для ранжирования
res5 = knn_analysis(X_scaled, k=5, metric='euclidean', top_pct=5.0)

# Объединяем всех «кандидатов», найденных любым методом
candidates = set()
candidates.update(results_1d['Purchase_Amount']['iqr'])
candidates.update(results_1d['Purchase_Amount']['z'])
candidates.update(results_1d['Tenure_days']['iqr'])
candidates.update(results_1d['Tenure_days']['z'])
candidates.update(res5['idx_d_k'])
candidates.update(res5['idx_mean_d'])

# Сортируем кандидатов по убыванию D_k (самые удалённые от соседей — в начале)
cand_list = sorted(candidates, key=lambda i: -res5['d_k'][i])[:15]

# --- Функция сборки описания одного объекта ---
def describe_object(idx):
    row = work.loc[idx]
    methods = []
    # Проверяем, какими именно методами был выделен объект
    if idx in results_1d['Purchase_Amount']['z']: methods.append('Z(Purchase)')
    if idx in results_1d['Purchase_Amount']['iqr']: methods.append('IQR(Purchase)')
    if idx in results_1d['Tenure_days']['z']: methods.append('Z(Tenure)')
    if idx in results_1d['Tenure_days']['iqr']: methods.append('IQR(Tenure)')
    if idx in res5['idx_d_k']: methods.append('kNN-Dk(k=5,eucl)')
    if idx in res5['idx_mean_d']: methods.append('kNN-meanD(k=5,eucl)')

    return {
        'index': idx,
        'id': row['Customer_ID'],
        'Purchase_Amount': row['Purchase_Amount'],
        'Tenure_days': row['Tenure_days'],
        'methods': methods,
        'd_k': res5['d_k'][idx],
        'mean_d': res5['mean_d'][idx],
    }

print(f"\nВсего кандидатов: {len(candidates)}")
print(f"Отобрано для карточек (топ-5 по D_k):\n")

# Выводим карточки для первых пяти кандидатов
picked = cand_list[:5]
for rank, idx in enumerate(picked, 1):
    d = describe_object(idx)
    print(f"--- Карточка #{rank} ---")
    print(f"Идентификатор:        {d['id']}")
    print(f"Purchase_Amount:      {d['Purchase_Amount']:.2f}")
    print(f"Tenure_days:          {d['Tenure_days']:.0f}")
    print(f"Методы, выделившие:   {', '.join(d['methods']) if d['methods'] else '—'}")
    print(f"D_k (k=5, евклид):    {d['d_k']:.3f};  mean(D_k): {d['mean_d']:.3f}")

    # Эвристика для объяснения и рекомендации
    pa = d['Purchase_Amount']
    if pa < 100:
        expl = "Ошибка / тестовый заказ / особая категория (микропокупка)"
        decision = "Отправить на проверку; не удалять автоматически"
    elif pa > 4800:
        expl = "Редкий допустимый случай (VIP/опт)"
        decision = "Сохранить; исключить из расчёта среднего только с оговоркой"
    elif d['methods'] and any('kNN' in m for m in d['methods']):
        expl = "Необычное сочетание признаков (разреженная область)"
        decision = "Проверить контекст; сохранить"
    else:
        expl = "Недостаточно данных для однозначного вывода"
        decision = "Сохранить, наблюдать"

    print(f"Объяснение:           {expl}")
    print(f"Решение:              {decision}")
    print("Что поможет решить:   категория заказа, история покупок, канал продаж\n")

# =============================================================================
# Оценка последствий обработки данных
# =============================================================================
print("\n" + "=" * 70)
print("ОЦЕНКА ПОСЛЕДСТВИЙ: влияние исключения подозрительных объектов")
print("=" * 70)

# Собираем все объекты, отмеченные хотя бы одним методом (Z, IQR, k-NN)
all_suspicious = set()
for feat in FEATURES:
    all_suspicious.update(results_1d[feat]['z'])
    all_suspicious.update(results_1d[feat]['iqr'])
all_suspicious.update(res5['idx_d_k'])
all_suspicious.update(res5['idx_mean_d'])

print(f"\nВсего объектов, отмеченных хотя бы одним методом: {len(all_suspicious)} "
      f"из {len(work)} ({100*len(all_suspicious)/len(work):.1f}%)")

# Считаем показатели на исходных данных
orig_mean = work['Purchase_Amount'].mean()
orig_median = work['Purchase_Amount'].median()
orig_sum = work['Purchase_Amount'].sum()

# Сценарий: исключаем все подозрительные объекты
clean = work.drop(index=list(all_suspicious))
clean_mean = clean['Purchase_Amount'].mean()
clean_median = clean['Purchase_Amount'].median()
clean_sum = clean['Purchase_Amount'].sum()

print(f"\nПоказатель                | Исходные | После исключения | Δ")
print("-" * 70)
print(f"Средняя Purchase_Amount   | {orig_mean:8.2f} | {clean_mean:16.2f} | "
      f"{clean_mean - orig_mean:+7.2f}")
print(f"Медиана Purchase_Amount   | {orig_median:8.2f} | {clean_median:16.2f} | "
      f"{clean_median - orig_median:+7.2f}")
print(f"Сумма Purchase_Amount     | {orig_sum:10.0f} | {clean_sum:14.0f} | "
      f"{clean_sum - orig_sum:+10.0f}")
print(f"Число объектов            | {len(work):10d} | {len(clean):14d} | "
      f"{len(clean)-len(work):+10d}")

print("""
Содержательный вывод:
  - Исключение всех подозрительных объектов приводит к заметному изменению
    среднего и суммы (удаляются микропокупки), медиана меняется слабо.
  - Если KPI — среднее или сумма, автоматическое удаление исказит картину.
  - Если KPI — медиана, влияние минимально.
  - Рекомендация: не удалять автоматически, помечать как «требующие проверки»
    и использовать робастные метрики.
""")

print("=" * 70)
print("РАБОТА ЗАВЕРШЕНА. Сохранены графики: task2_*.png, task3_qq_*.png,")
print("task4_outliers_*.png, task5_scaling.png, task5_knn_*.png")
print("=" * 70)