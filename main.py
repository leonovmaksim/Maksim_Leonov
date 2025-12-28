import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
import lightgbm as lgb
from sklearn.model_selection import KFold

np.random.seed(322)

def create_submission(submission):
    """
    Пропишите здесь создание файла submission.csv в папку results
    !!! ВНИМАНИЕ !!! ФАЙЛ должен иметь именно такого названия
    """

    # Создать пандас таблицу submission

    import os
    import pandas as pd
    os.makedirs('results', exist_ok=True)
    submission_path = 'results/submission.csv'
    submission.to_csv(submission_path, index=False)

    print(f"Submission файл сохранен: {submission_path}")

    return submission_path


class SafeLabelEncoder:
    """Безопасный LabelEncoder, который обрабатывает новые значения"""

    def __init__(self):
        self.encoder = LabelEncoder()
        self.unknown_token = 'unknown'

    def fit(self, values):
        # Добавляем специальный токен для неизвестных значений
        values_with_unknown = list(values) + [self.unknown_token]
        self.encoder.fit(values_with_unknown)
        return self

    def transform(self, values):
        # Заменяем новые значения на 'unknown'
        values_transformed = []
        for val in values:
            if str(val) in self.encoder.classes_:
                values_transformed.append(str(val))
            else:
                values_transformed.append(self.unknown_token)
        return self.encoder.transform(values_transformed)


def create_features(df, is_train=True, label_encoders=None, fit_encoders=True):
    """
    Создает признаки для train и test с безопасной обработкой категорий
    """
    df = df.copy()

    # Преобразуем дату
    df['dt'] = pd.to_datetime(df['dt'])

    # Базовые временные признаки
    df['day_of_year'] = df['dt'].dt.dayofyear
    df['is_weekend'] = df['dow'].isin([5, 6]).astype(int)

    # Циклические признаки
    df['dow_sin'] = np.sin(2 * np.pi * df['dow'] / 7)
    df['dow_cos'] = np.cos(2 * np.pi * df['dow'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    # Кодируем категориальные признаки
    categorical_cols = ['first_category_id', 'second_category_id', 'third_category_id',
                        'management_group_id']

    if label_encoders is None:
        label_encoders = {}

    for col in categorical_cols:
        if col in df.columns:
            if col not in label_encoders:
                label_encoders[col] = SafeLabelEncoder()

            if is_train or fit_encoders:
                # Для train или при первом запуске
                label_encoders[col].fit(df[col].astype(str).unique())

            df[f'{col}_encoded'] = label_encoders[col].transform(df[col].astype(str))

    # Комбинированный признак из категорий (создаем на лету)
    if 'first_category_id' in df.columns and 'second_category_id' in df.columns:
        df['cat_combined'] = df['first_category_id'].astype(str) + '_' + df['second_category_id'].astype(str)

        if 'cat_combined' not in label_encoders:
            label_encoders['cat_combined'] = SafeLabelEncoder()

        if is_train or fit_encoders:
            label_encoders['cat_combined'].fit(df['cat_combined'].unique())

        df['cat_combined_encoded'] = label_encoders['cat_combined'].transform(df['cat_combined'])

    # Признаки активности
    if 'holiday_flag' in df.columns and 'activity_flag' in df.columns:
        df['total_activity'] = df['holiday_flag'] + df['activity_flag']

    # Взаимодействия (только числовые!)
    if 'avg_temperature' in df.columns and 'avg_humidity' in df.columns:
        df['temp_humidity'] = df['avg_temperature'] * df['avg_humidity']

    # Ширина интервала только для train
    if is_train and 'price_p05' in df.columns and 'price_p95' in df.columns:
        df['price_width'] = df['price_p95'] - df['price_p05']

    # Удаляем исходные категориальные колонки
    cols_to_drop = categorical_cols + ['cat_combined'] if 'cat_combined' in df.columns else categorical_cols
    df = df.drop(columns=[col for col in cols_to_drop if col in df.columns])

    return df, label_encoders


def add_lag_features_safe(train_df, test_df):
    """
    Добавляет лаговые признаки безопасным способом
    """
    train_df = train_df.copy()
    test_df = test_df.copy()

    # Для train: создаем настоящие лаги
    for lag in [1, 7, 14]:
        train_df[f'price_p05_lag_{lag}'] = train_df.groupby('product_id')['price_p05'].shift(lag)
        train_df[f'price_p95_lag_{lag}'] = train_df.groupby('product_id')['price_p95'].shift(lag)

    # Заполняем пропуски в train средними значениями по товарам
    lag_cols = [f'price_p05_lag_{lag}' for lag in [1, 7, 14]] + \
               [f'price_p95_lag_{lag}' for lag in [1, 7, 14]]

    for col in lag_cols:
        if col in train_df.columns:
            # Заполняем пропуски средними по товарам
            train_df[col] = train_df.groupby('product_id')[col].transform(
                lambda x: x.fillna(x.mean())
            )
            # Если остались пропуски (все товары новые), заполняем глобальным средним
            train_df[col] = train_df[col].fillna(
                train_df['price_p05'].mean() if 'p05' in col else train_df['price_p95'].mean()
            )

    # Для test: используем средние значения по товарам из train
    if 'price_p05' in train_df.columns:
        # Вычисляем средние и последние значения для каждого товара
        product_stats = train_df.groupby('product_id').agg({
            'price_p05': ['mean', 'last'],
            'price_p95': ['mean', 'last'],
        }).fillna(0)

        product_stats.columns = ['_'.join(col).strip() for col in product_stats.columns.values]

        # Добавляем статистики в test
        test_df = test_df.merge(product_stats, left_on='product_id', right_index=True, how='left')

        # Используем как лаги (предпочитаем последние значения)
        for lag in [1, 7, 14]:
            test_df[f'price_p05_lag_{lag}'] = test_df['price_p05_last'].fillna(test_df['price_p05_mean'])
            test_df[f'price_p95_lag_{lag}'] = test_df['price_p95_last'].fillna(test_df['price_p95_mean'])

        # Заполняем оставшиеся пропуски глобальными средними
        global_p05_mean = train_df['price_p05'].mean()
        global_p95_mean = train_df['price_p95'].mean()

        for lag in [1, 7, 14]:
            test_df[f'price_p05_lag_{lag}'] = test_df[f'price_p05_lag_{lag}'].fillna(global_p05_mean)
            test_df[f'price_p95_lag_{lag}'] = test_df[f'price_p95_lag_{lag}'].fillna(global_p95_mean)

        # Удаляем временные колонки
        test_df = test_df.drop(columns=['price_p05_mean', 'price_p05_last',
                                        'price_p95_mean', 'price_p95_last'], errors='ignore')

    return train_df, test_df


def calculate_iou(y_true_lower, y_true_upper, y_pred_lower, y_pred_upper, epsilon=1e-6):
    """Calculate Intersection over Union for intervals"""
    width_true = y_true_upper - y_true_lower + epsilon
    width_pred = y_pred_upper - y_pred_lower + epsilon

    intersection = np.maximum(0, np.minimum(y_true_upper, y_pred_upper) -
                              np.maximum(y_true_lower, y_pred_lower))
    union = width_true + width_pred - intersection
    iou = intersection / union
    return np.mean(iou)


def calculate_iou_per_row(y_true_lower, y_true_upper, y_pred_lower, y_pred_upper, epsilon=1e-6):
    """Calculate IoU for each row separately"""
    width_true = y_true_upper - y_true_lower + epsilon
    width_pred = y_pred_upper - y_pred_lower + epsilon

    intersection = np.maximum(0, np.minimum(y_true_upper, y_pred_upper) -
                              np.maximum(y_true_lower, y_pred_lower))
    union = width_true + width_pred - intersection
    iou = intersection / union
    return iou

def main():
    """
    Главная функция программы

    Вы можете изменять эту функцию под свои нужды,
    но обязательно вызовите create_submission() в конце!
    """
    train = pd.read_csv(r'./data/train.csv')
    test = pd.read_csv(r'./data/test.csv')

    train_fe, label_encoders = create_features(train, is_train=True, fit_encoders=True)

    # Для test (используем те же энкодеры, но не переобучаем их)
    test_fe, _ = create_features(test, is_train=False, label_encoders=label_encoders, fit_encoders=False)
    train_fe, test_fe = add_lag_features_safe(train_fe, test_fe)

    print("\nТипы данных в train:")
    print(train_fe.dtypes.value_counts())

    # Проверяем, что все признаки числовые
    non_numeric_cols = train_fe.select_dtypes(exclude=[np.number]).columns.tolist()
    print(f"\nНечисловые колонки: {non_numeric_cols}")

    # Если есть нечисловые колонки (кроме dt), преобразуем их
    for col in non_numeric_cols:
        if col != 'dt':
            print(f"Преобразуем {col} в числовой формат...")
            le = SafeLabelEncoder()

            # Комбинируем train и test для кодирования
            combined = pd.concat([train_fe[col].astype(str), test_fe[col].astype(str)], ignore_index=True)
            le.fit(combined.fillna('unknown'))

            train_fe[f'{col}_encoded'] = le.transform(train_fe[col].astype(str).fillna('unknown'))
            test_fe[f'{col}_encoded'] = le.transform(test_fe[col].astype(str).fillna('unknown'))

            # Удаляем исходную колонку
            train_fe = train_fe.drop(columns=[col])
            test_fe = test_fe.drop(columns=[col])

    print(f"\nПосле преобразования всех признаков:")
    print(f"Train shape: {train_fe.shape}")
    print(f"Test shape: {test_fe.shape}")

    # Целевые переменные (только в train)
    targets = ['price_p05', 'price_p95']

    # Все числовые колонки кроме dt и целевых
    feature_cols = [col for col in train_fe.columns
                    if col not in targets + ['dt']
                    and pd.api.types.is_numeric_dtype(train_fe[col])]

    # Убедимся, что все признаки есть в test
    common_cols = []
    for col in feature_cols:
        if col in test_fe.columns:
            common_cols.append(col)
        else:
            print(f"Предупреждение: признак {col} отсутствует в test")

    print(f"\nОбщие признаки для модели: {len(common_cols)}")

    # Подготовка данных
    X_train = train_fe[common_cols].fillna(0)
    y_train_p05 = train_fe['price_p05']
    y_train_p95 = train_fe['price_p95']
    X_test = test_fe[common_cols].fillna(0)

    print(f"\nФинальные размеры:")
    print(f"X_train: {X_train.shape}")
    print(f"y_train_p05: {y_train_p05.shape}")
    print(f"y_train_p95: {y_train_p95.shape}")
    print(f"X_test: {X_test.shape}")

    # Проверяем, что нет пропусков
    print(f"\nПропуски в X_train: {X_train.isnull().sum().sum()}")
    print(f"Пропуски в X_test: {X_test.isnull().sum().sum()}")

    # Простая модель без кросс-валидации для начала
    print("\nОбучение модели...")

    # Разделяем на train и validation
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr_p05, y_val_p05, y_tr_p95, y_val_p95 = train_test_split(
        X_train, y_train_p05, y_train_p95, test_size=0.2, random_state=42
    )

    print(f"Train size: {X_tr.shape}, Validation size: {X_val.shape}")

    # Модель для нижней границы
    model_p05 = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )

    # Модель для верхней границы
    model_p95 = lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )

    # Обучаем модели
    print("Обучение модели для price_p05...")
    model_p05.fit(
        X_tr, y_tr_p05,
        eval_set=[(X_val, y_val_p05)],
        eval_metric='rmse',
        early_stopping_rounds=50,
        verbose=100
    )

    print("\nОбучение модели для price_p95...")
    model_p95.fit(
        X_tr, y_tr_p95,
        eval_set=[(X_val, y_val_p95)],
        eval_metric='rmse',
        early_stopping_rounds=50,
        verbose=100
    )

    # Предсказания на валидации
    val_pred_p05 = model_p05.predict(X_val)
    val_pred_p95 = model_p95.predict(X_val)

    # Расчет метрики
    val_iou = calculate_iou(y_val_p05.values, y_val_p95.values, val_pred_p05, val_pred_p95)
    print(f"\nIoU на валидации: {val_iou:.4f}")

    # Проверим несколько примеров
    print("\nПримеры предсказаний (первые 5 строк валидации):")
    for i in range(5):
        true_lower, true_upper = y_val_p05.iloc[i], y_val_p95.iloc[i]
        pred_lower, pred_upper = val_pred_p05[i], val_pred_p95[i]
        iou_single = calculate_iou_per_row(
            np.array([true_lower]), np.array([true_upper]),
            np.array([pred_lower]), np.array([pred_upper])
        )[0]
        print(f"Row {i}: True=[{true_lower:.3f}, {true_upper:.3f}], "
              f"Pred=[{pred_lower:.3f}, {pred_upper:.3f}], IoU={iou_single:.3f}")

    print("\nФинальное обучение на всех данных...")

    # Обучаем на всех данных
    final_model_p05 = lgb.LGBMRegressor(
        n_estimators=model_p05.best_iteration_ if hasattr(model_p05, 'best_iteration_') else 500,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )

    final_model_p95 = lgb.LGBMRegressor(
        n_estimators=model_p95.best_iteration_ if hasattr(model_p95, 'best_iteration_') else 500,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        verbose=-1
    )

    final_model_p05.fit(X_train, y_train_p05)
    final_model_p95.fit(X_train, y_train_p95)

    # Предсказания на тесте
    print("Делаем предсказания на тесте...")
    test_pred_p05 = final_model_p05.predict(X_test)
    test_pred_p95 = final_model_p95.predict(X_test)

    print(f"Предсказания готовы: {len(test_pred_p05)} строк")

    # Постобработка предсказаний
    print("\nПостобработка предсказаний...")

    # 1. Копируем предсказания
    final_p05 = test_pred_p05.copy()
    final_p95 = test_pred_p95.copy()

    # 2. Обеспечиваем, что нижняя граница <= верхней
    for i in range(len(final_p05)):
        if final_p05[i] > final_p95[i]:
            # Меняем местами
            final_p05[i], final_p95[i] = final_p95[i], final_p05[i]

    # 3. Минимальная ширина интервала
    min_width = 0.001
    width = final_p95 - final_p05
    too_narrow = width < min_width
    if too_narrow.any():
        print(f"Корректируем {too_narrow.sum()} слишком узких интервалов")
        final_p95[too_narrow] = final_p05[too_narrow] + min_width

    # 4. Ограничиваем разумными значениями
    # Используем статистики из train
    train_p05_mean = train_fe['price_p05'].mean()
    train_p05_std = train_fe['price_p05'].std()
    train_p95_mean = train_fe['price_p95'].mean()
    train_p95_std = train_fe['price_p95'].std()

    # Ограничиваем ±3 стандартных отклонения от среднего
    p05_min = max(0, train_p05_mean - 3 * train_p05_std)
    p05_max = train_p05_mean + 3 * train_p05_std
    p95_min = max(0, train_p95_mean - 3 * train_p95_std)
    p95_max = train_p95_mean + 3 * train_p95_std

    final_p05 = np.clip(final_p05, p05_min, p05_max)
    final_p95 = np.clip(final_p95, p95_min, p95_max)

    # Статистика предсказаний
    print(f"\nСтатистика предсказаний:")
    print(f"price_p05: min={final_p05.min():.4f}, max={final_p05.max():.4f}, mean={final_p05.mean():.4f}")
    print(f"price_p95: min={final_p95.min():.4f}, max={final_p95.max():.4f}, mean={final_p95.mean():.4f}")
    print(f"Ширина интервала: min={width.min():.4f}, max={width.max():.4f}, mean={width.mean():.4f}")
    # Создание submission файла (ОБЯЗАТЕЛЬНО!)

    submission = pd.DataFrame({
        'row_id': np.arange(len(final_p05)),  # индексы от 0 до N-1
        'price_p05': final_p05,
        'price_p95': final_p95
    })
    create_submission(submission)
    
    print("=" * 50)
    print("Выполнение завершено успешно!")
    print("=" * 50)


if __name__ == "__main__":
    main()
