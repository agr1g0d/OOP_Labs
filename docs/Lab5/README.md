# Lab 5: CLI и воспроизводимый эксперимент

Три приложения заменяют интерактивный выбор действий из `Lab1/src/tui.cpp`
на отдельные команды:

- `prepare_data` показывает сводку и статистику выбранного признака, создаёт
  воспроизводимые train/test и файл статистик;
- `tune_model` выполняет стратифицированную кросс-валидацию random forest,
  сохраняет результаты всех конфигураций и лучшую модель;
- `evaluate_model` обучает выбранный лес на train, считает метрики train/test,
  сохраняет тестовые предсказания и, по флагу, permutation importance.

Stump и CART из старого меню не включены в приложения Lab5: звёздочка заменяет
эксперимент предыдущего трека сравнением глубокого и мелкого random forest.
Сами реализации CART и random forest повторно не реализуются — приложения
используют код Lab2–Lab4.

## Сборка и тесты

Из корня репозитория:

```sh
cmake -S . -B build
cmake --build build --target prepare_data tune_model evaluate_model
ctest --test-dir build --output-on-failure
```

Сборка старой общей цели `OOPLabs` оставляет прежний интерактивный TUI
неизменным. Lab5-приложения собираются раздельно, чтобы их независимые `main`
не попадали в одну цель.

Код ядра разделён по ответственности:

| Файл | Ответственность |
|---|---|
| `lab5_data.cpp` | CSV, таблица, разбиение, статистики |
| `lab5_config.cpp` | CLI/YAML и конфигурации моделей/предобработки |
| `lab5_preprocessing.cpp` | Обучение и применение преобразований |
| `lab5_metrics.cpp` | Кодирование отклика, CV-фолды и метрики |
| `lab5_model.cpp` | Создание random forest и обучение внутри фолда |
| `lab5_search.cpp` | Grid search и сохранение лучшей конфигурации |
| `lab5_evaluation.cpp` | Итоговая оценка, предсказания и permutation importance |
| `lab5_utils.cpp` | Общие низкоуровневые функции разбора и форматирования |

## Сквозной запуск: классификация Autism

```sh
mkdir -p results

./build/prepare_data \
  --input data/Autism-Adult-Data.csv \
  --target Class/ASD \
  --task classification \
  --train-output results/train.csv \
  --test-output results/test.csv \
  --stats-output results/dataset_stats.json \
  --test-size 0.2 \
  --random-state 42 \
  --feature age
```

`--feature` необязателен. Для числового признака команда печатает минимум,
медиану, среднее, максимум, дисперсию и число пропусков; для категориального —
частоты категорий. Статистики исходных данных, train и test находятся отдельно
в JSON. Train/test сохраняют исходные значения и специальный столбец
`__lab5_index` с исходным номером строки. Это не готовые матрицы: преобразования
обучаются позже только на train или на train-части конкретного CV-фолда.

Подбор конфигураций двух семейств выполняется отдельно:

```sh
./build/tune_model \
  --train results/train.csv \
  --target Class/ASD \
  --preprocessing-config Lab5/configs/preprocessing.yaml \
  --config Lab5/configs/search_deep_forest.yaml \
  --results-output results/deep_search.csv \
  --best-config-output results/best_deep.yaml

./build/tune_model \
  --train results/train.csv \
  --target Class/ASD \
  --preprocessing-config Lab5/configs/preprocessing.yaml \
  --config Lab5/configs/search_shallow_forest.yaml \
  --results-output results/shallow_search.csv \
  --best-config-output results/best_shallow.yaml
```

Оба примера используют одинаковое пространство числа деревьев и размера листа;
в конфиге мелкого леса дополнительно перебирается `max_depth` 2 и 3. Grid search
последовательный. Фолды фиксируются по `cv.random_state`, и каждый кандидат
получает новые preprocessor и forest для каждого фолда. Поддерживаются
конфигурационные параметры random forest из примеров: глубина, число деревьев,
`max_features` (`all`, `sqrt` или целое число), размеры узлов, bootstrap,
размер bootstrap-выборки, seed и `n_jobs`. Для сетки доступны `values` и
целочисленный диапазон `start`/`stop`/`step`.

Итоговая оценка и permutation importance:

```sh
./build/evaluate_model \
  --train results/train.csv \
  --test results/test.csv \
  --target Class/ASD \
  --preprocessing-config Lab5/configs/preprocessing.yaml \
  --model-config results/best_deep.yaml \
  --metrics-output results/deep_metrics.csv \
  --predictions-output results/deep_predictions.csv \
  --feature-importance \
  --importance-repeats 5 \
  --importance-random-state 123 \
  --importance-output results/deep_importance.csv
```

Повторите команду с `best_shallow.yaml` и отдельными путями результатов.
Метрики классификации: accuracy, macro-precision, macro-recall и macro-F1.
Для регрессии `--task regression` и соответствующий scoring-конфиг дают MSE,
MAE и R². Таблица предсказаний включает индекс исходной строки и истинную/
предсказанную метку.

При permutation importance исходные значения одного столбца перемешиваются
между объектами test; затем уже обученная предобработка и модель используются
без повторного `fit`. Базовая метрика вычисляется один раз. Важность равна
ухудшению выбранной метрики с учётом направления оптимизации; отрицательные
значения сохраняются. Один генератор случайных чисел применяется ко всем
повторам, строки test восстанавливаются для каждого признака, результат
сортируется по убыванию средней важности.

## Форматы и ограничения

- Вход и сохранённые части — CSV, поддерживаются разделитель-запятая и
  кавычки вокруг полей; пропуски представлены `?` или пустыми ячейками.
- Конфигурационные файлы — YAML-подмножество для вложенных скалярных значений и
  однострочных списков. Сторонняя YAML-библиотека не требуется.
- Числовые признаки заполняются median/mean/zero и могут масштабироваться
  способами none/min-max/standard/robust. Категории заполняются самой частой
  категорией или отдельной `__MISSING__`; one-hot — по умолчанию. Неизвестная
  категория преобразуется в нулевой one-hot вектор (ordinal: `-1`).
- Полностью пустой обучающий признак приводит к явной ошибке; нулевой диапазон
  числового признака преобразуется без деления на ноль.
- Разбиение и CV стратифицированы для классификации. Классы, которых меньше
  числа фолдов, приводят к понятной ошибке.
- `tune_model` реализует grid search; случайный поиск из условия не реализован.

Автоматический вывод задачи можно переопределить явным `--task`; для бинарных
числовых меток (например, `0/1`) указывайте `--task classification`.

Для быстрой проверки ветки регрессии можно использовать числовой отклик
`result` из того же источника и конфиг `Lab5/configs/smoke_regression.yaml`:

```sh
./build/prepare_data --input data/Autism-Adult-Data.csv --target result \
  --task regression --train-output results/reg_train.csv \
  --test-output results/reg_test.csv --stats-output results/reg_stats.json
./build/tune_model --train results/reg_train.csv --target result \
  --preprocessing-config Lab5/configs/preprocessing.yaml \
  --config Lab5/configs/smoke_regression.yaml \
  --results-output results/reg_search.csv \
  --best-config-output results/reg_best.yaml
```
