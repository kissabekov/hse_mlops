# Прогноз цены жилья Airbnb в Лондоне

Учебный проект по курсу MLOps (НИУ ВШЭ). Модель решает задачу регрессии и по признакам объявления предсказывает цену за ночь.

## Данные

- Файл `s3://mlops26-course-bucket/prepared/listings.csv` в Yandex Object Storage.
- Три снимка данных Inside Airbnb по Лондону за март (train), июнь (validation) и сентябрь (test) 2026 года.
- Целевая переменная `price`.
- Числовые признаки `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`.
- Категориальные признаки `neighbourhood_cleansed`, `property_type`, `room_type`.
- Идентификатор объявления (`listing_id`) и дата снимка (`snapshot_date`) не используются в качестве признаков модели.

Данные загружаются непосредственно из S3 при каждом запуске, поэтому хранить их в репозитории не нужно.

## Модель и результаты

В первом ноутбуке сравниваю прогноз по медиане с Ridge, ExtraTrees и бустингом на логарифме цены. Основной метрикой для выбора модели считаю MAE на validation.

| Модель | MAE на validation | RMSE на validation |
| --- | ---: | ---: |
| Медиана | 158,70 | 463,68 |
| Ridge | 112,41 | 416,68 |
| ExtraTrees | 92,31 | 332,22 |
| Бустинг на логарифме цены | 91,67 | 407,53 |

По результатам сравнения я выбрал бустинг на логарифме цены, поскольку он показал наименьшее значение MAE на validation. На выборке test получил MAE = 84,45, RMSE = 429,92 и R² = 0,16. Для базового прогноза по медиане на той же выборке test MAE = 145,46.

Модель превосходит базовый прогноз по MAE, но допускает значительные ошибки при прогнозировании стоимости дорогих объявлений, поэтому значение RMSE остается высоким.

## Структура

| Файл | Что делает |
| --- | --- |
| `01_models.ipynb` | Загрузка данных, сравнение моделей и оценка качества |
| `02_pipeline.ipynb` | Создание Pipeline, сохранение и загрузка `model.pkl` |
| `src/data.py` | Загрузка данных из S3, разбиение по снимкам и определение набора признаков |
| `src/model.py` | Создание Pipeline с выбранной моделью |
| `src/train.py` | Обучение Pipeline и сохранение `model.pkl` |
| `src/api.py` | Загрузка `model.pkl` и обработка запросов `POST /predict` |
| `Dockerfile.train` | Конфигурация образа для обучения |
| `Dockerfile.api` | Конфигурация образа для API |
| `compose.yaml` | Запуск обоих контейнеров с общим volume |
| `request.json` | Пример запроса к API |
| `requirements.txt` | Зависимости для обучения и работы API |
| `requirements-notebooks.txt` | Зависимости для работы с ноутбуками |

## Настройка S3

Yandex Object Storage поддерживает интерфейс S3, поэтому для подключения используются стандартные переменные окружения с префиксом `AWS_`.

Создайте файл `.env` на основе `.env.example` и укажите свои ключи доступа в первых двух строках. Остальные параметры уже заполнены. Если у вас остался файл `.env` от прежней версии проекта, замените в нем значение `S3_KEY` на `prepared/listings.csv`.

| Переменная | Значение |
| --- | --- |
| `AWS_ACCESS_KEY_ID` | идентификатор ключа |
| `AWS_SECRET_ACCESS_KEY` | секретный ключ |
| `AWS_DEFAULT_REGION` | `ru-central1` |
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |

Ключи доступа хранятся только в файле `.env`, который не включается в репозиторий и Docker-образы.

## Запуск ноутбуков

Ноутбуки сохранены с результатами выполнения, поэтому ознакомиться с ними можно непосредственно на GitHub.

Для повторного запуска нужны Python 3.12 и заполненный файл `.env` в корне проекта. Установите зависимости и запустите JupyterLab из корня проекта.

```bash
pip install -r requirements-notebooks.txt
jupyter lab
```

Ноутбуки можно запускать независимо друг от друга, последовательно выполняя ячейки сверху вниз. Второй ноутбук создает файл `artifacts/model.pkl`, который в Git не хранится.

## Запуск в Docker

Для запуска нужны работающий Docker Desktop и заполненный файл `.env`.

```bash
docker compose up --build
```

Сначала сервис `train` загружает данные из S3, обучает Pipeline и выводит метрики. После обучения он сохраняет файлы `model.pkl` и `metrics.json` в volume `model` и завершается с кодом 0.

После этого запускается сервис `api`, доступный на порту 8000. Сервис загружает обученную модель из общего volume и использует ее для прогнозирования без повторного обучения.

Чтобы посмотреть метрики обучения и содержимое volume, воспользуйтесь следующими командами.

```bash
docker compose logs train
docker compose exec api ls -lh /model
```

Для остановки контейнеров и удаления volume используйте следующую команду.

```bash
docker compose down -v
```

## Пример запроса

Запрос из Linux и macOS

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" --data-binary @request.json
```

Запрос из Windows PowerShell

```powershell
curl.exe -X POST http://localhost:8000/predict -H "Content-Type: application/json" --data-binary "@request.json"
```

Ответ сервиса

```json
{"price": 269.24, "currency": "GBP"}
```

Отправить запрос из браузера можно на странице http://localhost:8000/docs.

Проверить работу сервиса можно по адресу http://localhost:8000/health.

## Запуск без Docker

Установите зависимости из `requirements.txt`, заполните файл `.env` и запустите обучение модели и API из корня проекта.

```bash
python -m src.train
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

При локальном запуске модель и метрики сохраняются в папку `artifacts`.
