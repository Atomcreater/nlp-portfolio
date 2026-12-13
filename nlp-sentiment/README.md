# Классификация тональности SST-2

Эксперимент сравнивает логистическую регрессию с признаками TF-IDF (униграммы и биграммы) и дообученный BERT-tiny. Модели получают одни и те же 6 000 английских примеров на обучении и оцениваются на 872 примерах официальной выборки validation. Точные дубликаты с учётом регистра и пробелов исключаются из обучения. Метрики итоговой выборки не используются для выбора эпохи. Официальная выборка test не оценивается.

## Источники и запуск

- [Предобученный BERT-tiny, зафиксированная версия](https://huggingface.co/prajjwal1/bert-tiny/tree/6f75de8b60a9f8a2fdf7b69cbd86d9e64bcb3837). Нужны `config.json`, `vocab.txt` и `pytorch_model.bin` в папке `base/`.
- [Данные SST-2](https://huggingface.co/datasets/stanfordnlp/sst2/tree/main/data). Сохрани `train-00000-of-00001.parquet` как `data/train.parquet`, а `validation-00000-of-00001.parquet` как `data/validation.parquet`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python train.py --data data --checkpoint base --output results-reproduced
# На совместимом Apple Silicon можно добавить --device mps.
```

Метрики, матрицы ошибок, контрольные суммы данных и параметры запуска записываются в `metrics.json`. Веса и токенизатор сохраняются в `model/` рядом с метриками. Результат относится к этой выборке и одному запуску.

## Сервис инференса

**Англоязычный отзыв → FastAPI → BERT-tiny → класс и оценка уверенности**

Модель загружается при старте из сохранённых весов. В контейнере используются CPU и локальные файлы модели, а зависимости устанавливаются при сборке.

| Маршрут | Что делает |
|---|---|
| `GET /health` | Подтверждает готовность модели |
| `POST /predict` | Принимает `{"text":"An excellent film that I loved."}` и возвращает класс, оценку уверенности и идентификатор модели |
| `GET /docs` | Открывает Swagger UI с интерактивной отправкой запросов |

Пустые, слишком длинные или некорректные запросы получают HTTP 422. Предел составляют 2 000 символов и 64 токена вместе со служебными токенами. Поле `confidence` содержит значение softmax для выбранного класса.

После клонирования соберите сохранённые веса командой `python3 restore_weights.py` из папки `nlp-sentiment`. Скрипт проверяет SHA-256 и создаёт `results/model/model.safetensors`.

Из папки проекта:

```sh
python3 restore_weights.py
docker build -t bert-tiny-sentiment:1.0.0 .
docker run --rm -p 127.0.0.1:18080:8000 bert-tiny-sentiment:1.0.0
```

Открой [Swagger UI](http://127.0.0.1:18080/docs) или выполни в другом терминале:

```sh
curl -sS http://127.0.0.1:18080/predict \
  -H 'Content-Type: application/json' \
  -d '{"text":"An excellent film that I loved."}'
python3 smoke_api.py
```

Для запуска без Docker установи `requirements.txt` и `requirements-test.txt`, затем выполни `python -m uvicorn api:app --host 127.0.0.1 --port 18080`. Модульные тесты запускаются командой `python -m unittest -v`.

### Проверка контейнера

На Linux ARM64 прошли 9 HTTP-проверок. Готовность и OpenAPI вернули HTTP 200. Положительный отзыв получил класс POSITIVE с оценкой уверенности 0,975, отрицательный — NEGATIVE с confidence 0,954. Пять запросов с некорректным вводом вернули HTTP 422. Полный протокол находится в [results/api-smoke.json](results/api-smoke.json).
