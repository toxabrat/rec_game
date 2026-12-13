# Playdeck Duo

**Во что сыграть дальше?** Playdeck показывает по одной игре, меняет подбор после каждого ответа и сохраняет понравившиеся игры в коллекцию.

[Смотреть видео](reports/playdeck-defense.mp4) · [Метрики и замеры](reports/METRICS.md)

## Быстрый запуск

```bash
docker compose up --build -d
```

[Открыть Яндекс Игры в Docker](http://127.0.0.1:8080/#start) · [Grafana](http://127.0.0.1:9071/d/playdeck/playdeck?kiosk)

## Запуск без Docker

Python 3.12. Признаки игр уже рассчитаны, GPU не нужен.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Выбери каталог и запусти команду. Для обоих каталогов сразу используй два терминала.

| Каталог | Команда | Открыть после запуска |
|---|---|---|
| Яндекс Игры · 42 игры | `python server.py --port 8774 --open` | [Яндекс Игры](http://127.0.0.1:8774/#start) |
| Steam · 200 игр | `python server.py --steam --metrics --open` | [Steam](http://127.0.0.1:8771/#start) |

Без `--port` Яндекс Игры открываются на [порту 8766](http://127.0.0.1:8766/#start).

## Метрики рекомендаций

На синтетических профилях Precision@5 составила **80,0%** для Яндекс Игр и **76,4%** для Steam. [Результаты по профилям и сравнение с каталогом](reports/METRICS.md).

`python -m experiments.jury` — проверка трёх профилей по заданию жюри.

## Мониторинг

[Grafana и Prometheus](deploy/monitoring/README.md) показывают доступность сервиса, нагрузку, ошибки и задержки.
