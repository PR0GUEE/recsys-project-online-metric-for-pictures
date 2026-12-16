# Как повторить проверку на официальном тесте

Новый запуск использует исходные CatBoost-модели из GitHub e3418d0 и заново обучает три варианта PairLogit на тех же парах. В [плане](HOLDOUT_PLAN.md) записаны сравнения. Все файлы с текстами и построчными оценками остаются в рабочем каталоге. В GitHub их отправлять не требуется.

## Подготовка

Выполните из корня проекта команды из [инструкции к данным](experiments/metric_baselines/README.md#запуск) до создания `data/qilin/test_ids.json` включительно. Оставьте оба исходных файла с логами и все пять частей notes. Скрипт проверяет SHA-256 всех семи файлов по [снимку Qilin](https://huggingface.co/datasets/THUIR/Qilin/tree/2d79000cef450b99f6423357ce86e5c132d32dd5). Здесь нужны настоящие метки официального теста. Предыдущая инструкция для validation использовала только его идентификаторы.

Дальше выполняйте команды в одной оболочке из каталога `experiments/metric_baselines`. Для вычислений использованы Python 3.12.16 и зависимости из `requirements.txt`. Для эмбеддингов установите дополнительные пакеты и скачайте [закреплённую версию multilingual-e5-base](https://huggingface.co/intfloat/multilingual-e5-base/tree/d128750597153bb5987e10b1c3493a34e5a4502a). Для каждого нового опыта используйте отдельный рабочий каталог. Понадобится несколько гигабайт свободного места.

~~~bash
P="$PWD/.venv/bin/python"
"$P" -m pip install torch==2.13.0 transformers==5.22.2 sentencepiece==0.2.3
export QILIN_ROOT="$(mktemp -d "$PWD/qilin-run.XXXXXXXX")"
W="$QILIN_ROOT/work/qilin_study"
D="$QILIN_ROOT/work/qilin_data"
O="$QILIN_ROOT/outputs/holdout"
E5="$QILIN_ROOT/e5"
mkdir -p "$W" "$D" "$O" "$E5"
ln -s "$PWD/data/qilin/notes" "$W/notes"
ln -s "$PWD/data/qilin/search_train/train-00000-of-00001.parquet" "$D/"
cp data/qilin/test_ids.json "$D/search_test_identifiers.json"
REV=d128750597153bb5987e10b1c3493a34e5a4502a
for name in config.json tokenizer.json tokenizer_config.json special_tokens_map.json sentencepiece.bpe.model model.safetensors; do
  curl -fL --retry 3 "https://huggingface.co/intfloat/multilingual-e5-base/resolve/$REV/$name" -o "$E5/$name"
done
~~~

## Эксперимент

~~~bash
"$P" -B -m unittest discover -v
"$P" -B study_data.py
"$P" -Bu run_holdout.py --test data/qilin/search_test/train-00000-of-00001.parquet \
  --model "$E5" --output "$O"
~~~

В одном процессе сначала вычисляются признаки и прогнозы, затем проверяется совпадение всех трёх метрик для основных сравнений, X, Y, Qilin и click_both на validation с точностью 10⁻¹⁰, после чего оценивается test. Чтение меток теста происходит при сборке данных. Они хранятся отдельно от передаваемых в ранкер колонок. `holdout_data.SAFE` разрешает идентификаторы, время начала, запрос и позицию. Векторы запросов считаются по одной фразе, не обучаются и не используют оценки. В качестве источников подсказок доступны исключительно фразы из train. В модели истории используются завершившиеся сессии из train. Скрипт не обновляет историю после каждого запроса test.

Флаг `--stage` позволяет отдельно выполнить `prepare`, `train`, `predict`, `cosine` и `eval` в этом порядке. Для повторного запуска после изменения модели или данных создайте новый рабочий каталог. Предобученные варианты `conf_*.cbm` из `models/holdout` можно скопировать в `$W/conf` вместе с `results/holdout/confidence_train.json` и пропустить этап train. Для инференса используйте первые 15 столбцов в порядке `results/features.json`.

На машине с MPS исходный код автоматически выбирает его для E5. Замеры здесь получены на CPU. Малые численные расхождения могут поменять порядок близких кандидатов. В `val/reproduction.csv` сохранены старые и заново рассчитанные показатели.

## Слепая оценка на validation

~~~bash
"$P" -B run_holdout.py --output "$O" --stage sbs
"$P" -B sbs_review.py prepare "$W" "$W/human_sbs" --seed 20261215
~~~

Две формы остаются локальными. Передавайте участнику только его HTML-файл. Ключ и исходные карточки нужны организатору. См. [порядок оценки и подсчёта](experiments/metric_baselines/SBS.md). Данные этих форм не входят в агрегаты теста.

## Как читать результаты

- `val/metrics.csv` и `test/metrics.csv` содержат по одной строке на вариант. Значения `like`, `click`, `long` — средние NDCG@10 по всем запросам. `conditional` — LikeNDCG@10 только по запросам с лайком. `liked` считает запросы с лайком, `likes` — лайкнутые пары. `hit1/3/5` дают доли, суффикс `_count` обозначает число запросов.
- `differences.csv` даёт разности model минус control в шкале 0–1. Для перевода в процентные пункты умножьте на 100. Суффиксы `_lo` и `_hi` задают обычные парные 95% интервалы. Поля `adjusted_lo/hi` заполнены только для трёх основных разностей LikeNDCG. `different5` относится к изменению упорядоченной пятёрки, `better/worse` — к направлению изменения LikeNDCG@10.
- `slices.csv` содержит те же метрики в подгруппах. Частоты 0, 1, 2–4 и 5+ соответствуют `unseen`, `once`, `two_to_four` и `five_plus`. Длина измеряется числом уникальных оставшихся постов. `multi` как подгруппа означает несколько фраз с реакциями, как имя модели — обучение по составной метке.
- `audit.json` показывает объём лога, покрытие подсказок, сохранение точного совпадения, границы времени и хеш плана. `confidence_train.json` показывает реальную область изменения весов. На тесте нет перебора гиперпараметров.
