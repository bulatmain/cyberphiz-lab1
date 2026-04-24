# Лабораторная работа №1 (CV, вариант «на тройку»): обнаружение огня и дыма  
**Студент:** Ахметшин Булат Рамилевич, группа М8О-403Б-22

---

## 1. Постановка задачи

Задача — **обнаружение и распознавание объектов** (object detection) на изображениях с двумя классами: `fire` (пламя) и `smoke` (дым). Типовое применение — раннее предупреждение возгораний в системах видеоаналитики:

- промышленных объектов (склады, цеха, электроподстанции),
- лесного мониторинга (вышки, дроны),
- «умных» зданий и транспорта.

В отличие от классификации, detection даёт **bounding box**, что важно оператору (где именно очаг) и для автоматической реакции (наведение PTZ-камеры, привязка к карте, SMS/звонок).

## 2. Датасет

**FireSmoke Detection YOLOv9** — [https://www.kaggle.com/datasets/roscoekerby/firesmoke-detection-yolo-v9](https://www.kaggle.com/datasets/roscoekerby/firesmoke-detection-yolo-v9).

Почему он:

- Реальная задача — изображения из разных условий, что повышает обобщаемость.
- Готовый YOLO-формат (аннотации `class cx cy w h` нормализованные), совместимый с ultralytics «из коробки».
- Сбалансированы оба класса (`fire`, `smoke`).
- Умеренный размер — подходит для обучения за разумное время на одной GPU.

## 3. Метрики


| Метрика                            | Почему выбрана                                                                                |
| ---------------------------------- | --------------------------------------------------------------------------------------------- |
| **[mAP@0.5](mailto:mAP@0.5)**      | Стандарт для detection, показывает общую правильность локализации при не слишком строгом IoU. |
| **[mAP@0.5](mailto:mAP@0.5):0.95** | Более строгая, усреднена по 10 порогам IoU — отражает качество bbox.                          |
| **Precision**                      | Ложные срабатывания отвлекают оператора и дискредитируют систему.                             |
| **Recall**                         | Пропуск очага пожара = прямой ущерб.                                                          |
| **F1**                             | Сбалансированная оценка при возможном дисбалансе классов.                                     |


## 4. Структура репозитория

```
lab1-cv-firesmoke-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/firesmoke.yaml            # YOLO data config
├── scripts/
│   ├── download_data.py              # Kaggle API → сырой датасет
│   ├── prepare_data.py               # раскладка в YOLO layout
│   ├── train_baseline.py             # обучение yolo11{n,s,m} (пункт 2)
│   ├── train_improved.py             # 5 гипотез + финальный улучшенный (пункт 3)
│   ├── evaluate.py                   # сводные метрики → reports/*.md
│   └── infer.py                      # инференс на примерах
├── notebooks/                        # EDA и эксперименты в Jupyter (опционально)
├── src/custom_detector/              # собственная имплементация (пункт 4)
│   ├── model.py                      # SSD-like на MobileNetV3-Small
│   ├── dataset.py                    # YOLO-labels → PyTorch Dataset
│   ├── loss.py                       # Focal + GIoU + anchor matching
│   ├── train.py
│   └── eval.py                       # mAP через torchmetrics.detection
└── reports/
    ├── baseline.md                   # сравнение трёх YOLOv11
    ├── hypotheses.md                 # гипотезы улучшения
    └── custom_vs_yolo.md             # собственная модель vs ultralytics
```

## 5. Установка

Требуется **Python 3.10+** и NVIDIA GPU (рекомендуется CUDA 12.x) или Apple Silicon (MPS).

```bash
git clone <url> lab1-cv-firesmoke-detection
cd lab1-cv-firesmoke-detection

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# torch под свою CUDA — см. https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

### Kaggle API ключ

1. [https://www.kaggle.com/settings](https://www.kaggle.com/settings) → **Create New API Token** — скачается `kaggle.json`.
2. Положить в `~/.kaggle/kaggle.json`, выставить права `chmod 600 ~/.kaggle/kaggle.json`.

## 6. Полный пайплайн воспроизведения

### 6.1. Подготовка данных

```bash
python scripts/download_data.py       # datasets/firesmoke_raw
python scripts/prepare_data.py        # datasets/firesmoke/{images,labels}/{train,val,test}
```

### 6.2. Пункт 2 — бейзлайн из трёх YOLOv11 моделей

```bash
python scripts/train_baseline.py --model yolo11n.pt --epochs 10 --imgsz 640
python scripts/train_baseline.py --model yolo11s.pt --epochs 10 --imgsz 640
python scripts/train_baseline.py --model yolo11m.pt --epochs 10 --imgsz 640

python scripts/evaluate.py --prefix baseline_ --out reports/baseline.md \
    --title "Бейзлайн: сравнение YOLOv11 моделей"
```

Сводная таблица → `[reports/baseline.md](reports/baseline.md)`.

### 6.3. Пункт 3 — гипотезы и улучшенный бейзлайн

```bash
for exp in aug_strong hires adamw freeze balance; do
    python scripts/train_improved.py --experiment $exp --epochs 10
done
python scripts/train_improved.py --experiment final --epochs 10 --imgsz 960

python scripts/evaluate.py --prefix improved_ --out reports/hypotheses.md \
    --title "Гипотезы: результаты"
```

Отчёт → `[reports/hypotheses.md](reports/hypotheses.md)`.

### 6.4. Пункт 4 — собственная имплементация

Голая версия (пункты 4a–4e):

```bash
python -m src.custom_detector.train --epochs 10 --aug none
python -m src.custom_detector.eval \
    --weights runs/custom/none/best.pth --row-name custom_none
```

С аугментациями из улучшенного бейзлайна (пункты 4f–4j):

```bash
python -m src.custom_detector.train --epochs 10 --aug strong
python -m src.custom_detector.eval \
    --weights runs/custom/strong/best.pth --row-name custom_strong_aug
```

Итоговая сравнительная таблица (своя модель vs YOLOv11) — `[reports/custom_vs_yolo.md](reports/custom_vs_yolo.md)`.

### 6.5. Инференс

```bash
python scripts/infer.py \
    --weights runs/detect/improved_final/weights/best.pt \
    --source datasets/firesmoke/images/test \
    --conf 0.25
```

Результаты: `runs/detect/predict/` (аннотированные JPG + YOLO-txt с bbox).

## 7. Итоговые выводы

### Пункт 2 — бейзлайн

Обучение 10 эпох, imgsz=640, RTX 5060.


| Модель  | [mAP@0.5](mailto:mAP@0.5) | [mAP@0.5](mailto:mAP@0.5):0.95 |
| ------- | ------------------------- | ------------------------------ |
| yolo11n | **0.6712**                | **0.3836**                     |
| yolo11s | 0.6670                    | 0.3804                         |
| yolo11m | 0.5790                    | 0.3218                         |


Лучший результат — **yolo11n**: при 10 эпохах маленькая модель сходится быстрее. yolo11m не успел выйти на плато.

### Пункт 3 — гипотезы

Из 5 гипотез подтверждены 2:

- **H4 (freeze backbone)**: +1.1 п.п. [mAP@0.5](mailto:mAP@0.5):0.95 → 0.391.
- **H5 (balance cls=1.5)**: лучший результат, [mAP@0.5](mailto:mAP@0.5) = **0.704**, [mAP@0.5](mailto:mAP@0.5):0.95 = **0.400**.

Не подтверждены H1 (aug_strong), H2 (hires), H3 (AdamW) — при 10 эпохах эти улучшения не успевают отработать.

### Пункт 4 — собственная модель

SSD-like на MobileNetV3-Small, 10 эпох:


| Модель                  | [mAP@0.5](mailto:mAP@0.5) | [mAP@0.5](mailto:mAP@0.5):0.95 |
| ----------------------- | ------------------------- | ------------------------------ |
| custom_none             | 0.5298                    | 0.2360                         |
| custom_strong_aug       | 0.5076                    | 0.2146                         |
| improved_balance (YOLO) | **0.7039**                | **0.4003**                     |


Разрыв **17 п.п.** по [mAP@0.5](mailto:mAP@0.5) — ожидаемый результат: одношкальный детектор с ImageNet pretrain vs мультимасштабный YOLOv11 с COCO pretrain + EMA + продвинутые аугментации.

## 8. Воспроизводимость

- Все скрипты принимают CLI-параметры, включая `--seed` (по умолчанию `42`).
- Версии зависимостей зафиксированы в `requirements.txt`.
- Датасет воспроизводимо скачивается через Kaggle API (скрипт идемпотентный).
- Логи обучения и веса сохраняются в `runs/` (в `.gitignore`).

