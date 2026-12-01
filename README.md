# РЖЯ-аватар — учебный прототип

Речь с микрофона → русский текст → начальная форма слова (pymorphy3) → жест из
датасета **Slovo** → скелет двух рук в окне OpenCV. Распознанный текст пишется
мелко внизу окна.

Это **прототип**, а не переводчик РЖЯ: 994 жеста (все уникальные классы
Slovo), по одному примеру на класс, только кисти рук (21 точка MediaPipe
каждая), без лица и корпуса.

## Быстрый старт (Windows PowerShell)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# если PowerShell запрещает активацию:
# Set-ExecutionPolicy -Scope Process Bypass
```

В VS Code: **File → Open Folder** → эта папка, затем выбрать интерпретатор
`.\.venv\Scripts\python.exe` (Ctrl+Shift+P → `Python: Select Interpreter`).
Готовые конфигурации лежат в `.vscode/launch.json` — запуск по **F5**.

Модель Vosk (`models/vosk-model-small-ru-0.22`) и файл точек рук
(`data/slovo_mediapipe.json`) уже подготовлены в проекте. Если их нет, см.
раздел «Данные».

## Три шага

Обязательный способ запуска — интерпретатором из `.venv` (активация не нужна):

```powershell
.\.venv\Scripts\python.exe step1_mic.py
.\.venv\Scripts\python.exe step2_show_sign.py --word привет
.\.venv\Scripts\python.exe step3_live.py
```

Вспомогательные команды:

```powershell
.\.venv\Scripts\python.exe step2_show_sign.py --list
.\.venv\Scripts\python.exe step3_live.py --whisper  # опция, нужен faster-whisper
```

## Микрофон с телефона

Просто подключить телефон кабелем недостаточно: Windows видит в нём накопитель
(MTP), а не микрофон. Нужно приложение, которое создаст в Windows виртуальное
устройство записи. Самый простой бесплатный вариант — **WO Mic**
([wolicheng.com/womic](https://wolicheng.com/womic)). Он отдаёт звук 48 кГц,
а прототип сам пересчитывает его в 16 кГц для Vosk.

Android + USB (низкая задержка):

1. Установите WO Mic на телефон (Google Play) и WO Mic Client на Windows.
2. На телефоне включите «Для разработчиков» и «Отладка по USB».
3. Подключите телефон кабелем с передачей данных; в диспетчере устройств
   должен появиться `ADB Interface`.
4. В приложении выберите транспорт **USB** и нажмите запуск.
5. В WO Mic Client: **Connection → Connect → USB → Connect**.
6. В Windows: Параметры → Система → Звук → Ввод → **WO Mic Device**.

Проверка и запуск именно с этого устройства:

```powershell
.\.venv\Scripts\python.exe step1_mic.py --list
.\.venv\Scripts\python.exe step1_mic.py --device "WO Mic"
.\.venv\Scripts\python.exe step3_live.py --device "WO Mic"
```

Вместо `"WO Mic"` можно указать индекс из `--list`. На iPhone USB-транспорт
WO Mic не поддерживается — используйте Wi-Fi (телефон и ПК в одной сети).
Альтернатива: **AudioRelay** (виртуальный микрофон `Virtual Mic`) через Wi-Fi
или USB-тетеринг.

В окнах OpenCV: `q` или `Esc` — выход.

## Данные Slovo

Датасет: [hukenovs/slovo](https://github.com/hukenovs/slovo),
[arXiv:2305.14527](https://arxiv.org/abs/2305.14527).

Что используется:

| Файл | Размер | Как получен |
|---|---|---|
| `data/annotations.csv` | 2.1 МБ | вырезан по HTTP Range из `slovo.zip` (16 ГБ), видео не скачивались |
| `data/slovo_mediapipe.json` | 1.2 ГБ | `python scripts/download_landmarks.py` |
| `models/vosk-model-small-ru-0.22` | ~45 МБ | [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) |

Проверенный формат `annotations.csv` (tab-separated, 20 400 строк):

```
attachment_id  text  user_id  height  width  length  train
```

Колонок `begin`/`end`, которые показаны в README репозитория, в этом файле
**нет** — там `length` в кадрах и только обрезанные ролики. В датасете 1000
классов по 20 примеров плюс служебный класс `no_event` (400 строк).

Список всех 1000 классов: `data/classes.txt` (по одному слову в строке) или
`python scripts/list_classes.py` (`--write` перезаписывает `data/classes.txt`).

Формат `slovo_mediapipe.json` (проверено на реальном файле):

```json
{
  "<attachment_id>": [
    {"hand 1": [{"x": 0.286, "y": 0.576, "z": 0.0}, ... 21 точка]},
    {"hand 1": [...], "hand 2": [...]}
  ]
}
```

* ключ — `attachment_id` из CSV, значение — список кадров обрезанного видео;
* в кадре может быть одна рука, две или (редко, из-за ошибки MediaPipe)
  ключ `hand 3` — он игнорируется;
* точка 0 — запястье, далее большой, указательный, средний, безымянный и
  мизинец (стандартный порядок MediaPipe Hands);
* `x` нормирован по ширине кадра, `y` — по высоте, поэтому при сборке подмножества
  `x` умножается на `width / height`, а затем жест центрируется по кадру и
  масштабируется по медианному RMS-радиусу (люди в кадре разного размера).

Подмножество собирается так:

```powershell
python scripts/build_signs.py   # -> data/signs.json, 994 жеста
```

`scripts/build_signs.py` потоково читает 1.2 ГБ JSON, не загружая его в память
целиком, и берёт по одному примеру на каждый класс из `annotations.csv`
(кроме `no_event`). Классы, различающиеся только регистром или «ё/е»,
склеиваются, поэтому из 1000 классов получается 994 жеста.

## Как устроено

```
step1_mic.py            шаг 1: Vosk -> текст в консоли
step2_show_sign.py      шаг 2: один жест в окне OpenCV
step3_live.py           шаг 3: речь -> леммы -> очередь жестов
avatar/config.py        пути и алиасы (мама -> мать)
avatar/speech.py        Vosk (потоково) и Whisper (по фразам, опция)
avatar/morph.py         pymorphy3: лемматизация и поиск слова
avatar/signs.py         загрузка signs.json, интерполяция кадров
avatar/render.py        скелет рук + кириллица через Pillow
scripts/download_landmarks.py   параллельная загрузка точек
scripts/build_signs.py          JSON -> нормализованное подмножество
scripts/inspect_remote_zip.py   чтение оглавления slovo.zip по HTTP Range
```

Если слова нет в словаре, окно показывает «слово не найдено: …». Дактиль по
буквам не реализован — это следующий шаг.

## Лицензия и цитирование

Данные распространяются не по Creative Commons, а по **собственной публичной
лицензии** — переработке CC BY-SA 4.0 с сохранением условий
([license/en_us.pdf](https://github.com/hukenovs/slovo/blob/master/license/en_us.pdf),
[текст на русском](https://github.com/hukenovs/slovo/blob/master/license/ru.pdf)).
Она требует указания авторов, ссылки на лицензию и распространения производных
материалов (например, извлечённых точек рук) на совместимых условиях. Это не
юридическая консультация.

Авторы датасета: **Alexander Kapitanov, Karina Kvanchiani, Alexander Nagaev,
Elizaveta Petrova** (SaluteDevices).

```bibtex
@inproceedings{kapitanov2023slovo,
    title={Slovo: Russian Sign Language Dataset},
    author={Kapitanov, Alexander and Kvanchiani, Karina and Nagaev, Alexander and Petrova, Elizaveta},
    booktitle={International Conference on Computer Vision Systems},
    pages={63--73},
    year={2023},
    organization={Springer}
}
```

## Ограничения и что не проверено

* 994 жеста, по одному примеру на класс; усреднение нескольких примеров не делалось.
* В словаре Slovo нет многих разговорных слов: «как», «дела», «спасибо»,
  «здравствуйте», «пожалуйста», «извините», «до свидания». Поэтому фраза
  «как дела» не показывается, хотя остальные 994 класса распознаются. Это
  состав датасета, а не неполная загрузка; для таких слов нужен дактиль или
  другой источник жестов.
* Анимация — линейная интерполяция между кадрами; fps = 30 (проверено на
  обрезанном ролике из `slovo.zip`: 63 кадра при 30 fps, `length` = число кадров).
* В `slovo_mediapipe.json` встречается `hand 3`; такие точки отброшены.
* Жест — статичная последовательность из датасета, без учёта контекста и
  грамматики РЖЯ.
* Микрофон и окно OpenCV проверяются при запуске; если устройства записи нет,
  `sounddevice` выдаёт `Error querying device -1`, шаг 3 пишет это в консоль.
  На машине, где собирался прототип, устройств ввода не было — шаги 1 и 3
  проверены только по загрузке модели и обработке ошибки, без живой речи.
* Whisper-бэкенд опционален и в этой среде не проверялся
  (`faster-whisper` под Python 3.14 может отсутствовать).
* Vosk-модель small — точность на спонтанной речи ограничена; для демонстрации
  лучше говорить короткими фразами.
