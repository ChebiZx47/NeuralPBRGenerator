# Neural PBR Texture Generator

**Neural PBR Texture Generator** — дополнение для Blender, предназначенное для автоматической генерации PBR-текстур на основе входного изображения Albedo с использованием нейронной сети Multi-Head U-Net.

Дополнение позволяет получить несколько карт текстур из одного изображения и автоматически создать материал в Blender с подключёнными картами.

---

# Русский

## О проекте

Neural PBR Texture Generator — программное дополнение для Blender, использующее нейронную сеть для автоматизированного создания PBR-текстур.

В качестве входных данных пользователь предоставляет изображение Albedo. После обработки нейронная сеть генерирует набор карт, которые можно использовать для создания реалистичных материалов в трёхмерных сценах.

Проект ориентирован на упрощение подготовки материалов и сокращение объёма ручной работы при создании трёхмерных объектов.

## Основные возможности

- Генерация PBR-карт по одному входному изображению Albedo.
- Использование нейронной сети архитектуры Multi-Head U-Net.
- Поддержка генерации четырёх карт:
  - **Albedo** — цветовая карта поверхности.
  - **Normal** — карта нормалей.
  - **Roughness** — карта шероховатости.
  - **Height** — карта высот.
- Автоматическое создание материала в Blender.
- Автоматическое подключение полученных карт к узлам материала.
- Выбор пользователем входного изображения и директории сохранения результатов.
- Асинхронное выполнение генерации, позволяющее не блокировать интерфейс Blender на время обработки.
- Использование CUDA при наличии совместимого графического процессора с возможностью перехода на CPU.

## Используемые технологии

- Blender Python API.
- Python.
- PyTorch.
- CUDA.
- NumPy.
- OpenCV.
- Multi-Head U-Net.

## Требования

- Blender 5.3 или новее.
- Операционная система Windows.
- Подключение к интернету при первой установке необходимых Python-зависимостей.
- Графический процессор с поддержкой CUDA рекомендуется для ускорения генерации.

При отсутствии совместимого CUDA-устройства обработка может выполняться на центральном процессоре, однако время генерации будет больше.

## Установка

1. Скачайте архив `NeuralPBRGenerator.zip` из раздела **Releases** репозитория.
2. Запустите Blender.
3. Откройте меню **Edit → Preferences → Add-ons**.
4. Нажмите кнопку **Install from Disk**.
5. Выберите скачанный ZIP-архив.
6. Включите дополнение **Neural PBR Texture Generator**.

После установки панель дополнения станет доступна в 3D Viewport во вкладке боковой панели **Neural PBR**.

При первом запуске генерации дополнение автоматически подготовит необходимые Python-зависимости. Для этого требуется подключение к интернету.

## Использование

1. Откройте 3D Viewport в Blender.
2. Перейдите во вкладку **Neural PBR** боковой панели.
3. Выберите входное изображение Albedo.
4. Укажите директорию для сохранения результатов.
5. Нажмите **Generate PBR**.
6. Дождитесь завершения обработки.

После успешной генерации дополнение сохранит полученные карты текстур и создаст материал, автоматически подключив их к соответствующим узлам шейдера.

Если директория сохранения не указана, используется стандартная директория:

`%LOCALAPPDATA%\NeuralPBRGenerator\Output`

Python-зависимости устанавливаются в:

`%LOCALAPPDATA%\NeuralPBRGenerator\PythonPackages`

## Результат генерации

В результате обработки входного изображения формируются четыре текстурные карты:

| Файл | Назначение |
|---|---|
| `albedo.png` | Цвет поверхности |
| `normal.png` | Детализация направления нормалей |
| `roughness.png` | Характеристики шероховатости |
| `height.png` | Информация о высоте поверхности |

Сгенерированные карты используются для автоматического формирования материала в Blender.

## Структура проекта

```text
NeuralPBRGenerator/
├── addon/
│   └── neural_pbr_generator/
│       ├── engine/
│       │   ├── bootstrap.py
│       │   ├── inference.py
│       │   └── model.py
│       ├── models/
│       ├── config.py
│       ├── operators.py
│       ├── panels.py
│       ├── properties.py
│       └── __init__.py
├── release/
├── README.md
├── LICENSE
└── .gitignore
```

## Распространение модели

Исходный код дополнения размещается в репозитории. Файл обученных весов нейронной сети не хранится непосредственно в Git-репозитории из-за его большого размера.

Готовый архив дополнения, содержащий необходимые файлы модели, распространяется отдельно в разделе **Releases**.

## Лицензия

Исходный код проекта распространяется на условиях лицензии MIT. Подробности приведены в файле [LICENSE](LICENSE).

---

# English

## About

Neural PBR Texture Generator is a Blender add-on designed to automatically generate PBR texture maps from an input Albedo image using a Multi-Head U-Net neural network.

The add-on generates multiple texture maps from a single image and automatically creates a Blender material with the generated maps connected to the appropriate shader nodes.

The project aims to simplify material creation and reduce manual work in 3D asset production.

## Features

- PBR texture generation from a single Albedo image.
- Multi-Head U-Net neural network architecture.
- Generation of four texture maps:
  - **Albedo** — surface color map.
  - **Normal** — surface normal map.
  - **Roughness** — surface roughness map.
  - **Height** — surface height map.
- Automatic material creation in Blender.
- Automatic connection of generated maps to shader nodes.
- User-defined input image and output directory.
- Asynchronous inference without blocking the Blender interface.
- CUDA acceleration when a compatible GPU is available, with CPU fallback.

## Technologies

- Blender Python API.
- Python.
- PyTorch.
- CUDA.
- NumPy.
- OpenCV.
- Multi-Head U-Net.

## Requirements

- Blender 5.3 or later.
- Windows operating system.
- Internet connection for the initial installation of required Python dependencies.
- A CUDA-compatible GPU is recommended for faster inference.

If CUDA is unavailable, inference can run on the CPU, although processing will take longer.

## Installation

1. Download `NeuralPBRGenerator.zip` from the repository's **Releases** section.
2. Launch Blender.
3. Open **Edit → Preferences → Add-ons**.
4. Click **Install from Disk**.
5. Select the downloaded ZIP archive.
6. Enable **Neural PBR Texture Generator**.

After installation, the add-on panel is available in the 3D Viewport sidebar under the **Neural PBR** tab.

On the first generation run, the add-on automatically prepares the required Python dependencies. An internet connection is required for this step.

## Usage

1. Open the 3D Viewport in Blender.
2. Open the **Neural PBR** tab in the sidebar.
3. Select an input Albedo image.
4. Choose an output directory.
5. Click **Generate PBR**.
6. Wait for the generation process to finish.

After successful inference, the add-on saves the generated texture maps and creates a Blender material with the maps connected to the corresponding shader nodes.

If no output directory is specified, the default directory is:

`%LOCALAPPDATA%\NeuralPBRGenerator\Output`

Python dependencies are installed into:

`%LOCALAPPDATA%\NeuralPBRGenerator\PythonPackages`

## Generated Output

The add-on generates four texture maps:

| File | Description |
|---|---|
| `albedo.png` | Surface color |
| `normal.png` | Surface normal details |
| `roughness.png` | Surface roughness information |
| `height.png` | Surface height information |

These maps are used to automatically create a material in Blender.

## Project Structure

```text
NeuralPBRGenerator/
├── addon/
│   └── neural_pbr_generator/
│       ├── engine/
│       │   ├── bootstrap.py
│       │   ├── inference.py
│       │   └── model.py
│       ├── models/
│       ├── config.py
│       ├── operators.py
│       ├── panels.py
│       ├── properties.py
│       └── __init__.py
├── release/
├── README.md
├── LICENSE
└── .gitignore
```

## Model Distribution

The add-on source code is hosted in this repository. The trained neural network checkpoint is not stored directly in the Git repository due to its large file size.

The complete installable add-on archive, including the required model files, is distributed separately through the **Releases** section.

## License

The project's source code is distributed under the MIT License. See the [LICENSE](LICENSE) file for details.