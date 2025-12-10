# app.py
# CLI-обёртка для запуска извлечения стен в директории с изображениями.
import argparse
import json
import os
from walls_cv import process_image_file

def main():
    parser = argparse.ArgumentParser(description="Экстрактор стен плана помещения (прототип)")
    parser.add_argument("--input_dir", "-i", required=True, help="Директория с изображениями (JPG/PNG)")
    parser.add_argument("--output", "-o", default="results.json", help="Выходной JSON файл")
    parser.add_argument("--max_dim", type=int, default=1600, help="Максимальный размер изображения (пиксели). Масштабирует большие изображения.")
    args = parser.parse_args()

    inputs = []
    for fn in sorted(os.listdir(args.input_dir)):
        # Фильтруем поддерживаемые форматы изображений
        if fn.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
            inputs.append(os.path.join(args.input_dir, fn))

    results = []
    for path in inputs:
        print(f"Обработка {path} ...")
        try:
            res = process_image_file(path, max_dim=args.max_dim)
        except Exception as e:
            print(f"  ОШИБКА при обработке {path}: {e}")
            continue
        results.append(res)

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Завершено. Обработано {len(results)} изображений. Результаты сохранены в {args.output}")

if __name__ == '__main__':
    main()
