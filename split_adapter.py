#!/usr/bin/env python3
"""Нарезает большой файл на куски по 20 МиБ (лимит GitHub: 25 МБ на файл при загрузке через сайт).

    python split_adapter.py model/adapter_model.safetensors          # куски .part000, .part001, ... и файл .sha256
    python split_adapter.py model/adapter_model.safetensors --mb 10

В репозиторий кладут куски и .sha256, сам adapter_model.safetensors не коммитят. predict.py соберёт файл обратно при запуске
и сверит контрольную сумму.
"""
import argparse
import hashlib
import os
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--mb", type=float, default=20, help="размер куска в МиБ (по умолчанию 20)")
    args = ap.parse_args()
    if not os.path.isfile(args.path):
        sys.exit(f"файл не найден: {args.path}")
    chunk = int(args.mb * 1024 * 1024)
    h, n = hashlib.sha256(), 0
    with open(args.path, "rb") as f:
        while True:
            data = f.read(chunk)
            if not data:
                break
            h.update(data)
            with open(f"{args.path}.part{n:03d}", "wb") as out:
                out.write(data)
            n += 1
    with open(args.path + ".sha256", "w", encoding="utf-8") as f:
        f.write(h.hexdigest() + "\n")
    print(f"готово: {n} кусков по <= {args.mb:g} МиБ, контрольная сумма в {args.path}.sha256")


if __name__ == "__main__":
    main()
