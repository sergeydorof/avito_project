#!/usr/bin/env python3
"""Цена, которую назвал ПОКУПАТЕЛЬ в диалоге объявления (или NONE): инференс дообученной Qwen3.5-4B.

Запуск (нужна видеокарта NVIDIA):
    python predict.py путь/к/test.csv

На вход: csv с колонками chat_id, vertical (Goods/Transport/Realty/Services), payload (JSON-список реплик {"side": bool, "text": str}).
На выходе: answer.csv (UTF-8, разделитель запятая, заголовок chat_id,target_price, по одной строке на chat_id).

Опции:
    --model_dir DIR     папка с весами (по умолчанию «model» рядом со скриптом). Два варианта содержимого:
                          * адаптер: adapter_config.json + adapter_model.safetensors (+ необязательно tokenizer.json: без него токенайзер берётся у базовой
                            модели). adapter_model.safetensors можно положить кусками adapter_model.safetensors.part000, .part001, ... (+ .sha256), например
                            из-за лимита GitHub на размер файла: скрипт соберёт файл сам (нарезка: split_adapter.py). Базовая Qwen3.5-4B скачивается
                            с Hugging Face (нужен интернет при первом запуске) и грузится в 4-bit, как при обучении и проверке качества;
                          * полная модель после слияния (config.json + *.safetensors + токенайзер): интернет не нужен, ~9 ГБ.
    --output FILE       куда писать (по умолчанию answer.csv в текущей папке)
    --batch_size N      размер батча генерации (по умолчанию 8; при нехватке памяти батч сам делится на одиночные запросы)
    --base_model ID     базовая модель для режима «адаптер» (по умолчанию из adapter_config.json: Qwen/Qwen3.5-4B; можно локальный путь)
    --dtype             float16 (по умолчанию; так проверялось качество) или bfloat16 (только Ampere и новее)
    --4bit              загрузить и полную модель в 4-bit (для карт с малой памятью; ответы могут чуть отличаться)

Промпт, нормализация пробелов и ужатие длинных диалогов скопированы из ноутбуков обучения: модель обучена именно на них, менять их нельзя.
"""
import argparse
import csv
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(it, **kwargs):
        return it

MAX_LEN = 1024            # токенов в промпте (как в ноутбуках)
MSG_CHAR_CAP = 800        # максимум символов в одной реплике
END = "<|im_end|>"
DEFAULT_BASE = "Qwen/Qwen3.5-4B"
tokenizer = None
END_ID, EOS_IDS = None, []

# Нестандартные пробелы (\xa0, узкий неразрывный, en/em и т.п.) -> обычный пробел; zero-width -> удалить.
_SPACES = re.compile("[\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]")
_ZERO = re.compile("[\u200b-\u200d\u2060\ufeff]")

def unify_spaces(s):
    return _SPACES.sub(" ", _ZERO.sub("", str(s)))

def normalize_text(s):
    return unify_spaces(s).strip()

def parse_payload(payload_str):
    """Диалог как список {side, text}; текст реплик нормализован так же, как таргет."""
    return [{"side": bool(m["side"]), "text": normalize_text(m.get("text") or "")} for m in json.loads(payload_str)]


PROMPT = """Из переписки объявления (категория: {vertical}) извлеки цену, которую назвал ПОКУПАТЕЛЬ как приемлемую для себя.
Если покупатель своей суммы не назвал — NONE. Если цен несколько — максимальная (для диапазона — верхняя граница).
Скидка, доставка и доплата сами по себе ценой не считаются.
Верни цену так, как она написана в сообщении покупателя (регистр, пробелы, валюта, «к»/«тыс»), без слов «за», «до», «максимум», без точки и вопросительного знака.
Ответ — только цена или NONE."""

ANSWER_RESERVE = 32   # токенов под ответ + запас
VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def dialog_lines(payload_str):
    lines = []
    for m in parse_payload(payload_str):
        role = "Продавец" if m["side"] else "Покупатель"
        text = m["text"]
        if len(text) > MSG_CHAR_CAP:
            text = text[:MSG_CHAR_CAP] + "…"
        lines.append(f"{role}: {text}")
    return lines


def render_prompt(vertical, dialog_text):
    messages = [
        {"role": "system", "content": PROMPT.format(vertical=vertical)},
        {"role": "user", "content": f"Диалог:\n{dialog_text}"},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


_fixed_cache = {}
def fixed_tokens(vertical):
    if vertical not in _fixed_cache:
        _fixed_cache[vertical] = len(tokenizer(render_prompt(vertical, ""), add_special_tokens=False)["input_ids"])
    return _fixed_cache[vertical]


def fit_lines(lines, budget):
    """Если диалог не влезает: первая реплика + реплики ПОКУПАТЕЛЯ (в них цена), затем реплики
    продавца с конца, пока есть место. Пропуски помечаются [...], порядок реплик сохраняется."""
    if not lines:
        return lines
    lens = [len(ids) + 1 for ids in tokenizer(lines, add_special_tokens=False)["input_ids"]]
    if sum(lens) <= budget:
        return lines
    keep, used = {0}, lens[0] + 4
    is_buyer = lambda i: lines[i].startswith("Покупатель:")
    rest = list(range(len(lines) - 1, 0, -1))
    for i in [i for i in rest if is_buyer(i)] + [i for i in rest if not is_buyer(i)]:
        if used + lens[i] + 4 <= budget:      # +4: возможный маркер [...]
            keep.add(i)
            used += lens[i] + 4
    out, prev = [], -1
    for i in sorted(keep):
        if i != prev + 1:
            out.append("[...]")
        out.append(lines[i])
        prev = i
    if prev != len(lines) - 1:
        out.append("[...]")
    return out


def build_prompt_ids(vertical, payload_str):
    """Один и тот же промпт для обучения и для инференса."""
    budget = MAX_LEN - fixed_tokens(vertical) - ANSWER_RESERVE
    lines = fit_lines(dialog_lines(payload_str), budget)
    text = render_prompt(vertical, "\n".join(lines))
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def clean_prediction(pred):
    if not pred:
        return "NONE"
    first_line = next((normalize_text(l) for l in pred.splitlines() if normalize_text(l)), "")
    cleaned = first_line.strip('"').strip("'").rstrip("?").strip()
    return "NONE" if cleaned == "" or cleaned.upper() == "NONE" else cleaned


def setup_tokenizer(source):
    global tokenizer, END_ID, EOS_IDS
    tokenizer = AutoTokenizer.from_pretrained(source)
    END_ID = tokenizer.convert_tokens_to_ids(END)
    EOS_IDS = sorted({i for i in [tokenizer.eos_token_id, END_ID] if i is not None})
    _fixed_cache.clear()


def join_parts(model_dir):
    """Если adapter_model.safetensors лежит кусками adapter_model.safetensors.part000, .part001, ... (лимит GitHub на размер файла),
    собирает его и сверяет контрольную сумму (.sha256, если есть). Возвращает папку, из которой грузить адаптер."""
    target = os.path.join(model_dir, "adapter_model.safetensors")
    parts = sorted(glob.glob(glob.escape(target) + ".part*"))
    if os.path.exists(target) or not parts:
        return model_dir
    out_dir = model_dir
    if not os.access(model_dir, os.W_OK):                  # папка только для чтения: собираем во временную
        out_dir = tempfile.mkdtemp(prefix="adapter_")
        shutil.copy(os.path.join(model_dir, "adapter_config.json"), out_dir)
    out = os.path.join(out_dir, "adapter_model.safetensors")
    h = hashlib.sha256()
    with open(out, "wb") as f:
        for p in parts:
            with open(p, "rb") as pf:
                data = pf.read()
            h.update(data)
            f.write(data)
    sha_file = target + ".sha256"
    if os.path.exists(sha_file):
        want = open(sha_file, encoding="utf-8").read().split()[0]
        if h.hexdigest() != want:
            os.remove(out)
            sys.exit("Куски adapter_model.safetensors.part* повреждены или неполны (контрольная сумма не совпала): скачайте репозиторий заново.")
    print(f"adapter_model.safetensors собран из {len(parts)} частей")
    return out_dir


def load_model(model_dir, base_model, dtype_name, four_bit):
    """Возвращает (model, откуда брать токенайзер)."""
    if not torch.cuda.is_available():
        sys.exit("Нужна видеокарта NVIDIA с CUDA (torch.cuda.is_available() == False).")
    if not os.path.isdir(model_dir):
        sys.exit(f"Папка с весами не найдена: {model_dir}\n"
                 "Нужны либо adapter_config.json + adapter_model.safetensors (+ файлы токенайзера), либо полная модель (config.json + *.safetensors).")
    dtype = getattr(torch, dtype_name)
    has_tok = os.path.exists(os.path.join(model_dir, "tokenizer.json"))      # нет: токенайзер берётся у базовой модели (он тот же)
    bnb = None
    if four_bit or os.path.exists(os.path.join(model_dir, "adapter_config.json")):
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)

    cfg = os.path.join(model_dir, "adapter_config.json")
    if os.path.exists(cfg):
        from peft import PeftModel
        base_id = base_model or json.load(open(cfg, encoding="utf-8")).get("base_model_name_or_path") or DEFAULT_BASE
        print(f"режим «адаптер»: база {base_id} (4-bit) + {model_dir}")
        base = AutoModelForCausalLM.from_pretrained(base_id, quantization_config=bnb, device_map={"": 0}, dtype=dtype)
        model = PeftModel.from_pretrained(base, join_parts(model_dir))
        tok_src = model_dir if has_tok else base_id
    else:
        print(f"режим «полная модель»: {model_dir}" + (" (4-bit)" if four_bit else ""))
        kw = {"dtype": dtype, "device_map": {"": 0}}
        if bnb is not None:
            kw["quantization_config"] = bnb
        model = AutoModelForCausalLM.from_pretrained(model_dir, **kw)
        tok_src = model_dir
    model.eval()
    return model, tok_src


@torch.no_grad()
def generate_batch(model, prompts):
    """Батчевая генерация с left padding для списка токенов-промптов."""
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else EOS_IDS[0]
    maxlen = max(len(p) for p in prompts)
    input_ids = torch.full((len(prompts), maxlen), pad, dtype=torch.long)
    attn = torch.zeros((len(prompts), maxlen), dtype=torch.long)
    for j, p in enumerate(prompts):
        input_ids[j, maxlen - len(p):] = torch.tensor(p)
        attn[j, maxlen - len(p):] = 1
    out = model.generate(
        input_ids=input_ids.to(model.device), attention_mask=attn.to(model.device),
        max_new_tokens=24, do_sample=False, eos_token_id=EOS_IDS, pad_token_id=pad, use_cache=True,
    )
    return [clean_prediction(tokenizer.decode(out[j, maxlen:], skip_special_tokens=True)) for j in range(len(prompts))]


def predict_all(model, verticals, payloads, bs):
    """Предсказания в порядке входных строк. Диалог, который не удалось разобрать, получает NONE (с предупреждением)."""
    n = len(verticals)
    preds, prompts, bad = ["NONE"] * n, [None] * n, 0
    for i, (v, p) in enumerate(zip(verticals, payloads)):
        try:
            prompts[i] = build_prompt_ids(v, p)
        except Exception as e:      # битый JSON и т.п.
            bad += 1
            if bad <= 5:
                print(f"ВНИМАНИЕ: строка {i}: диалог не разобран ({type(e).__name__}: {e}), ответ NONE", file=sys.stderr)
    order = sorted((i for i in range(n) if prompts[i] is not None), key=lambda i: len(prompts[i]))   # близкие по длине вместе: меньше паддинга
    for s in tqdm(range(0, len(order), bs), desc="predict"):
        idx = order[s:s + bs]
        try:
            res = generate_batch(model, [prompts[i] for i in idx])
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            torch.cuda.empty_cache()                       # не хватило памяти на батч: считаем по одному
            res = [generate_batch(model, [prompts[i]])[0] for i in idx]
        for i, r in zip(idx, res):
            preds[i] = r
    return preds, bad


def write_answer(path, ids, preds):
    """UTF-8, запятая, заголовок chat_id,target_price; поля с запятой/кавычками csv заключает в двойные кавычки сам."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        w.writerow(["chat_id", "target_price"])
        for cid, p in zip(ids, preds):
            w.writerow([cid, p if p.strip() else "NONE"])           # пустое поле — ошибка формата


def check_answer(path, ids):
    """Перечитывает файл и проверяет формат."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["chat_id", "target_price"], rows[0]
    body = rows[1:]
    assert all(len(r) == 2 and r[1].strip() for r in body), "есть строки неверной длины или пустой target_price"
    assert [r[0] for r in body] == list(ids) and len(set(ids)) == len(ids), "chat_id в ответе не совпадают с входными"


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Цена покупателя из диалога объявления (дообученная Qwen3.5-4B). Результат: answer.csv")
    ap.add_argument("input_csv", help="csv с колонками chat_id, vertical, payload")
    ap.add_argument("--model_dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "model"))
    ap.add_argument("--output", default="answer.csv")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--base_model", default=None)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    ap.add_argument("--4bit", dest="four_bit", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")      # chat_id остаётся строкой как есть
    missing = [c for c in ("chat_id", "vertical", "payload") if c not in df.columns]
    if missing:
        sys.exit(f"В {args.input_csv} нет колонок {missing}; есть: {list(df.columns)}")
    if df.chat_id.duplicated().any():
        print(f"ВНИМАНИЕ: повторяющихся chat_id: {int(df.chat_id.duplicated().sum())}, оставляю первую строку каждого", file=sys.stderr)
        df = df.drop_duplicates("chat_id")
    print(f"диалогов: {len(df)}")

    t0 = time.time()
    model, tok_src = load_model(args.model_dir, args.base_model, args.dtype, args.four_bit)
    setup_tokenizer(tok_src)
    print(f"модель загружена за {time.time() - t0:.0f} с")

    t0 = time.time()
    preds, bad = predict_all(model, df.vertical.tolist(), df.payload.tolist(), max(1, args.batch_size))
    print(f"{time.time() - t0:.0f} с на {len(df)} диалогов" + (f" (не разобрано: {bad})" if bad else ""))

    ids = df.chat_id.tolist()
    write_answer(args.output, ids, preds)
    check_answer(args.output, ids)
    print(f"готово: {os.path.abspath(args.output)} | строк: {len(ids)} | с ценой: {sum(p != 'NONE' for p in preds) / max(1, len(preds)):.1%}")


if __name__ == "__main__":
    main()
