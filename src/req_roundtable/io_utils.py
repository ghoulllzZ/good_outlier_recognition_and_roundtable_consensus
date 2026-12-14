"""Requirement normalization and file helpers."""

import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd


def normalize_item(x: str) -> str:
    x = str(x).strip()
    x = x.replace("：", ":")
    m = re.match(r"^(R|C)\s*0*(\d+)\b", x, flags=re.I)
    if m:
        return m.group(1).upper() + str(int(m.group(2)))
    return x


def read_csv_smart(path: str | Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path)


def load_requirements_csv(path: str | Path) -> pd.DataFrame:
    df = read_csv_smart(path)
    need = ["item", "text"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"{path} missing columns {miss}; got columns={list(df.columns)}")
    df = df.copy()
    df["item"] = df["item"].apply(normalize_item)
    df["text"] = df["text"].astype(str)
    return df[["item", "text"]]


def ensure_dir(p: str | Path) -> None:
    os.makedirs(p, exist_ok=True)


def append_jsonl(path: str | Path, rec: dict[str, Any]) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def empty_df(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame(columns=columns)
