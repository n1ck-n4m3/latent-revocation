"""Task loaders and answer extraction (answer extraction copied from LatentMAS utils.py)."""
import re
from typing import Dict, List, Optional

from datasets import load_dataset


def extract_gold(text: str) -> Optional[str]:
    m = re.search(r"####\s*([-+]?\d+(?:\.\d+)?)", text)
    return m.group(1) if m else None


def extract_answer(text: str) -> Optional[str]:
    """Last \\boxed{} content (first number inside it if any), else the last number."""
    boxes = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxes:
        content = boxes[-1]
        number = re.search(r"[-+]?\d+(?:\.\d+)?", content)
        ans = number.group(0) if number else content.strip()
    else:
        numbers = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
        ans = numbers[-1] if numbers else None
    return ans.strip().lower() if ans is not None else None


def load_items(task: str, split: str, start: int, n: int) -> List[Dict]:
    items = []
    if task == "gsm8k":
        ds = load_dataset("gsm8k", "main", split=split)
        for i in range(start, min(len(ds), start + n)):
            ex = ds[i]
            items.append({"idx": i, "question": ex["question"].strip(), "gold": extract_gold(ex["answer"]).strip().lower()})
    elif task == "openbookqa":
        ds = load_dataset("allenai/openbookqa", "main", split=split)
        for i in range(start, min(len(ds), start + n)):
            ex = ds[i]
            labels = [str(l).strip().lower() for l in ex["choices"]["label"]]
            texts = [t.strip() for t in ex["choices"]["text"]]
            q = ex["question_stem"].strip() + "\n" + "\n".join(f"{l}: {t}" for l, t in zip(labels, texts))
            items.append({"idx": i, "question": q, "gold": str(ex["answerKey"]).strip().lower()})
    else:
        raise ValueError(task)
    return items
