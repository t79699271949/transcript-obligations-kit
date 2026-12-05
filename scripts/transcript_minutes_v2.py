#!/usr/bin/env python3
"""Транскрипт встречи -> обязательства (решения/задачи/вопросы) + реестр.

Всё локально (Ollama). Наружу ничего не уходит.

Ключевые правила (методология):
  * единица учёта — обязательство, а не встреча;
  * kind: decision | task | question, у каждого свой набор статусов;
  * owner (кто делает) и addressee (кому задавать/кто просил) — разные поля;
  * срок только явный: due пустой + due_type=unset, если не назван;
  * «к следующей встрече» -> due_type=next_meeting, due пустой;
  * quote — дословно и проверяется по тексту; формулировка (text) может быть нормализована;
  * глоссарий нормализует ТОЛЬКО text, никогда не quote;
  * реестр обязательств — append-only таблица, одна строка на обязательство.

Примеры:
  python transcript_minutes_v2.py "<файл транскрипта>.md" --model <ваша-модель> --registry "<папка>/registry.md"
  python transcript_minutes_v2.py "<папка транскриптов>" --glossary "<папка>/glossary.json" --registry "<папка>/registry.md"

Модель и адрес не заданы по умолчанию: укажите их под своё окружение.
  --model / OLLAMA_MODEL      имя модели в вашем Ollama
  --base-url / OLLAMA_HOST    адрес сервера (по умолчанию http://127.0.0.1:11434)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request
from datetime import date
from pathlib import Path

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kind": {"type": "string", "enum": ["decision", "task", "question"]},
                    "text": {"type": "string"},
                    "quote": {"type": "string"},
                    "owner": {"type": "string"},
                    "addressee": {"type": "string"},
                    "due": {"type": "string"},
                    "due_type": {"type": "string", "enum": ["date", "next_meeting", "unset"]},
                    "status": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["kind", "text", "quote", "due_type"],
            },
        },
        "new_terms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "term": {"type": "string"},
                    "kind": {"type": "string", "enum": ["org", "person", "system", "role", "term"]},
                    "canonical_guess": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["term", "kind", "quote"],
            },
        },
    },
    "required": ["items", "new_terms"],
}

PROMPT = """Ты — аналитик встреч. Ниже фрагмент транскрипта (русская разговорная речь, возможны ошибки распознавания).

Извлеки обязательства ТРЁХ типов:
- decision — что решили (status: accepted | proposed | rejected | superseded);
- task — что надо сделать (status: new | in_progress | done | cancelled);
- question — что осталось невыясненным / кому задать (status: new | in_progress | done | cancelled).

Поля:
- text — одна короткая формулировка (можно нормализовать по глоссарию);
- quote — ДОСЛОВНАЯ фраза из фрагмента, 10–30 слов, НЕ менять и НЕ нормализовать;
- owner — кто делает/отвечает, ТОЛЬКО если назван, иначе "";
- addressee — кому задать вопрос/кто просил. Если сказано «спросить у X», «уточнить у X», «задать вопрос X» — addressee=X. Иначе "";
- due — срок ТОЛЬКО если назван явно (дата или «к пятнице»), иначе "";
- due_type — date, если срок датой; next_meeting, если «к следующей встрече»; unset, если срока нет;
- confidence — 0..1.

Жёсткие правила:
- quote — ОДНО предложение, максимум 30 слов, только про это обязательство. Не склеивать два обязательства в одну цитату.
- Не выдумывай owner, addressee, due. Нет в тексте — пустая строка.
- «Обсудили» — не решение; «предложили» — proposed, а не accepted.
- Если срока нет — due="" и due_type="unset". Не писать «не указан».

new_terms — ТОЛЬКО для глоссария:
- Сюда попадают организации, люди, системы, роли и специальные термины, которых НЕТ в переданном глоссарии.
- term — как названо в тексте; canonical_guess — твоё предположение полного названия (не выдумывай, если неясно — повтори term).
- kind: org | person | system | role | term.
- quote — фраза, где встретилось.
- Если новых сущностей нет — пустой массив.
- Никакого текста вне JSON.
"""


def chunk_text(text: str, max_chars: int = 6000, overlap: int = 400) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, buf = [], ""
    for p in paras:
        if len(buf) + len(p) + 2 > max_chars and buf:
            chunks.append(buf.strip())
            buf = (buf[-overlap:] + "\n\n" + p) if overlap else p
        else:
            buf = (buf + "\n\n" + p).strip() if buf else p
    if buf.strip():
        chunks.append(buf.strip())
    return chunks


def parse_json_loose(s: str) -> dict:
    s = (s or "").strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    if not s:
        raise ValueError("empty model content")
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        i, j = s.find("{"), s.rfind("}")
        if i >= 0 and j > i:
            return json.loads(s[i:j + 1])
        raise


def ollama_chat(model: str, prompt: str, schema: dict, timeout: int = 600) -> dict:
    last = None
    for use_schema in (True, False):
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "format": schema if use_schema else "json",
            "stream": False,
            "options": {"temperature": 0.1},
        }
        req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = json.load(r).get("message", {}).get("content", "")
        try:
            return parse_json_loose(raw)
        except Exception as e:
            last = e
            print(f"    ! не распарсил ({e}), raw={raw[:160]!r}; повтор")
    raise RuntimeError(f"модель не вернула JSON: {last}")


# ---------- глоссарий ----------

def load_glossary(path: str | None) -> list[tuple[str, str]]:
    """JSON: [{"canonical": "...", "aliases": ["..."]}] -> [(alias_norm, canonical), ...]"""
    if not path:
        return []
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pairs = []
    for e in data:
        canon = e.get("canonical", "").strip()
        if not canon:
            continue
        for a in e.get("aliases", []):
            if a.strip():
                pairs.append((norm(a), canon))
    return sorted(pairs, key=lambda x: -len(x[0]))


def known_terms(pairs: list[tuple[str, str]]) -> set[str]:
    """Все канонические названия и алиасы в нормализованном виде."""
    return {norm(c) for _, c in pairs} | {a for a, _ in pairs}


def append_candidates(path: Path, cands: list[dict], meeting: str, mdate: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for c in cands:
            f.write(json.dumps({
                "status": "pending", "date": mdate, "meeting": meeting,
                "term": c["term"], "kind": c["kind"],
                "canonical_guess": c.get("canonical_guess", ""),
                "quote": c.get("quote", ""),
            }, ensure_ascii=False) + "\n")


def apply_glossary(text: str, pairs: list[tuple[str, str]]) -> str:
    """Нормализует формулировку (не цитату). Длинные алиасы — первыми."""
    out = text
    for alias, canon in pairs:
        out = re.sub(re.escape(alias), canon, out, flags=re.I)
    return out


# ---------- нормализация ----------

def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip(" .,:;!?—-")


STATUSES = {
    "decision": {"accepted", "proposed", "rejected", "superseded"},
    "task": {"new", "in_progress", "done", "cancelled"},
    "question": {"new", "in_progress", "done", "cancelled"},
}
DEFAULT_STATUS = {"decision": "proposed", "task": "new", "question": "new"}


def shorten_quote(quote: str, text: str, max_words: int = 30) -> str:
    """Одно предложение, максимум max_words слов, ближайшее к формулировке."""
    if len(quote.split()) <= max_words:
        return quote
    sents = re.split(r"(?<=[.!?])\s+", quote)
    if len(sents) == 1:
        return " ".join(quote.split()[:max_words]) + " …"
    tw = set(re.findall(r"\w{4,}", (text or "").lower()))
    best, best_score = sents[0], -1
    for s in sents:
        score = len(tw & set(re.findall(r"\w{4,}", s.lower())))
        if score > best_score:
            best, best_score = s, score
    if len(best.split()) > max_words:
        return " ".join(best.split()[:max_words]) + " …"
    return best


MONTHS = r"(?:январ[яе]|феврал[яе]|марта|апрел[яе]|ма[яе]|июн[яе]|июл[яе]|августа|сентябр[яе]|октябр[яе]|ноябр[яе]|декабр[яе])"


def postprocess(it: dict) -> None:
    """Достаём срок/адресата из цитаты, если модель их пропустила."""
    q = it["quote"]
    if it["due_type"] == "unset" and re.search(r"следующ\w*\s+встреч", q, re.I):
        it["due_type"] = "next_meeting"
    if not it["due"] and it["due_type"] != "next_meeting":
        m = re.search(rf"(?:до|к)\s+(\d{{1,2}}\s+{MONTHS})", q, re.I) or \
            re.search(r"(\d{1,2}\.\d{1,2}(?:\.\d{2,4})?)", q) or \
            re.search(rf"(\d{{1,2}}\s+{MONTHS})", q, re.I)
        if m:
            it["due"] = m.group(1)
            it["due_type"] = "date"
    if not it["addressee"]:
        m = re.search(r"(?:спросить|уточнить|узнать|задать вопрос)\s+у\s+([А-Яа-яЁё\-]+)", q, re.I)
        if m:
            it["addressee"] = m.group(1)


def clean_item(it: dict) -> dict | None:
    kind = (it.get("kind") or "").strip().lower()
    if kind not in STATUSES:
        return None
    text = (it.get("text") or "").strip()
    quote = shorten_quote((it.get("quote") or "").strip(), text)
    if not text or not quote:
        return None
    status = (it.get("status") or "").strip().lower()
    if status not in STATUSES[kind]:
        status = DEFAULT_STATUS[kind]
    due = (it.get("due") or "").strip()
    due_type = (it.get("due_type") or "").strip().lower()
    if due_type not in {"date", "next_meeting", "unset"}:
        due_type = "date" if due else "unset"
    if due_type == "next_meeting":
        due = ""
    if not due and due_type == "date":
        due_type = "unset"
    try:
        conf = float(it.get("confidence", 0))
    except Exception:
        conf = 0.0
    return {
        "kind": kind, "text": text, "quote": quote,
        "owner": (it.get("owner") or "").strip(),
        "addressee": (it.get("addressee") or "").strip(),
        "due": due, "due_type": due_type, "status": status,
        "confidence": max(0.0, min(1.0, conf)),
    }


def merge(acc: list[dict], items: list[dict], chunk: str, full: str) -> None:
    for it in items:
        c = clean_item(it)
        if not c:
            continue
        q = c["quote"].replace(" …", "").strip()
        postprocess(c)
        c["verified"] = norm(q) in norm(chunk) or norm(q) in norm(full)
        key = (c["kind"], norm(c["text"]))
        if any((x["kind"], norm(x["text"])) == key for x in acc):
            continue
        acc.append(c)


# ---------- рендер ----------

def esc(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ")


def due_str(it: dict) -> str:
    if it["due_type"] == "next_meeting":
        return "следующая встреча"
    return it["due"] or ""


def render_minutes(meta: dict, items: list[dict]) -> str:
    by = {"decision": [], "task": [], "question": []}
    for it in items:
        by[it["kind"]].append(it)
    out = [
        "---", "type: meeting-minutes", f'title: "{meta["title"]}"',
        f"source: {meta['source']}", f"model: {meta['model']}",
        f"date: {meta['date']}", f"chunks: {meta['chunks']}", f"sha256: {meta['sha256']}",
        "---", "", f"# Минутки: {meta['title']}", "",
    ]
    for kind, title in (("decision", "Решения"), ("task", "Задачи"), ("question", "Открытые вопросы")):
        out += [f"## {title}", "| ID | Формулировка | Владелец | Адресат | Срок | Статус | Цитата | Проверено |", "|---|---|---|---|---|---|---|---|"]
        for it in by[kind]:
            out.append(
                f"| {it['id']} | {esc(it['text'])} | {esc(it['owner'])} | {esc(it['addressee'])} | "
                f"{esc(due_str(it))} | {it['status']} | «{esc(it['quote'])}» | {'да' if it['verified'] else 'нет'} |"
            )
        out.append("")
    return "\n".join(out)


REGISTRY_HEAD = """# Реестр обязательств

| ID | Дата | Тип | Формулировка | Владелец | Адресат | Срок | Тип срока | Статус | Встреча |
|---|---|---|---|---|---|---|---|---|---|
"""


def append_registry(path: Path, items: list[dict], meeting: str, mdate: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(REGISTRY_HEAD, encoding="utf-8")
    lines = [
        f"| {it['id']} | {mdate} | {it['kind']} | {esc(it['text'])} | {esc(it['owner'])} | "
        f"{esc(it['addressee'])} | {esc(it['due'])} | {it['due_type']} | {it['status']} | {esc(meeting)} |"
        for it in items
    ]
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def process(src: Path, out_dir: Path, model: str, glossary: list[tuple[str, str]],
            registry: Path | None, candidates: Path | None, force: bool) -> int:
    text = src.read_text(encoding="utf-8", errors="replace")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    out = out_dir / (src.stem + ".minutes.md")
    if out.exists() and not force:
        print(f"skip (exists): {out}")
        return 0
    mdate = date.today().isoformat()
    m = re.search(r"(\d{4}-\d{2}-\d{2})", src.name)
    if m:
        mdate = m.group(1)
    chunks = chunk_text(text)
    items: list[dict] = []
    known = known_terms(glossary)
    cands: list[dict] = []
    for i, ch in enumerate(chunks, 1):
        print(f"  chunk {i}/{len(chunks)} ({len(ch)} chars)")
        part = ollama_chat(model, PROMPT + "\n\n---\n" + ch, SCHEMA)
        merge(items, part.get("items", []), ch, text)
        for t in part.get("new_terms", []):
            term = (t.get("term") or "").strip()
            if not term or norm(term) in known:
                continue
            if any(norm(term) == norm(x["term"]) for x in cands):
                continue
            cands.append({
                "term": term,
                "kind": (t.get("kind") or "term").strip().lower(),
                "canonical_guess": (t.get("canonical_guess") or "").strip(),
                "quote": (t.get("quote") or "").strip(),
            })
    for n, it in enumerate(items, 1):
        it["id"] = f"M-{mdate.replace('-', '')}-{n:02d}"
        it["text"] = apply_glossary(it["text"], glossary)
    if cands and candidates:
        append_candidates(candidates, cands, src.name, mdate)
        print(f"glossary candidates: {len(cands)} -> {candidates}")
    meta = {"title": src.stem, "source": src.name, "model": model, "date": mdate,
            "chunks": len(chunks), "sha256": sha}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_minutes(meta, items), encoding="utf-8")
    if registry:
        append_registry(registry, items, src.name, mdate)
    print(f"ok: {out} (items={len(items)})" + (f"; registry: {registry}" if registry else ""))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Транскрипт -> обязательства + реестр (локально, Ollama)")
    ap.add_argument("path", help="файл .md/.txt или папка")
    ap.add_argument("--model", default=os.environ.get("OLLAMA_MODEL", ""),
                    help="имя модели в Ollama (или OLLAMA_MODEL)")
    ap.add_argument("--base-url", default="",
                    help="адрес Ollama (или OLLAMA_HOST); по умолчанию http://127.0.0.1:11434")
    ap.add_argument("--out", default="", help="папка для минуток (по умолчанию рядом)")
    ap.add_argument("--registry", default="", help="файл реестра обязательств (.md), append-only")
    ap.add_argument("--glossary", default="", help="JSON-глоссарий: canonical + aliases")
    ap.add_argument("--candidates", default="", help="JSONL для предложений в глоссарий (по умолчанию рядом с реестром)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if not a.model:
        ap.error("укажите --model или переменную окружения OLLAMA_MODEL")
    if a.base_url:
        global OLLAMA
        OLLAMA = a.base_url.rstrip("/")

    gloss = load_glossary(a.glossary or None)
    if a.glossary:
        print(f"glossary: {len(gloss)} aliases")
    reg = Path(a.registry) if a.registry else None
    cand = Path(a.candidates) if a.candidates else (reg.parent / "glossary_candidates.jsonl" if reg else None)
    p = Path(a.path)
    files = sorted(p.glob("*")) if p.is_dir() else [p]
    files = [f for f in files if f.suffix.lower() in {".md", ".txt"} and not f.name.endswith(".minutes.md")]
    if not files:
        print("нет .md/.txt")
        return 1
    for f in files:
        process(f, Path(a.out) if a.out else f.parent, a.model, gloss, reg, cand, a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
