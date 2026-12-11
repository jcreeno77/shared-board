"""Mine draft four-world passage joins and symbolic arithmetic transfer from pinned sources."""

import argparse
import ast
import hashlib
import itertools
import json
import operator
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

WIKI = "wikimedia/wikipedia@b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en"
GSM = "openai/grade-school-math@3101c7d5072418e28b9008a6636bde82a006892c"
LICENSE_WIKI = "CC-BY-SA-3.0 / GFDL"
NAME = r"[A-Z][a-zA-Z'’-]+(?: [A-Z][a-zA-Z'’-]+){1,3}"
BIRTH = re.compile(r"\b(?:was born|born) in ([A-Z][a-zA-Z'’-]+(?: [A-Z][a-zA-Z'’-]+){0,4})(?=[,.;)]|\s+[a-z])")
SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
CAPITALIZED = re.compile(r"(?<![\w'’-])[A-Z][a-zA-Z'’-]+(?![\w'’-])")
NUM = re.compile(r"(?<![a-zA-Z$%\d.,/+-])[0-9]+(?![a-zA-Z%\d.,/])")
MARKED = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def pages(paths):
    import pyarrow.parquet as pq

    for path in paths:
        for chunk in pq.ParquetFile(path).iter_batches(batch_size=128):
            yield from chunk.to_pylist()


def page_source(page):
    return {"id": page["id"], "url": page["url"], "title": page["title"], "snapshot": WIKI, "license": LICENSE_WIKI}


def passages(paths):
    choices = {}
    for row in pages(paths):
        title, excerpt = row["title"], row["text"][:750]
        if "born in " not in excerpt or not re.fullmatch(NAME, title):
            continue
        for text in SENTENCE.split(excerpt):
            match = BIRTH.search(text)
            if match and 30 <= len(text) <= 270:
                choices[title] = {"text": text, "city": match[1], "source": page_source(row)}
                break

    name_prefixes = {name.split()[0] for name in choices}
    print(dict(biographies_with_explicit_birthplace=len(choices)), flush=True)
    used, used_pages, pending = set(), set(), []
    pairs = 0
    for row in pages(paths):
        if row["id"] in used_pages:
            continue
        for text in SENTENCE.split(row["text"][:4600]):
            if not 45 <= len(text) <= 340 or BIRTH.search(text):
                continue
            words = list(CAPITALIZED.finditer(text))
            found = set()
            for i, first in enumerate(words):
                if first[0] not in name_prefixes:
                    continue
                previous = first
                for last in words[i + 1:i + 4]:
                    if text[previous.end():last.start()] != " ":
                        break
                    name = text[first.start():last.end()]
                    if name in choices:
                        found.add(name)
                    previous = last
            found = sorted(found)
            if len(found) != 1 or any(name in used or name == row["title"] for name in found):
                continue
            name, = found
            bio = choices[name]
            if bio["source"]["id"] in used_pages:
                continue
            entries = [*pending, (name, text, page_source(row))]
            bios = [choices[key] for key, _, _ in entries]
            if len({entry["city"].casefold() for entry in bios}) != len(entries) or any(
                    entry["city"].casefold() in excerpt.casefold() for entry in bios for _, excerpt, _ in entries):
                continue
            people = [key for key, _, _ in entries]
            if any(sum(key in entry["text"] for key in people) > 1 for entry in bios):
                continue
            pending = entries
            used.add(name)
            used_pages.update((row["id"], bio["source"]["id"]))
            if len(entries) < 4:
                break
            a = ["\n\n".join(entries[k][1] for k in (2 * i, 2 * i + 1)) for i in range(2)]
            sources = [*(source for _, _, source in entries), *(entry["source"] for entry in bios)]
            ident = sha("|".join(sorted(source["id"] for source in sources)))
            b = ["\n\n".join(f"{people[i]}\n{bios[i]['text']}" for i in (col, col + 2)) for col in range(2)]
            worlds = [{"left": a[i], "right": b[j], "answer": bios[2 * i + j]["city"],
                       "fixture": {"family": "passage", "aliases": [bios[2 * i + j]["city"]]}}
                      for i, j in itertools.product(range(2), repeat=2)]
            yield {"id": ident, "cluster": ident, "family": "passage", "worlds": worlds,
                   "sources": sources}
            pairs += 1
            pending = []
            break
    print(dict(draft_blocks=pairs), flush=True)


def arithmetic_block(row, source_id):
    question, rationale = row["question"], row["answer"]
    halves = SENTENCE.split(question)
    partitions = [(" ".join(halves[:i]), " ".join(halves[i:])) for i in range(1, len(halves))]
    givens = Counter(Fraction(match[0]) for match in NUM.finditer(question))
    expressions = MARKED.findall(rationale)
    if not expressions or "####" not in rationale:
        return None
    def parse(node, meaning):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = Fraction(str(node.value))
            if value in meaning and value in givens:
                raise ValueError("ambiguous original given and derived intermediate")
            return meaning.get(value, ("leaf", value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return ("op", ast.Sub, ("leaf", Fraction(0)), parse(node.operand, meaning))
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return ("op", type(node.op), parse(node.left, meaning), parse(node.right, meaning))
        raise ValueError("unrecognized arithmetic")
    def value(node, changes):
        if node[0] == "leaf":
            return changes.get(node[1], node[1])
        return OPS[node[1]](value(node[2], changes), value(node[3], changes))
    try:
        meaning = {}
        for expression, expected in expressions:
            expected = Fraction(expected.strip().replace(",", ""))
            expr = parse(ast.parse(expression.strip().replace(",", ""), mode="eval").body, meaning)
            if value(expr, {}) != expected:
                return None
            meaning[expected] = expr
        target = Fraction(rationale.split("####")[-1].strip().replace(",", ""))
        if target not in meaning or meaning[target] != expr:
            return None
        for left, right in partitions:
            lnums = [match for match in NUM.finditer(left) if givens[Fraction(match[0])] == 1 and int(match[0]) >= 3]
            rnums = [match for match in NUM.finditer(right) if givens[Fraction(match[0])] == 1 and int(match[0]) >= 3]
            for lnum, rnum in itertools.product(lnums, rnums):
                first, second = Fraction(lnum[0]), Fraction(rnum[0])
                results = [value(expr, {first: first + i, second: second + j})
                           for i, j in itertools.product(range(2), repeat=2)]
                if len(set(results)) != 4 or any(out < 0 or out.denominator != target.denominator for out in results):
                    continue
                a = [left, left[:lnum.start()] + str(first + 1) + left[lnum.end():]]
                b = [right, right[:rnum.start()] + str(second + 1) + right[rnum.end():]]
                worlds = [{"left": a[i], "right": b[j], "answer": str(out),
                           "fixture": {"family": "arithmetic", "answer": str(out), "units": []}}
                          for (i, j), out in zip(itertools.product(range(2), repeat=2), results)]
                formula = re.sub(r"\d+(?:\.\d+)?", "#", question.casefold())
                return {"id": source_id, "cluster": sha(formula), "family": "arithmetic", "worlds": worlds,
                        "sources": [{"snapshot": GSM, "id": source_id, "license": "MIT"}],
                        "audit": "symbolic-only"}
    except (ValueError, SyntaxError, ArithmeticError, RecursionError):
        return None
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=("passage", "arithmetic"))
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    if args.family == "passage":
        rows = passages(sorted(args.inputs))
    else:
        rows = (arithmetic_block(json.loads(line), f"{path.stem.rsplit('-', 1)[-1]}/{i}") for path in sorted(args.inputs)
                for i, line in enumerate(path.read_text().splitlines()))
    count = 0
    with args.output.open("x", encoding="utf-8", buffering=1) as stream:
        for row in rows:
            if row is not None:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                count += 1
    print(dict(emitted_draft_blocks=count), flush=True)


if __name__ == "__main__":
    main()
