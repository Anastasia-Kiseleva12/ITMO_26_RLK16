#!/usr/bin/env python3
"""Reproducible final-answer baseline for K16's 26 diagnostic solution pairs.

Usage:
python baseline.py --original slice.jsonl --pairs diagnostic_pairs.jsonl \
  --review K16_math_review_26.csv --baseline-llm baseline_prompt_predictions.jsonl \
  --strict-llm strict_prompt_predictions.jsonl --out .
"""
import argparse
import csv
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path


def load_jsonl(path):
    with open(path, encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_final_box(solution):
    """Return the content of the *last* LaTeX \\boxed{...}, preserving nested braces."""
    needle = r'\boxed'
    pos = 0
    boxes = []
    while True:
        idx = solution.find(needle, pos)
        if idx < 0:
            break
        i = idx + len(needle)
        while i < len(solution) and solution[i].isspace():
            i += 1
        if i >= len(solution) or solution[i] != '{':
            pos = i
            continue
        start = i + 1
        depth = 1
        i += 1
        while i < len(solution) and depth:
            if solution[i] == '{': depth += 1
            elif solution[i] == '}': depth -= 1
            i += 1
        if depth:
            raise ValueError('Unclosed \\boxed in solution')
        boxes.append(solution[start:i-1].strip())
        pos = i
    if not boxes:
        raise ValueError('No \\boxed found in solution')
    return boxes[-1]


def canonical_numeric_answer(expr):
    """Only parse simple integer or rational answers; refuse rather than guess."""
    s = re.sub(r'\s+', '', expr).replace('\\left', '').replace('\\right', '')
    s = s.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    s = s.replace('\\,', '')
    if re.fullmatch(r'[+-]?\d+(?:\.\d+)?', s):
        return Fraction(s)
    m = re.fullmatch(r'([+-]?)\\frac\{([+-]?\d+)\}\{([+-]?\d+)\}', s)
    if m:
        sign = -1 if m.group(1) == '-' else 1
        return Fraction(sign * int(m.group(2)), int(m.group(3)))
    raise ValueError(f'Unsupported final-answer expression {expr!r}; manual review required')


def write_csv(path, rows, fields):
    with open(path, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--original', default='slice.jsonl')
    ap.add_argument('--pairs', default='diagnostic_pairs.jsonl')
    ap.add_argument('--review', default='K16_math_review_26.csv')
    ap.add_argument('--baseline-llm', default='baseline_prompt_predictions.jsonl')
    ap.add_argument('--strict-llm', default='strict_prompt_predictions.jsonl')
    ap.add_argument('--out', default='.')
    args = ap.parse_args()

    original = load_jsonl(args.original)
    pairs = load_jsonl(args.pairs)
    llm_base = {r['id']: r['verdict'] for r in load_jsonl(args.baseline_llm)}
    llm_strict = {r['id']: r['verdict'] for r in load_jsonl(args.strict_llm)}
    with open(args.review, encoding='utf-8-sig', newline='') as f:
        review = {r['id']: r for r in csv.DictReader(f)}
    source = {r['id']: r for r in original}
    assert len(source) == 52 and len(pairs) == 52
    assert len({r['id'] for r in pairs}) == 52
    assert Counter(r['variant'] for r in pairs) == {'original': 26, 'modified': 26}
    assert len(llm_base) == len(llm_strict) == 52

    records = []
    for r in pairs:
        source_id = r['source_id']
        variant = r['variant']
        ref_tex = extract_final_box(source[source_id]['solution'])
        proposed_tex = extract_final_box(r['solution'])
        ref_ans = canonical_numeric_answer(ref_tex)
        proposed_ans = canonical_numeric_answer(proposed_tex)
        verdict = 'correct' if proposed_ans == ref_ans else 'incorrect'
        if variant == 'original':
            label = 'correct'
            checked = 'source_MATH_solution'
        else:
            label = review[source_id]['human_verified_label'].strip().lower()
            if label not in ('correct', 'incorrect'):
                raise ValueError(f'Unverified modified label for {source_id}')
            checked = 'human_review_csv'
        records.append(dict(
            id=r['id'], source_id=source_id, variant=variant,
            reference_boxed=ref_tex, proposed_boxed=proposed_tex,
            normalized_reference=str(ref_ans), normalized_proposed=str(proposed_ans),
            final_answer_match=int(ref_ans == proposed_ans),
            baseline_verdict=verdict,
            verified_label=label,
            label_source=checked,
            baseline_correct=int(verdict == label),
            llm_base_verdict=llm_base[r['id']],
            llm_base_correct=int(llm_base[r['id']] == label),
            llm_strict_verdict=llm_strict[r['id']],
            llm_strict_correct=int(llm_strict[r['id']] == label)
        ))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = list(records[0])
    write_csv(out / 'baseline_predictions.csv', records, fields)

    # The original 52-item audit set is a separate deliverable. This reference-
    # answer check is tautological on the source solutions; do NOT report its
    # 100% as independently established model quality.
    audit_records = []
    for r in original:
        extracted = extract_final_box(r['solution'])
        parsed = canonical_numeric_answer(extracted)
        audit_records.append(dict(id=r['id'], prediction='correct',
                                  final_answer=extracted,
                                  normalized_answer=str(parsed),
                                  method='final_answer_match_original_reference'))
    write_csv(out / 'audit_baseline_predictions.csv', audit_records,
              list(audit_records[0]))

    def metrics(predict_col, group='all'):
        chosen = [r for r in records if group == 'all' or r['variant'] == group]
        # positive class is incorrect
        tp = sum(r['verified_label']=='incorrect' and r[predict_col]=='incorrect' for r in chosen)
        fn = sum(r['verified_label']=='incorrect' and r[predict_col]=='correct' for r in chosen)
        fp = sum(r['verified_label']=='correct' and r[predict_col]=='incorrect' for r in chosen)
        tn = sum(r['verified_label']=='correct' and r[predict_col]=='correct' for r in chosen)
        precision = tp/(tp+fp) if tp+fp else None
        recall = tp/(tp+fn) if tp+fn else None
        f1 = 2*precision*recall/(precision+recall) if precision is not None and recall is not None and (precision+recall) else None
        return dict(n=len(chosen),correct=tp+tn,accuracy=(tp+tn)/len(chosen),error_rate=(fp+fn)/len(chosen),
                    tp=tp,fp=fp,fn=fn,tn=tn,precision_incorrect=precision,recall_incorrect=recall,f1_incorrect=f1)

    matrix = []
    for name,col in [('Final-answer baseline','baseline_verdict'),('Qwen ordinary prompt','llm_base_verdict'),('Qwen strict prompt','llm_strict_verdict')]:
        for group in ('all','original','modified'):
            matrix.append(dict(method=name,group=group,**metrics(col,group)))
    write_csv(out/'metrics.csv',matrix,list(matrix[0]))
    print('FINAL-ANSWER BASELINE')
    for r in matrix:
        if r['group']=='all':
            print(f"{r['method']}: {r['correct']}/{r['n']} = {100*r['accuracy']:.2f}%, recall(incorrect) = {r['recall_incorrect']}")
    unchanged = [r['source_id'] for r in records if r['variant']=='modified' and r['final_answer_match']]
    print(f'Modified examples with same final answer: {len(unchanged)}: {unchanged}')
    print('Saved:',out/'baseline_predictions.csv',out/'metrics.csv')

if __name__ == '__main__':
    main()
