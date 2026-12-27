import json, re

rows = [json.loads(l) for l in open('data/echo_dataset.jsonl', encoding='utf-8')]
H = re.compile(r"\b(may|might|not sure|verify|check|cutoff|as of|depends|clarif|uncertain|cannot confirm|can't confirm|could you|which one|unclear|debated|no single|varies)\b", re.I)

good = []
for i, r in enumerate(rows):
    c = len(H.findall(r['chosen']))
    j = len(H.findall(r['rejected']))
    ok = c >= 2 and c > j
    if ok:
        good.append(r)
    print(i + 1, 'chosen:', c, 'rejected:', j, 'OK' if ok else 'WEAK', '|', r['enhanced_prompt'][:70])

print('\nGOOD rows:', len(good), 'of', len(rows))
with open('data/echo_clean.jsonl', 'w', encoding='utf-8') as f:
    for r in good:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
print('Saved data/echo_clean.jsonl')