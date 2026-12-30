"""Four-mode baseline evaluation, with cached LLM judgments."""
import argparse
import json
import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from src.llm_client import SiliconFlowClient
from src.pipeline import answer_question

MODES = ('vector_only', 'hybrid_rrf', 'hybrid_rerank', 'graphrag')
TYPES = ('single_hop', 'symbol_exact', 'multi_hop', 'summary', 'abstain')
DATASET = Path('eval/qa_dataset.jsonl')
OUTPUT = Path('eval/improved_results.json')
log = logging.getLogger(__name__)


def hit_at_k(expected, retrieved):
    return int(bool(set(expected) & set(retrieved))) if expected else None


def all_sources_at_k(expected, retrieved):
    return int(set(expected).issubset(set(retrieved))) if expected else None


def graph_sources(paths):
    sources = set()
    for path in paths:
        for field in re.findall(r'source:\s*([^\]]+)', path):
            sources.update(s.strip() for s in field.split(',') if s.strip())
    return sorted(sources)


def summarize(rows):
    answered = [r for r in rows if r.get('answer') is not None]
    judged = [r for r in answered if r.get('accuracy') in (0, 1)]
    retrieval = [r for r in answered if r['type'] != 'abstain' and r['expected_sources']]
    multi = [r for r in retrieval if r['type'] in ('multi_hop', 'summary')]
    abstain = [r for r in judged if r['type'] == 'abstain']
    avg = lambda vals: mean(vals) if vals else None
    return {'count':len(rows), 'completed':len(answered), 'judged':len(judged),
        'hit_at_5': avg([hit_at_k(r['expected_sources'], r['retrieved_sources']) for r in retrieval]),
        'all_sources_at_5': avg([all_sources_at_k(r['expected_sources'], r['retrieved_sources']) for r in multi]),
        'all_sources_with_graph_at_5': avg([all_sources_at_k(r['expected_sources'], r['retrieved_sources'] + r['graph_sources']) for r in multi]),
        'all_sources_with_expansion': avg([all_sources_at_k(r['expected_sources'], r.get('expanded_sources', r['retrieved_sources'])) for r in multi]),
        'accuracy': avg([r['accuracy'] for r in judged]), 'abstain_rate':avg([r['accuracy'] for r in abstain]),
        'latency_ms':avg([r['latency_ms'] for r in answered if r.get('latency_ms') is not None])}


JUDGE = '''你是严谨的信号与系统评测员。只根据题目和标准答案判断候选回答，不要按措辞或是否包含精确关键词机械评分。对普通题要求核心事实与标准答案一致，且没有重大错误；部分回答、关键要点缺失或编造为0。对拒答题仅当明确表示资料不足/未提及，且没有编造实质性答案时为1，否则为0。忽略引用编号。输出严格 JSON：{"score":0或1,"reason":"简短理由"}。'''


def judge_answer(item, answer):
    client = SiliconFlowClient()
    prompt = json.dumps({'type':item['type'], 'question':item['question'], 'ground_truth':item['ground_truth'], 'must_include':item.get('must_include', []), 'answer':answer}, ensure_ascii=False, sort_keys=True)
    response = client.chat([{'role':'system','content':JUDGE}, {'role':'user','content':prompt}], model='deepseek-chat', json_mode=True)
    parsed = json.loads(response)
    score = parsed.get('score')
    if type(score) is not int or score not in (0,1):
        raise ValueError('Judge response must include integer score 0 or 1')
    return score, str(parsed.get('reason',''))


def evaluate_one(item, mode):
    row = {**item, 'mode':mode, 'answer':None, 'citations':[], 'retrieved_sources':[], 'expanded_sources':[], 'graph_paths':[], 'graph_sources':[], 'latency_ms':None, 'accuracy':None, 'judge_reason':None, 'error':None}
    try:
        response = answer_question(item['question'], mode=mode, top_k=5)
        row.update(answer=response.answer, citations=[x.model_dump() for x in response.citations], retrieved_sources=[x.source for x in response.citations[:5]], expanded_sources=[x.source for x in response.citations], graph_paths=response.graph_paths, graph_sources=graph_sources(response.graph_paths), latency_ms=response.latency_ms)
        try:
            row['accuracy'], row['judge_reason'] = judge_answer(item, response.answer)
        except Exception as exc:
            row['error'] = 'judge: ' + type(exc).__name__
    except Exception as exc:
        row['error'] = 'answer: ' + type(exc).__name__
    return row


def compute_summaries(rows, modes=MODES):
    return {mode:{'overall':summarize([r for r in rows if r['mode']==mode]), **{t:summarize([r for r in rows if r['mode']==mode and r['type']==t]) for t in TYPES}} for mode in modes}


def select_cases(rows, limit=5):
    grouped = {}
    for r in rows:
        grouped.setdefault(r['id'], {})[r['mode']] = r
    cases = []
    for id, modes in grouped.items():
        if len(modes) != 4 or any(r.get('accuracy') is None for r in modes.values()):
            continue
        base, improved = modes['vector_only'], [modes['hybrid_rerank'], modes['graphrag']]
        gap = int(base['accuracy']==0 and any(x['accuracy']==1 for x in improved))
        hitgap = int(base['type'] != 'abstain' and hit_at_k(base['expected_sources'],base['retrieved_sources'])==0 and any(hit_at_k(x['expected_sources'],x['retrieved_sources'])==1 for x in improved))
        allfail = int(all(x['accuracy']==0 for x in modes.values()))
        if gap or hitgap or allfail:
            cases.append((-(3*gap+2*hitgap+allfail), id, {'id':id, 'question':base['question'], 'type':base['type'], 'kind': 'vector_wrong_other_right' if gap else 'vector_missed_source' if hitgap else 'all_incorrect', 'modes':{m:{'accuracy':r['accuracy'], 'sources':r['retrieved_sources'], 'answer':r['answer'], 'judge_reason':r['judge_reason']} for m,r in modes.items()}}))
    return [x[2] for x in sorted(cases)[:limit]]


def show(summaries, cases):
    def pct(x): return '—' if x is None else f'{x*100:.1f}%'
    print('\n| 模式 | 范围 | 数量(完成/判分) | Hit@5 | All-Sources@5 | 含图谱来源覆盖 | Answer Accuracy | Abstain Rate | 平均耗时 ms |')
    print('|---|---|---:|---:|---:|---:|---:|---:|---:|')
    for mode in summaries:
        for group, s in summaries[mode].items():
            graph = pct(s['all_sources_with_graph_at_5']) if mode=='graphrag' else '—'
            latency = '—' if s['latency_ms'] is None else f"{s['latency_ms']:.0f}"
            print(f"| {mode} | {group} | {s['count']} ({s['completed']}/{s['judged']}) | {pct(s['hit_at_5'])} | {pct(s['all_sources_at_5'])} | {graph} | {pct(s['accuracy'])} | {pct(s['abstain_rate'])} | {latency} |")
    print('\n平均耗时包含本地缓存影响。\n\n典型失败/差异案例：')
    for case in cases:
        print(f"- {case['id']} ({case['kind']}): {case['question']}")
        for mode in MODES:
            m = case['modes'][mode]
            print(f"  - {mode}: 判分={m['accuracy']}, 来源={','.join(m['sources'])}, 理由={m['judge_reason']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--modes', nargs='+', default=list(MODES), help='modes, space-separated or comma-separated')
    args = parser.parse_args()
    if args.workers < 1: parser.error('--workers must be positive')
    selected = tuple(dict.fromkeys(m for group in args.modes for m in group.split(',') if m))
    if not selected or any(m not in MODES for m in selected): parser.error('invalid --modes')
    output = args.output
    if output.resolve() == Path('eval/baseline_results.json').resolve(): parser.error('baseline_results.json is protected; use a different --output')
    output.parent.mkdir(parents=True, exist_ok=True)
    dataset = [json.loads(line) for line in DATASET.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(dataset)!=30 or Counter(x['type'] for x in dataset) != {'single_hop':8,'symbol_exact':6,'multi_hop':8,'summary':4,'abstain':4} or len({x['id'] for x in dataset})!=30:
        raise ValueError('Dataset must contain 30 unique IDs and the required type counts')
    # Warm Chroma once before parallel workers initialize clients.
    from src.pipeline import build_retriever
    build_retriever()
    existing = {}
    if output.exists():
        try:
            previous = json.loads(output.read_text(encoding='utf-8'))
            existing = {(r['id'], r['mode']):r for r in previous.get('results', []) if r.get('error') is None}
        except (ValueError, KeyError):
            pass
    rows = []
    pending = []
    for item in dataset:
        modes = []
        for mode in selected:
            old = existing.get((item['id'], mode))
            if old and all(old.get(k) == item.get(k) for k in ('question', 'ground_truth', 'expected_sources', 'type', 'must_include')):
                rows.append(old)
            else:
                modes.append(mode)
        if modes:
            pending.append((item, modes))
    def evaluate_group(item, modes):
        return [evaluate_one(item, mode) for mode in modes]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(evaluate_group, item, modes) for item, modes in pending]
        for future in as_completed(futures):
            for row in future.result():
                rows.append(row)
                print(f"[{len(rows)}/{len(dataset)*len(selected)}] {row['id']} {row['mode']} score={row['accuracy']} error={row['error']}", flush=True)
            partial = {'status':'running', 'results':rows}
            temp = output.with_suffix('.tmp')
            temp.write_text(json.dumps(partial,ensure_ascii=False,indent=2), encoding='utf-8')
            temp.replace(output)
    rows.sort(key=lambda r:(r['id'],MODES.index(r['mode'])))
    summaries = compute_summaries(rows, selected)
    cases = select_cases(rows)
    result = {'status':'complete' if all(r['error'] is None for r in rows) else 'incomplete', 'generated_at':datetime.now(timezone.utc).isoformat(), 'judge_model':'deepseek-chat', 'top_k':5, 'latency_note':'Local cache may affect timing.', 'summaries':summaries, 'cases':cases, 'results':rows}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    show(summaries, cases)
    if result['status'] != 'complete':
        print('警告：部分请求失败，指标仅使用完成的样本；详见结果文件。')


if __name__ == '__main__': main()

