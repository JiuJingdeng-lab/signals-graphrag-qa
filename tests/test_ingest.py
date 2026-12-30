import json
from pathlib import Path

from src.ingest.clean import clean_text
from src.ingest.pipeline import run_pipeline


def test_clean_preserves_inequalities_and_block_whitespace():
    text = '<strong>Hi</strong> ![alt](img.png) <br> t < 0 and t > -1\n\n\n```\na\n\n\nb\n```'
    result = clean_text(text)
    assert 'Hi' in result and '<strong>' not in result and '![alt]' not in result
    assert 't < 0 and t > -1' in result
    assert 'a\n\n\nb' in result


def test_duplicate_update_and_removed_sources(tmp_path):
    raw = tmp_path / 'raw'
    (raw / 'ch1').mkdir(parents=True)
    a, b = raw / 'ch1/a.md', raw / 'ch1/b.md'
    a.write_text('# Title\n\noriginal', encoding='utf-8')
    b.write_bytes(a.read_bytes())
    manifest, output = tmp_path / 'manifest.json', tmp_path / 'chunks.jsonl'
    first = run_pipeline(raw, manifest, output)
    assert first.duplicates == 1 and first.updated == 1
    old = [json.loads(x)['chunk_id'] for x in output.read_text(encoding='utf-8').splitlines()]
    a.write_text('# Title\n\nchanged content', encoding='utf-8')
    second = run_pipeline(raw, manifest, output)
    assert set(old) <= set(second.stale_chunk_ids)
    assert second.updated == 2
    a.unlink()
    third = run_pipeline(raw, manifest, output)
    assert third.stale_chunk_ids
    assert all(json.loads(x)['source'] != 'ch1/a.md' for x in output.read_text(encoding='utf-8').splitlines())


def test_formula_block_is_not_split(tmp_path):
    raw = tmp_path / 'raw'
    (raw / 'ch3').mkdir(parents=True)
    formula = '$$\n' + 'x+y=2\\\\\n' * 120 + '$$'
    (raw / 'ch3/a.md').write_text('# A\n\n' + 'Before. ' * 100 + '\n\n' + formula + '\n\nAfter.', encoding='utf-8')
    out = tmp_path / 'chunks.jsonl'
    run_pipeline(raw, tmp_path / 'manifest.json', out)
    chunks = [json.loads(line)['text'] for line in out.read_text(encoding='utf-8').splitlines()]
    assert any(formula in chunk for chunk in chunks)
    assert all(chunk.count('$$') % 2 == 0 for chunk in chunks)


def test_center_removed_without_harming_inequalities():
    from src.ingest.clean import clean_text
    assert clean_text('<center>t < 0 且 t > -1</center>') == 't < 0 且 t > -1'
