"""Offline, incremental ingestion of core chapters."""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from src.config import get_settings, setup_logging
from .chunker import chunk_document
from .clean import clean_text
from .manifest import file_hash, load_manifest, save_manifest

log = logging.getLogger('signals-graphrag-qa.ingest')


@dataclass
class Result:
    scanned: int = 0
    updated: int = 0
    unchanged: int = 0
    duplicates: int = 0
    stale_chunk_ids: list[str] = field(default_factory=list)
    total_chunks: int = 0
    average_length: float = 0.0


def run_pipeline(raw_dir: Path, manifest_path: Path, output_path: Path, *, force_sources=None) -> Result:
    raw_dir, manifest_path, output_path = map(Path, (raw_dir, manifest_path, output_path))
    old = load_manifest(manifest_path)
    previous = {}
    if output_path.exists():
        for line in output_path.read_text(encoding='utf-8').splitlines():
            item = json.loads(line)
            previous.setdefault(item['source'], []).append(item)
    files = sorted(p for n in range(1, 6) for p in (raw_dir / f'ch{n}').rglob('*.md') if p.is_file())
    result = Result(scanned=len(files))
    entries, chunks, seen = {}, [], set()
    for path in files:
        source = path.relative_to(raw_dir).as_posix()
        digest = file_hash(path)
        prior = old.get(source)
        if digest in seen:
            log.info('%s: skipped (duplicate)', source)
            result.duplicates += 1
            if prior:
                result.stale_chunk_ids.extend(prior['chunk_ids'])
            continue
        seen.add(digest)
        cached = previous.get(source, [])
        expected = prior['chunk_ids'] if prior else []
        cache_valid = [c['chunk_id'] for c in cached] == expected and all(c['file_hash'] == digest for c in cached)
        if prior and prior['file_hash'] == digest and cache_valid and source not in (force_sources or ()):
            log.info('%s: skipped (unchanged)', source)
            result.unchanged += 1
            generated = cached
        else:
            if prior:
                result.stale_chunk_ids.extend(prior['chunk_ids'])
            generated = [c.model_dump() for c in chunk_document(clean_text(path.read_text(encoding='utf-8')), source, digest)]
            result.updated += 1
            log.info('%s: %s (%d chunks)', source, 'updated' if prior else 'added', len(generated))
        entries[source] = {'source': source, 'file_hash': digest, 'chunk_ids': [c['chunk_id'] for c in generated]}
        chunks.extend(generated)
    for source in old.keys() - {p.relative_to(raw_dir).as_posix() for p in files}:
        result.stale_chunk_ids.extend(old[source]['chunk_ids'])
        log.info('%s: removed', source)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp = output_path.with_suffix(output_path.suffix + '.tmp')
    temp.write_text(''.join(json.dumps(c, ensure_ascii=False) + '\n' for c in chunks), encoding='utf-8')
    temp.replace(output_path)
    save_manifest(manifest_path, entries)
    result.total_chunks = len(chunks)
    result.average_length = sum(len(c['text']) for c in chunks) / len(chunks) if chunks else 0.0
    log.info('scanned=%d added/updated=%d skipped (unchanged)=%d skipped (duplicate)=%d chunks=%d average characters=%.1f stale=%d', result.scanned, result.updated, result.unchanged, result.duplicates, result.total_chunks, result.average_length, len(result.stale_chunk_ids))
    return result


def main():
    setup_logging()
    run_pipeline(get_settings().raw_data_dir, Path('storage/manifest.json'), Path('data/processed/chunks.jsonl'))


if __name__ == '__main__':
    main()
