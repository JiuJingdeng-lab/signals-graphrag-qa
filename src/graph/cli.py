import argparse
import json
from pathlib import Path
from src.config import get_settings, setup_logging
from src.llm_client import SiliconFlowClient
from .extractor import Extractor
from .schema import load_alias_map
from .store import GraphStore


def select_chunks(chunks, sources):
    if not sources:
        yield from chunks
        return
    selectors = []
    for item in sources.split(','):
        path, sep, section = item.strip().partition('#')
        path = path.strip().strip('/')
        if not path or (sep and not section.strip()):
            raise ValueError('invalid source selector')
        selectors.append((path, section.strip() if sep else None))
    for chunk in chunks:
        for path, section in selectors:
            source = chunk['source']
            if (source == path or source.startswith(path + '/')) and (section is None or chunk['section'] == section):
                yield chunk
                break


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build')
    build.add_argument('--limit', type=int)
    build.add_argument('--sources', help='comma-separated paths, chapters, or path#section selectors')
    build.add_argument('--reset', action='store_true', help='delete all nodes and relationships before writing')
    query = sub.add_parser('query')
    query.add_argument('keywords')
    query.add_argument('--hops', type=int, choices=[1, 2], default=2)
    query.add_argument('--limit', type=int, default=20)
    args = parser.parse_args()
    setup_logging()
    settings = get_settings()
    aliases = load_alias_map(settings.aliases_path)
    store = GraphStore(aliases, settings)
    try:
        if args.command == 'build':
            if args.limit is not None and args.limit < 0:
                parser.error('--limit must be non-negative')
            chunks = (json.loads(line) for line in Path('data/processed/chunks.jsonl').read_text(encoding='utf-8').splitlines() if line.strip())
            selected = select_chunks(chunks, args.sources)
            extractor = Extractor(SiliconFlowClient(settings), aliases)
            triples = extractor.extract(selected, args.limit)
            for t in triples:
                print(json.dumps(t.model_dump(), ensure_ascii=False))
            print(f'Valid triples: {len(triples)}; filtered: {extractor.filtered_count}', flush=True)
            if args.reset:
                store.reset()
                print('Neo4j graph reset.', flush=True)
            store.write_triples(triples)
            print('Neo4j stats:', json.dumps(store.get_stats(), ensure_ascii=False))
        else:
            print(store.query_subgraph(args.keywords, args.hops, args.limit) or 'No matching paths.')
    finally:
        store.close()


if __name__ == '__main__':
    main()
