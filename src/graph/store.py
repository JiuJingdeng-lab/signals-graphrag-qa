"""Neo4j graph persistence and evidence-aware neighborhood search."""
from neo4j import GraphDatabase
from src.config import get_settings
from .schema import normalize_entity


def unique_path_lines(lines):
    return list(dict.fromkeys(lines))


class GraphStore:
    def __init__(self, alias_map, settings=None):
        settings = settings or get_settings()
        self.alias_map = alias_map
        self.driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))

    def close(self):
        self.driver.close()

    def reset(self):
        with self.driver.session() as session:
            session.run('MATCH (n) DETACH DELETE n').consume()

    def write_triples(self, triples):
        with self.driver.session() as session:
            session.run('CREATE CONSTRAINT entity_name IF NOT EXISTS FOR (n:Entity) REQUIRE n.name IS UNIQUE').consume()
            for t in triples:
                # Labels and relation are validated Literal values, never user-supplied Cypher.
                query = f'''MERGE (h:Entity {{name: $head}})
                SET h:`{t.head.label}`
                MERGE (tail:Entity {{name: $tail}})
                SET tail:`{t.tail.label}`
                MERGE (h)-[r:`{t.relation}`]->(tail)
                SET r.sources = CASE WHEN $source IN coalesce(r.sources, []) THEN r.sources ELSE coalesce(r.sources, []) + $source END,
                    r.chunk_ids = CASE WHEN $chunk_id IN coalesce(r.chunk_ids, []) THEN r.chunk_ids ELSE coalesce(r.chunk_ids, []) + $chunk_id END,
                    r.sections = CASE WHEN $section IN coalesce(r.sections, []) THEN r.sections ELSE coalesce(r.sections, []) + $section END'''
                session.run(query, head=t.head.name, tail=t.tail.name, source=t.source, section=t.section, chunk_id=t.chunk_id).consume()

    def query_subgraph(self, keywords, max_hops=2, limit=20):
        if max_hops not in (1, 2) or limit <= 0:
            raise ValueError('max_hops must be 1 or 2 and limit positive')
        if isinstance(keywords, str):
            keywords = keywords.split()
        terms = [normalize_entity(k, self.alias_map).casefold() for k in keywords if k.strip()]
        if not terms:
            return ''
        query = f'''MATCH (start:Entity)
        WHERE any(term IN $terms WHERE toLower(start.name) CONTAINS term OR term CONTAINS toLower(start.name))
        MATCH p=(start)-[*1..{max_hops}]-(other:Entity)
        RETURN p LIMIT $scan_limit'''
        lines = []
        with self.driver.session() as session:
            for record in session.run(query, terms=terms, scan_limit=limit * 20):
                path = record['p']
                parts = []
                for rel in path.relationships:
                    sources = ', '.join(rel.get('sources', [])) or 'unknown'
                    parts.append(f'{rel.start_node["name"]} -[{rel.type}; source: {sources}]-> {rel.end_node["name"]}')
                lines.append(' | '.join(parts))
        return '\n'.join(unique_path_lines(lines)[:limit])

    def query_evidence_chunk_ids(self, keywords, max_hops=2, limit=5):
        if max_hops not in (1, 2) or limit <= 0:
            raise ValueError('max_hops must be 1 or 2 and limit positive')
        if isinstance(keywords, str):
            keywords = keywords.split()
        terms = list(dict.fromkeys(normalize_entity(k, self.alias_map).casefold() for k in keywords if k.strip()))
        if not terms:
            return []
        query = '''MATCH (start:Entity)-[r]-(other:Entity)
        WHERE toLower(start.name) IN $terms
        UNWIND coalesce(r.chunk_ids, []) AS chunk_id
        RETURN chunk_id, count(DISTINCT start) AS matches
        ORDER BY matches DESC, chunk_id ASC LIMIT $limit'''
        with self.driver.session() as session:
            return [record['chunk_id'] for record in session.run(query, terms=terms, limit=limit)]

    def get_stats(self):
        with self.driver.session() as session:
            nodes = session.run('MATCH (n) RETURN count(n) AS count').single()['count']
            edges = session.run('MATCH ()-[r]->() RETURN count(r) AS count').single()['count']
        return {'nodes': nodes, 'relationships': edges}

