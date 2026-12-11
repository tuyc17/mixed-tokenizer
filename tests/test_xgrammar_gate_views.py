"""XE2 allocation-free graph views must preserve the original fixed point."""
from __future__ import annotations

from collections import deque
import copy
import json
import random
import unittest

from mixed_tokenizer import grammar_gate as gg


def _reference_summarize(graph, summaries, budget):
    """The pre-XE2 algorithm over eagerly copied adjacency tuples."""
    adjacency = tuple(
        tuple(tuple(edge) for edge in graph.edges[begin:end])
        for begin, end in zip(graph.offsets, graph.offsets[1:])
    )
    result = []
    repeated = {}
    for initial in range(4):
        pending = deque([(graph.start, initial)])
        visited = {(graph.start, initial)}
        outputs = 0
        while pending:
            source, pattern = pending.popleft()
            if source in graph.ends:
                outputs |= 1 << pattern
            for lower, upper, target in adjacency[source]:
                budget[0] -= 1
                if budget[0] < 0:
                    raise ValueError('semantic gate analysis budget exceeded')
                if lower >= 0:
                    relation = gg._byte_range(lower, upper)
                elif lower == -1:
                    relation = gg._IDENTITY
                elif lower == -2:
                    relation = summaries[upper]
                elif lower == -4:
                    rule, minimum, maximum = graph.auxiliary[upper:upper + 3]
                    key = (rule, minimum, maximum)
                    if key not in repeated:
                        repeated[key] = gg._repeat(summaries[rule], minimum, maximum)
                    relation = repeated[key]
                else:
                    raise ValueError('semantic gate requires byte-only FSM edges')
                for following in range(4):
                    node = (target, following)
                    if relation[pattern] & (1 << following) and node not in visited:
                        visited.add(node)
                        pending.append(node)
        result.append(outputs)
    return tuple(result)


class GraphViewEquivalenceTests(unittest.TestCase):
    def test_random_graphs_match_eager_adjacency_reference(self):
        ranges = ((0, 255), (13, 13), (10, 10), (0, 12), (14, 255), (32, 126))
        for seed in range(200):
            rng = random.Random(seed)
            nodes = 1 + rng.randrange(5)
            rule_count = 1 + rng.randrange(5)
            edges, offsets, auxiliary = [], [0], []
            for _source in range(nodes):
                for _ in range(rng.randrange(4)):
                    target = rng.randrange(nodes)
                    kind = rng.choice(('byte', 'epsilon', 'rule', 'repeat'))
                    if kind == 'byte':
                        lower, upper = rng.choice(ranges)
                    elif kind == 'epsilon':
                        lower, upper = -1, 0
                    elif kind == 'rule':
                        lower, upper = -2, rng.randrange(rule_count)
                    else:
                        lower, upper = -4, len(auxiliary)
                        minimum = rng.randrange(3)
                        maximum = -1 if rng.randrange(2) else minimum + rng.randrange(3)
                        auxiliary.extend((rng.randrange(rule_count), minimum, maximum))
                    edges.append([lower, upper, target])
                offsets.append(len(edges))
            graph = gg._RuleGraph(
                edges, offsets, auxiliary, rng.randrange(nodes),
                frozenset(node for node in range(nodes) if rng.randrange(2)),
            )
            summaries = [
                tuple(rng.randrange(16) for _ in range(4)) if rng.randrange(2) else
                rng.choice((gg._EMPTY, gg._IDENTITY, gg._byte_range(0, 255), gg._byte_range(13, 13)))
                for _ in range(rule_count)
            ]
            with self.subTest(seed=seed):
                expected_budget = [1_000_000]
                actual_budget = [1_000_000]
                expected = _reference_summarize(graph, summaries, expected_budget)
                actual = gg._summarize_rule(graph, summaries, actual_budget)
                self.assertEqual(actual, expected)
                self.assertEqual(actual_budget, expected_budget)

    def test_real_native_graph_views_do_not_mutate_input(self):
        import xgrammar as xgr
        compiler = xgr.GrammarCompiler(
            xgr.TokenizerInfo(
                [bytes([i]) for i in range(256)] + [b'<eos>'], stop_token_ids=[256]
            ), max_threads=1, cache_enabled=False,
        )
        package = json.loads(compiler.prepare_byte_grammar(
            xgr.Grammar.from_ebnf('root ::= "a" [b-z]*')
        ))
        grammar = json.loads(package['grammar_json'])
        before = copy.deepcopy(grammar)
        graphs = gg._rule_graphs(grammar)
        self.assertEqual(len(graphs), len(grammar['per_rule_fsms']))
        for graph, entry in zip(graphs, grammar['per_rule_fsms']):
            fsm = entry[0][0]
            self.assertIs(graph.edges, fsm['edges']['data_'])
            self.assertIs(graph.offsets, fsm['edges']['indptr_'])
            self.assertIs(graph.auxiliary, fsm['edge_aux_data'])
        gg.semantic_gate(grammar)
        self.assertEqual(grammar, before)


if __name__ == '__main__':
    unittest.main()
