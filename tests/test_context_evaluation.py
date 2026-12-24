import csv
import tempfile
import unittest
from pathlib import Path

import torch

from examples.evaluate_fnosets_context import compare, context_indices, encode_pairs, evaluate
from models import FNOSets
from utils.darcy_dataset import DarcyOperator
from utils.darcy_losses import relative_l2


class TestContextEvaluation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.model = FNOSets(n_modes=(4, 4), hidden_channels=4,
                             encoder_layers=1, decoder_layers=1, normalization={
                                 "f": {"mean": [3.0], "std": [2.0]},
                                 "u": {"mean": [-1.0], "std": [0.25]},
                             }).eval()
        self.ops = {i: DarcyOperator(torch.ones(9, 9), torch.randn(5, 6, 6), torch.randn(5, 6, 6))
                    for i in range(4)}

    @torch.no_grad()
    def test_cached_predictions_match_forward_calls(self):
        indices = context_indices(5, 4, torch.Generator().manual_seed(3))
        for q, row in enumerate(indices.tolist()):
            self.assertEqual(sorted(row + [q]), list(range(5)))
        indices = indices[:, :3]
        op = self.ops[0]
        query, target = op.f[:, None], op.u[:, None]
        direct, pooled = [], []
        for source in (op, self.ops[1]):
            direct.append(self.model(source.f[indices, None], source.u[indices, None], query))
            pooled.append(encode_pairs(self.model, source, 2, "cpu")[indices].mean(1))
        metrics = compare(self.model, self.model.encode_query(query), target, *pooled)
        for i, prediction in enumerate(direct):
            torch.testing.assert_close(metrics[:, i].mean(), relative_l2(prediction, target))
        torch.testing.assert_close(metrics[:, 2], metrics[:, 1] - metrics[:, 0])
        no_swap = compare(self.model, self.model.encode_query(query), target, pooled[0], pooled[0])
        torch.testing.assert_close(no_swap[:, 2:], torch.zeros(5, 2))

    def test_repeated_queries_and_donors(self):
        splits = {"train": [1, 3], "val": [0], "test": [2]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.csv"
            evaluate(self.model, self.ops, splits, [1, 4], 2, 3, "cpu", 0, path)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4 * 5 * 2 * 2)
        for row in rows:
            self.assertIn(int(row["donor_id"]), splits["train"])
            self.assertNotEqual(row["donor_id"], row["operator_id"])
        for size in ("1", "4"):
            self.assertEqual(
                sorted((int(r["operator_id"]), int(r["query"]), int(r["repeat"]))
                       for r in rows if r["n_context"] == size),
                [(i, q, draw) for i in range(4) for q in range(5) for draw in range(2)])
