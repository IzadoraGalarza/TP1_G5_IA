"""Contrato dos arquivos que seguem para o Canvas, sem repetir os ajustes da grade."""

import csv
import hashlib
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
ENTREGA = ROOT / "entrega"


class EntregaFinalTests(unittest.TestCase):
    def test_submission_matches_official_ids_and_template(self):
        with (ENTREGA / "submissao_5.csv").open(encoding="utf-8", newline="") as stream:
            predictions = csv.DictReader(stream)
            self.assertEqual(predictions.fieldnames, ["id", "class_prevista"])
            rows = list(predictions)

        ids = [row["id"] for row in rows]
        self.assertTrue(all(ids))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(row["class_prevista"] in {"normal", "anomaly"} for row in rows))
        self.assertTrue(all(len(row) == 2 for row in rows))

        for name in ("teste_sem_rotulo.csv", "modelo_de_submissao.csv"):
            with self.subTest(name=name):
                with (ROOT / "data" / name).open(encoding="utf-8", newline="") as stream:
                    self.assertEqual(ids, [row["id"] for row in csv.DictReader(stream)])

    def test_executed_notebook_identifies_delivered_submission(self):
        notebook = json.loads((ENTREGA / "Trabalho_Final_Grupo_5.ipynb").read_text(encoding="utf-8"))
        cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertTrue(cells)
        self.assertTrue(all(cell["execution_count"] is not None for cell in cells))
        self.assertFalse(any(out["output_type"] == "error" for cell in cells for out in cell["outputs"]))
        output = "".join("".join(out.get("text", "")) for cell in cells for out in cell["outputs"])
        digest = hashlib.sha256((ENTREGA / "submissao_5.csv").read_bytes()).hexdigest()
        self.assertIn(f"SHA-256: {digest}", output)
        config = json.loads((ROOT / "output" / "etapa_4" / "configuracao_final.json").read_text(encoding="utf-8"))
        self.assertEqual(config["sha256"], digest)
