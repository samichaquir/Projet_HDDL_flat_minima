"""Vérifier liens locaux, notebooks et intégration des compléments, sans entraînement."""

import ast
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, text=True, encoding="utf-8",
    ).splitlines()
    errors = []
    notebooks = 0
    for name in files:
        path = ROOT / name
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=name)
        if path.suffix not in {".md", ".ipynb"}:
            continue
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".ipynb":
            notebook = nbformat.reads(text, as_version=4)
            nbformat.validate(notebook)
            notebooks += 1
            for index, cell in enumerate(notebook.cells):
                if cell.cell_type == "code":
                    ast.parse(cell.source, filename=f"{name}:cellule {index}")
                    if any(o.output_type == "error" for o in cell.outputs):
                        errors.append(f"{name}: sortie d'erreur, cellule {index}")
            text = "\n".join(c.source for c in notebook.cells if c.cell_type == "markdown")
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            target = unquote(target.split("#", 1)[0])
            if target and not re.match(r"[a-zA-Z]+:", target):
                if not (path.parent / target).exists():
                    errors.append(f"{name}: lien introuvable {target}")
    if errors:
        raise SystemExit("\n".join(errors))

    # Exercices courts des chemins qui étaient cassés après le rangement.
    import torch
    from modeles import utils_batch, utils_convergence, utils_mlp_cnn
    from theorie import utils_courbure_2d, utils_minima_1d

    results = utils_mlp_cnn.charge_resultats_notebook(cache=None)
    expected = {(arch, batch, seed) for arch in ("mlp", "cnn")
                for batch in (32, 2048) for seed in range(3)}
    if set(results) != expected:
        raise AssertionError("Grille MLP/CNN enregistrée incomplète")
    x = torch.linspace(-1, 1, 2 * 784).reshape(2, 784)
    shifted = utils_mlp_cnn.jeux_shiftes(x, x)
    if len(shifted) != 3 or any(j["X"].shape != x.shape or not torch.isfinite(j["X"]).all()
                                for j in shifted):
        raise AssertionError("Shifts des compléments invalides")
    print(f"Liens locaux, {notebooks} notebooks, imports et intégration MLP/CNN : OK")


if __name__ == "__main__":
    main()
