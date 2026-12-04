# Do flat minima generalize better?

Projet HDDL de Mathys, Sami et Saad : la sensibilité des poids explique-t-elle
la généralisation et la robustesse au-delà du taux d'apprentissage et du batch ?

**[Executive summary — 2 pages](Executive_Summary.pdf)** ·
[Protocole](PROTOCOLE.md) · [E1 et E3](mesures/README.md) · [E2](donnees/README.md)

## Résultats

60 MLP MNIST convergés, avec poids et métriques vérifiés.

- **E1 :** sharpness / accuracy test : Kendall τ = −0,392 ; à lr et batch fixés,
  l'intervalle exploratoire atteint zéro. L'apport indépendant n'est pas établi.
- **E2 :** sharpness / baisse moyenne sous shift : τ = +0,542 en global,
  mais −0,367 à lr et batch fixés. Le lien global ne suffit pas à soutenir H2.
- **E3 :** à fonction identique, la mesure par tenseur est multipliée jusqu'à
  539 479 ; la mesure élémentaire reste invariante aux échelles ReLU testées.

## Vérifier et reproduire

```bash
pip install -r requirements.txt
python -m unittest discover -v
python -m mesures.livraison_mnist --verify-only
```

MNIST est téléchargé dans `data/` au premier chargement. Les versions utilisées
sont fixées dans `requirements-mnist-lock.txt` (Python 3.11, CPU).

Les **60 checkpoints et résultats finaux sont versionnés** dans `resultats/mnist/`.
Pour reproduire E2 sans réentraîner, voir [le guide](donnees/README.md#reproduire-e2).
La calibration dans `configs/shifts.json` est déjà faite et doit rester figée.
Les relances locales vont dans `results/`, ignoré par Git.

## Contributions

- **Mathys :** courbure 2D et études complémentaires MLP/CNN, sous un protocole distinct.
- **Sami :** théorie 1D, mesures, campagne des 60 MLP, E1, E3 et livraison.
- **Saad :** transformations, calibration initiale, campagne et analyse E2.

Les anciens résultats Digits sont des [archives](resultats/README.md), pas des
résultats MNIST. Les rapports individuels longs restent locaux ; la source du
résumé collectif est dans `executive_summary/`.
