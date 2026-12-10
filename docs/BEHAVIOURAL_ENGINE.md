# Moteur comportemental LeChiffre — champ de gradients causal

## Modèle

Le pipeline `--train-causal-field` entraîne un générateur conditionnel G et un blueprint Z₀, communs à tous les joueurs. Z₀ et le latent individuel Z₁ appartiennent au même espace continu de 32 dimensions. Chaque joueur commence exactement à Z₀. Les identifiants pseudonymes servent exclusivement au regroupement des mains et à l'exclusion de mains entières ; ils ne sont pas des entrées du réseau. Les cartes publiques et privées ne sont pas des entrées.

Pour le contexte pré-décision C, G calcule un état caché de largeur 64 :

```
h = tanh(W_C C + W_Z Z + b + (U_C C) ⊙ (U_Z Z))
```

Les projections U_C et U_Z sont linéaires, à biais fixés à zéro. Leurs matrices utilisent l'initialisation Xavier uniforme déterministe du générateur. L'interaction multiplicative est commune aux trois têtes ; aucune dimension latente n'est réservée à une action ou une composante. Le Jacobien latent de l'état est `diag(1-h²) (W_Z + diag(U_C C) U_Z)`.

- Action : distribution softmax sur le masque exact des cinq actions légales.
- Sizing : distribution conditionnelle pour Bet/Raise, sur les classes occupées de 0,1 BB et l'atome all-in. Le moteur fournit les bornes intégrales en chips, la granularité et la BB ; les coefficients cubiques B-spline définissent les logits des classes ordinaires. L'exécution d'une classe choisit le montant légal non-all-in le plus proche de son centre (égalité vers le montant inférieur).
- Timing : normale conditionnée par Action et Sizing dans `log1p(ms)`, avec moyenne entraînable et écart-type `softplus(raw_scale)+0.05`.

La NLL par décision est la somme des NLL Action, Sizing conditionnel lorsque applicable, et Timing lorsqu'il est observé. La normalisation des lois de probabilité fait partie de leur définition. Le modèle ne déduit jamais la légalité à partir de l'action cible.

## Spécialisation directe

Sur une main complète du joueur H_t, toutes les prédictions utilisent le même état avant main Z_t. Après observation, la transition unique est :

```
g_t = sum_{d in H_t} grad_Z NLL(G, Z_t, d)
Z_{t+1} = Z_t - g_t
```

Les gradients et les coordonnées de cette trajectoire sont en f64. Le coefficient de transition est exactement un. Il n'existe ni recherche de pas, ni précision accumulée, ni moyenne des contributions, ni régularisation vers Z₀, ni contrainte de déplacement. Un gradient nul laisse naturellement Z inchangé. Les dimensions et les valeurs finies sont vérifiées ; une erreur numérique interrompt la commande. G reste fixe pendant une trajectoire et sa rétropropagation. Les paramètres G sont persistés en f32 et les calculs des couches denses utilisent les poids convertis en f64. Les biais des projections multiplicatives sont constants.

## Apprentissage causal

Une époque comprend toutes les décisions de Train retenues, une fois chacune. Chaque joueur possède une trajectoire chronologique complète depuis Z₀. Il n'existe pas de réinitialisation intermédiaire par fenêtre ou profondeur. Une trajectoire à mains chevauchantes est refusée : la transition de main complète exige que la main précédente soit terminée avant la suivante.

L'objectif unique est `sum_i sum_t L_{i,t}(G,Z_{i,t})`, où `L_{i,t}` est la somme des NLL de la main avant observation. Les gradients directs et temporels sont calculés au même snapshot G/Z₀ sur tout Train. Si v désigne l'adjoint des pertes strictement futures par rapport à Z_{t+1}, la récurrence inverse est :

```
adjoint_Z_t = g_t + v - H_ZZ(L_t) v
grad_G += grad_G L_t - H_GZ(L_t) v
```

Les produits Hessien-vecteur et les dérivées mixtes sont analytiques, y compris les têtes conditionnelles et la modulation. Les différences finies sont des contrôles de tests. L'adjoint final de chaque trajectoire contribue à Z₀. La somme des gradients des trajectoires est appliquée une seule fois par époque via Adam pour G et Z₀, avec leurs taux explicitement configurés. Les trajectoires des joueurs sont évaluées en parallèle sur les CPU disponibles, avec OpenBLAS à un thread par appel. La réduction des gradients suit l’ordre des identifiants, indépendamment de l’ordonnancement des travailleurs. Les contextes et les bases cubiques sont préparés une seule fois ; les produits directs et mixtes sont calculés conjointement au retour. Les produits matriciels `DᵀX` sont accumulés en blocs de 128 décisions, sans moyenne ni mise à jour des poids entre blocs. Les buffers sont réutilisés et les gradients complets sont contrôlés aux frontières des blocs. Adam n'intervient jamais dans le déplacement de Z₁. Il n'existe ni objectif auxiliaire, ni pondération de classe, ni pénalité géométrique, ni traitement de Z₂ ou A dans ce pipeline.

## Données et commandes

Le pilote lie strictement le Parquet `parquet-v02-prepared`, le manifeste par mains, la chronologie vérifiée et `exact_legality.v1.json` à leurs quatre empreintes. Le manifeste divise les mains retenues complètes en Train/Validation/Test (70/15/15). `hand_index` désigne l'ordre d'ingestion ; les rangs chronologiques proviennent du fichier de chronologie source vérifié. La préparation du Train retire toutes les mains contenant le sujet réservé, y compris les décisions des autres joueurs sur ces mains. La couverture Train est contrôlée par le nombre de décisions. Test n'est sélectionné par aucune commande du pilote.

Les configurations JSON exigent exactement `epochs`, `held_out_subject_id`, `seed`, `generator_lr`, `z0_lr`. Le sujet réservé est 4, 5 ou 7. Le nombre d'époques, la graine et les deux taux sont positifs ; la dimension 32 et la largeur 64 font partie du contrat du pilote. Z₀ est initialisé à zéro. Les commandes s'exécutent dans le conteneur runtime :

```
--train-causal-field <config.json> <parquet-dir> <manifest.json> <chronology.json> <new-checkpoint.json> <new-training.jsonl>
--resume-causal-field <epoch.train.json> <parquet-dir> <manifest.json> <chronology.json> <new-checkpoint.json> <new-training.jsonl>
--replay-causal-field <checkpoint.json> <parquet-dir> <manifest.json> <chronology.json> <new-report.jsonl>
```

Le checkpoint `lechiffre.causal-field.context-modulation.v1` contient G, Z₀ f64, la configuration, les empreintes des données et son identifiant déterministe. Le checkpoint d’inférence contient uniquement les paramètres nécessaires au replay. Le répertoire `<new-checkpoint.json>.epochs/` contient, pour chaque époque terminée, `epoch-NNNNNN.json` (inférence) et `epoch-NNNNNN.train.json` (état complet de reprise, avec les deux états Adam, la configuration totale, l’époque, les métriques et les empreintes). La reprise exige un état d’entraînement valide et des chemins de sortie neufs ; elle conserve le nombre total d’époques et les taux. Le tampon du rapport est vidé à chaque époque et la console indique la préparation, les débuts et fins d’époques et la progression des passages avant et inverse. Les nombres JSON sont relus avec round-trip f64. Les sorties ne remplacent jamais un fichier existant. Les formats incompatibles et les empreintes divergentes sont des erreurs. Le rapport d'entraînement contient les sommes NLL et les matrices de confusion avant la mise à jour de chaque époque, le gradient Z₀, le Z₀ après mise à jour et l'identifiant du checkpoint final. Le rapport d'entraînement ne sélectionne aucun checkpoint sur les cibles réservées.

## Replay prédictif

Pour le modèle qui exclut le joueur 7, les joueurs connus 3, 6, 8, 11, 13 et 14 utilisent les 100 dernières mains Train retenues, puis les mêmes cibles Validation à chaque profondeur. Le joueur réservé utilise les 100 premières mains Train réservées et les mains Train réservées suivantes comme cibles. Les modèles qui excluent 4 et 5 mesurent chacun leur sujet réservé. L'exclusion est rétrospective par identité, pas une coupure globale chronologique au début de la Query.

Le replay vérifie l'empreinte du couple Support/Query de chaque sujet (mains, rangs et indices des décisions), et l'absence de chevauchement temporel. Les profondeurs sont 0, 1, 2, 5, 10, 25, 50, 100, dans une unique trajectoire Support. Les décisions Query ne modifient jamais Z ni G. Le rapport exporte les latents et gradients bruts des transitions, les sommes NLL séparées, les matrices de confusion, les effectifs et taux de reconnaissance par action, les corrections et les nouvelles erreurs contre Z₀, pour chaque sujet et cohorte. Les agrégats additionnent les décisions ; l'accuracy est un rapport de compteurs, pas une moyenne des joueurs.

Les objectifs d'évaluation sont la préservation des références Z₀ (69,17 % connus, 58,74 % inconnus), un gain Z₁ d'au moins 10 points pour chacune des deux cohortes, une progression de la reconnaissance des cinq actions et des NLL comportementales interprétables séparément. Ces objectifs ne constituent pas des termes de la fonction d'apprentissage.

## Diagnostic différentiel

La commande `--diagnose-causal-field <support|train> <checkpoint.json> <parquet-dir> <manifest.json> <chronology.json> <new-report.jsonl>` mesure un checkpoint figé, sans mise à jour des paramètres ni sélection de modèle. Le mode `support` vérifie les sélections Support/Query du replay, déroule les 100 mains de chaque Support et mesure les préactivations et les dérivées de tanh sur les mêmes décisions Query à Z₀ et après la première main. Le mode `train` couvre chaque trajectoire Train intégrale, avec l'exclusion de mains entières définie par le checkpoint. Test est exclu des deux modes.

Pour la première main de chaque trajectoire, le rapport contient les NLL et gradients latents Action, Sizing et Timing séparés, les sommes par main, le gradient joint de production et le résidu de décomposition. Les préactivations, les dérivées de tanh et les paramètres/dérivées Timing sont mesurés à Z avant la transition puis à Z après la transition, sur les mêmes observations. La Jacobienne J = I − H_Z L_main est reconstruite par produits Hessienne-vecteur analytiques sur les 32 vecteurs de la base canonique, avant et après la transition ; la seconde mesure décrit la même main réévaluée, et non une deuxième transition réelle. Les matrices utilisent les lignes pour les coordonnées de sortie et les colonnes pour les coordonnées d'entrée.

Sur toutes les mains de chaque trajectoire, le passage inverse part d'un adjoint terminal nul et mesure les normes du gradient, de l'adjoint futur, du produit Hessienne-vecteur, de l'adjoint transporté et de l'adjoint courant, selon la récurrence d'entraînement. Les vecteurs de la première transition et l'adjoint final en Z₀ sont exportés. Une erreur numérique est enregistrée avec sa phase et sa main ; la trajectoire concernée ne reçoit aucun résultat substitué, et le résumé indique explicitement `complete: false`. Les autres erreurs interrompent la publication. Le diagnostic n'exécute ni Adam ni une nouvelle règle de spécialisation.

## Périmètres indépendants

Les API `HierarchicalTrainer`, `PlayerBaselineAdapter` et les commandes hiérarchiques/adaptatives Z₀/Z₁/Z₂ restent des interfaces distinctes, avec leurs propres objectifs et états. Elles partagent G et le moteur de légalité, mais ne sont pas appelées par le pipeline causal. Les formats hiérarchiques sont `lechiffre.hierarchical.checkpoint.v13-cubic-bb-nll-context-modulation.v1` et `lechiffre.hierarchical.checkpoint.v14-episodic-joint-context-modulation.v1` ; leurs checkpoints ne sont pas acceptés par le replay causal. La spécialisation directe de ce pilote n'est pas l'adaptateur de production.

Le toolchain et le runtime sont les images Docker du dépôt ; le moteur utilise OpenBLAS LP64. Le poste hôte ne requiert pas Rust. Les contrôles d'intégration et tests s'exécutent via `make test` et `make build`.
