# LeChiffre — Behavioral Engine hiérarchique Z₀ / Z₁ / Z₂

LeChiffre dispose d'un **seul Analyzer A**, d'un **seul Generator G** et d'un **même espace latent** pour les trois niveaux. Les entraînements A/G historiques, la CLI qui les pilotait et les anciens checkpoints ont été supprimés. **Aucune migration silencieuse ni repli sur l'ancien trainer n'est autorisé.**

## Signification des niveaux

- **Z₀ (blueprint)** : vecteur latent global entraîné uniquement à partir des mains humaines de la partition Train. Le vecteur est appris conjointement avec G. Son écart-type de référence reste un hyperparamètre explicite ; ce n'est pas une incertitude populationnelle calibrée.
- **Z₁ (baseline individuelle)** : vecteur initialisé **exactement à Z₀**. Il est adapté après chaque main observée du joueur, avec G fixé, en utilisant la vraisemblance jointe action, sizing et timing. Ses précisions diagonales accumulent une approximation empirique de l'information. La distance de Z₁ à Z₀ n'est pas forcée à croître.
- **Z₂ (état instantané)** : distribution inférée par A pour une décision donnée. Le **prior** ne lit que les caractéristiques avant action et Z₁ ; le **posterior** peut lire `ObservedAction` après l'action. Ces deux chemins partagent les mêmes paramètres de A. La reconstruction posterior n'est jamais présentée comme une prédiction prospective.

Aucune carte privée, carte publique, nom de joueur ou identifiant n'entre dans A ou G. L'identifiant pseudonyme sert seulement au regroupement des mains et à la persistance des profils.

## Entraînement

Le seul trainer est `HierarchicalTrainer` dans `src/datasets/behaviour_parquet_loader/hierarchical_training.rs`.

1. **Blueprint** : `train_blueprint_epoch()` met à jour Z₀ et G sur toutes les décisions Train, y compris celles des sujets non sélectionnés pour Personalization. Les mini-batches déterministes suivent l'ordre d'ingestion des mains, puis l'ordre des sujets dans la main. `blueprint_batch_decisions` est obligatoire ; le dernier mini-batch incomplet est utilisé. Le nombre de décisions doit égaler la couverture Train et `optimizer_steps` indique le nombre réel de mises à jour.
2. **Personnalisation** : `train_personalization_epoch()` parcourt toutes les décisions des sujets sélectionnés dans Train, par `(hand_index, subject_id, sequence_index)`. Chaque sujet possède un état Z₁ et précision initialisé depuis Z₀ au début de chaque trajectoire disjointe de `support_hands` mains exploitables (au moins une décision du sujet). Le dernier bloc incomplet est conservé. Les mains sans décision du sujet ne consomment pas le budget. G apprend uniquement la NLL jointe (action, sizing conditionnel et timing) de G(C, Z₁ avant la main). Après la dernière décision du sujet dans une main complète, l'adaptateur met à jour son état une seule fois, sans modifier G. Les états traversent les mises à jour Adam ; si une main traverse deux batches, son adaptation utilise le G du batch contenant sa dernière décision. Il n'y a ni fenêtre Support glissante, ni replay des anciennes mains, ni gradient à travers l'adaptation. L'adaptateur réévalue uniquement les décisions de la main qui vient de se terminer pour son gradient latent. Les batches mixtes conservent `blueprint_batch_decisions` décisions, dernier batch incomplet inclus. Z₀ et A restent figés. Le vecteur, la précision et les compteurs sont réinitialisés ensemble à chaque frontière de trajectoire et au début de chaque nouvelle époque. Les profils utilisés pour prédire les mains d’une trajectoire complète ont de 0 à `support_hands - 1` mains d’historique. Le protocole Momentary reste inchangé.
3. **Momentané** : `train_momentary_epoch()` entraîne A et G à partir du prior, du posterior et d'une KL conditionnelle, toujours à paramètres fixes pendant la construction d'un batch. Le prior ne lit pas l'action actuelle. G utilise uniquement la moyenne des NLL jointes des deux branches Z₂. Z₁ reste adapté directement via G sur Support, sans dépendance aux Z₂ inférés.

Chaque phase a son objectif propre, sans termes auxiliaires aux niveaux précédents. `mean_objective` rapporte la NLL jointe de la phase (Z₀, Z₁, ou moyenne des tirages prior/posterior), hors KL. Les mesures Z₀ et Z₁ restent des diagnostics, pas des objectifs ajoutés. Les modifications de G peuvent changer les prédictions à Z₀ même si le vecteur Z₀ reste figé.

La séparation globale est **Train / Validation / Test** sur des mains entières, par manifeste validé. Pour Momentary, Support et Query sont des rôles locaux **strictement à l'intérieur de Train** : le sampler de `training_data.rs` crée des Query successives non dupliquées pour chaque joueur, en prenant pour chaque Query un Support constitué des `support_hands` mains Train immédiatement précédentes. Le dernier bloc Query peut contenir moins de `query_hands` mains. Les mains qui n'ont pas de décision cible peuvent servir de Support. Une main rejetée à l'import ou structurellement invalide ne fournit aucun événement. Toute décision exploitée requiert un `LegalActionSpace` issu du replay exact `rs-poker`, jamais inféré à partir de l'action observée.

### Découpage des mains retenues, sans fuite entre décisions

La commande `--split-behaviour-dataset-hands <parquet-dir> <new-manifest.json>`
crée, en Rust, un manifeste **70 % train / 15 % validation / 15 % test**, en
comptant les **mains retenues complètes**, jamais les décisions. Les deux
premières tailles sont arrondies à l'entier inférieur et le reliquat est
attribué au test. Le manifeste conserve pour chaque main son `hand_id`, son
`hand_index`, son nombre de décisions et sa taille de table. Il inclut
l'empreinte déterministe non cryptographique utilisée par les checkpoints.
Il indique aussi les effectifs disponibles pour chaque sujet pseudonymisé
dans chaque partition.

Exécution depuis le Makefile existant avec le répertoire de données monté en
`/host` dans Docker :

```bash
DATA="$HOME/lechiffre-data-v02"
RUN_OPTIONS="--user $(id -u):$(id -g) --volume ${DATA}:/host"
sudo make behavioural RUN_OPTIONS="$RUN_OPTIONS" ARGS="--split-behaviour-dataset-hands /host/parquet-v02-prepared /host/hand-split-v02.json"
```

Pour 17 611 mains, le découpage comprend 12 327 mains train, 2 641 validation
et 2 643 test. Tous les événements d'une même main et toutes ses associations
aux joueurs restent dans une partition unique. Le dataset Parquet d'origine est
conservé intact ; le chemin du manifeste doit être nouveau.

**Le `hand_index` représente l'ordre d'ingestion, pas un horodatage réel.** Le manifeste ne prouve donc pas la chronologie des sessions. En revanche, les identités de toutes les mains, leurs décisions, les effectifs des partitions, les effectifs par sujet et l'empreinte du dataset sont vérifiés contre le Parquet à chaque commande.

Le format canonique est **`lechiffre.ingestion-hand-split.v2`** (algorithme 2). Le champ incorrect `hierarchical_training_integration` a été supprimé. Le lecteur rejette un manifeste v1 : regénérer uniquement le manifeste à partir du même Parquet par `--split-behaviour-dataset-hands`, sans réimporter ni réauditer le dataset. Aucun manifeste incomplet, altéré ou lié à un autre dataset n'est accepté.

### Dataset autonome : légalité exacte stockée une fois

La source de vérité de la légalité reste le replay `rs-poker` : à l'import CSV/JSON,
le moteur reconstruit les masques d'actions autorisées et les bornes intégrales de mise.
À partir de cette version, `--export-poker-with-the-boys-parquet` scelle également
`exact_legality.v1.json` dans le répertoire du dataset. Le fichier ne contient
aucun identifiant de joueur ; il conserve pour chaque décision retenue le masque
`fold/check/call/bet/raise` et les bornes exactes (`min_added_chips`,
`max_added_chips`, `chip_unit`, `big_blind_chips`). Un champ ne peut pas être reconstruit
ou déduit d'une action effectivement observée.

Pour **le Parquet déjà exporté**, exécuter une seule fois
`--attach-behaviour-legality <parquet-dir> <fichier-source> <session-id> [...]`
avec **les mêmes sessions sources utilisées lors de l'export initial**. La commande
valide toutes les décisions retenues et refuse les entrées manquantes, les indices
supplémentaires de mains retenues et toute incompatibilité avec le contexte ou
la mise réellement observée. L'attachement est atomique (publication par lien),
non réinscriptible. Les fichiers `events.parquet`, `subjects.parquet`, le split v2
et leur empreinte **restent inchangés** ; aucun nouvel import ou split n'est requis.

**Ensuite toutes les commandes Train / Resume / Evaluate / Select / Create-Baseline /
Advance-Baseline fonctionnent sans CSV/JSON ni session-id.** La lecture vérifie
la version, les identités, le nombre et l'ordre de toutes les décisions, les
limites exactes, l'empreinte du dataset et celle de la légalité. Si la légalité
manque ou ne correspond pas, aucun entraînement ni évaluation ne démarre.
Les checkpoints globaux sont strictement versionnés v13, avec empreinte séparée
de la légalité pour refuser une reprise sur d'autres bornes de jeu.

Le blueprint Z₀/G apprend uniquement sur Train. En Personalization, Z₁ est cumulatif à l’intérieur de chaque trajectoire Train ; en Momentary, Z₁ est adapté sur chaque Support de Train et G/A sont entraînés sur toutes les Query distinctes de Train. En Validation et Test, tous les poids sont figés et Z₁ n'utilise que les dernières `support_hands` mains Train exploitables de chaque joueur (au moins une décision du sujet), un budget explicite lié au checkpoint. Un historique insuffisant est une erreur. **Test ne consomme jamais Validation comme historique.** La métrique Z₂ posterior demeure une reconstruction après observation.

### Configuration explicite

`configs/hierarchical.example.json` contient **toutes les clés obligatoires**. Les anciennes clés `first_query_hand_index`, `first_evaluation_hand_index` et `evaluation_hands` sont refusées ; `support_hands` et `query_hands` décrivent un épisode Momentary interne à Train ; `support_hands` fixe aussi la longueur des trajectoires Personalization (en mains exploitables) et le budget de validation. Il s'agit d'un exemple de syntaxe, non d'hyperparamètres optimisés pour des données réelles : les nombres de mains par épisode et les pseudonymes doivent être remplacés par les valeurs de ton dataset. Toute clé inconnue, clé manquante ou champ de longueur incorrecte entraîne une erreur.

```bash
cargo run --release -- --train-behavioural configs/hierarchical.example.json data/parquet hand-split-v2.json model-v13.json
```

Chaque époque Blueprint et Personalization imprime une validation de Z₀ sur la cohorte de sujets sélectionnés ; chaque époque Personalization imprime aussi une validation de Z₁ avec `support_hands` mains exploitables. Les scores ne consultent jamais Test. Une campagne peut s'arrêter à Blueprint (`personalization_epochs: 0`, `momentary_epochs: 0`) ou à Personalization (`momentary_epochs: 0`). Le checkpoint est alors enregistré et peut être repris avec une configuration de reprise explicite ; aucun retour à une phase antérieure n'est accepté.

```bash
cargo run --release -- --evaluate-blueprint blueprint-v13.json data/parquet hand-split-v2.json blueprint-validation.json
```

L'ordre d'ingestion ne constitue pas une preuve de chronologie temporelle. L'application refuse de remplacer un chemin existant.

### Contrôle de la personnalisation avec G figé

Dès la fin de Blueprint, `--benchmark-personalization` mesure l'apport de Z₁ indépendamment de toute phase ultérieure. La commande accepte également un checkpoint après Personalization ou Momentary. Elle ne modifie ni Z₀, ni G, ni A, ni leurs états d'optimisation et ne sauvegarde aucun checkpoint. Pour chaque budget explicite (zéro, puis valeurs strictement croissantes), elle reconstruit Z₁ depuis Z₀ avec les dernières mains exploitables de Train et mesure sa NLL et son accuracy sur les mêmes décisions Validation. Le score Z₀ est calculé une seule fois ; à zéro main les rapports numériques doivent être exactement identiques. Toute couverture différente, tout historique insuffisant ou tout fichier de sortie existant est une erreur.

```bash
cargo run --release -- --benchmark-personalization blueprint-v13.json data/parquet hand-split-v2.json 0,1,10,50,100 personalization-benchmark.json
```

Le rapport `lechiffre.behavioural.personalization-benchmark.v1` contient la référence Z₀ (`reference`), les scores Z₁ par budget (`reports`), les compteurs de phases, les identifiants et empreintes de la campagne. Aucun score de Z₂ n'est produit. Le benchmark complet `--benchmark-behavioural` exige toujours un entraînement Momentary terminé. Le contrôle ne constitue ni un replay en ligne ni une preuve de chronologie réelle.

### Validation, Test et score probabiliste Z₂

```bash
# Rapport JSON créé sans remplacement du fichier existant :
cargo run --release -- --evaluate-behavioural model-v13.json data/parquet hand-split-v2.json validation validation-report-v4.json

# Test final, une seule fois le checkpoint sélectionné :
cargo run --release -- --evaluate-behavioural selected-v13.json data/parquet hand-split-v2.json test test-report-v3.json

# Sélection du meilleur checkpoint selon la NLL *marginale* du prior Z₂ :
cargo run --release -- --select-best-behavioural data/parquet hand-split-v2.json selected-v13.json model-a.json,model-b.json
```

L'évaluation calcule `z0_predictive_nll`, `z1_predictive_nll` et `z2_prior_marginal_nll` sur les mêmes décisions. Pour ce dernier score, 64 tirages indépendants de la loi prior de Z₂ passent par G ; l'intégration Monte Carlo est réalisée par log-mean-exp stable. Les tirages viennent d'un flux déterministe propre à l'évaluation et ne modifient jamais la reprise d'entraînement. Le score `z2_posterior_reconstruction_nll` reste **une reconstruction après observation**, jamais une prédiction prospective ni un critère de sélection. Les métriques action, sizing conditionnel aux mises/relances et timing sont séparées avec leurs dénominateurs exacts dans le JSON `lechiffre.behavioural.validation.v4`. Le timing utilise la densité normale en `log1p(ms)` (pas une masse discrète en millisecondes arrondies). La décomposition marginale utilise la règle de chaîne : NLL(action), NLL(sizing | action) et NLL(timing | action, sizing). La moyenne jointe égale la moyenne action + la fréquence de mises/relances × la moyenne sizing conditionnelle + la moyenne timing.

Le benchmark d'historique compare exactement les mêmes décisions Validation pour tous les budgets explicites (zéro, puis valeurs strictement croissantes). Chaque Z₁ est construit depuis Z₀ avec les dernières mains exploitables Train, puis figé. Aucun sujet n'est écarté pour satisfaire un budget trop grand. Les trois accuracies d'action utilisent l'argmax, pour Z₂ après moyenne des cinq probabilités d'action sur les 64 tirages du prior ; les mêmes tirages sont réutilisés entre budgets. NLL et accuracy mesurent les prédictions et non une vérité terrain de l'espace latent. Ce benchmark mesure l'effet de la quantité d'historique, pas un replay en ligne ni une généralisation à des joueurs inconnus.

```bash
cargo run --release -- --benchmark-behavioural model-v13.json data/parquet hand-split-v2.json 0,1,10,50,100 history-benchmark.json
```

Le format `lechiffre.behavioural.history-benchmark.v1` contient les rapports, identifiants et empreintes de la campagne. La sélection existante par NLL Z₂ seule ne qualifie pas le modèle aux trois niveaux : vérifier séparément la préservation des références avant Test.

La commande `--evaluate-unseen-behavioural` a été supprimée : elle ne garantissait pas la séparation des joueurs reliés par des mains communes. Le protocole courant mesure des nouvelles mains de joueurs présents dans Train ; un benchmark **réellement** indépendant par joueur exige une définition distincte de partitions par groupes disjoints. Aucun résultat de ce type n'est revendiqué par le test actuel.

### Exports sizing (CLI, hors suite de tests)

Les campagnes sur données réelles sont des commandes explicites, jamais des tests Rust ignorés dépendant de variables d'environnement ou de fichiers préexistants sur l'hôte. Les tests utilisent uniquement des fixtures autonomes. Le service Docker `behavioural` reçoit les chemins de données et de sortie par des montages explicites fournis à l'exécution.

```text
--export-sizing-reference-train <checkpoint.json> <parquet-dir> <manifest.json> <new-output.jsonl>
--export-sizing-diagnostic <blueprint.json> <personalized.json> <parquet-dir> <manifest.json> <positive-history> <new-output.jsonl>
```

Le premier export utilise le checkpoint pour vérifier les empreintes et sélectionner ses sujets, sans inférence ni adaptation. Il écrit un en-tête de provenance, les mises Train avec leur grille légale exacte, puis un pied de fichier de comptage. Le second exporte sur Validation les prédictions Z0 et Z1 au budget explicite, pour deux checkpoints compatibles Blueprint et Personalized avant Momentary. Les modèles restent figés et l'adaptation Z1 n'utilise que Train. Aucun accès à des décisions Test pour l'évaluation, aucun réentraînement, aucun chemin local imposé, aucune écriture de checkpoint. Les sorties JSONL sont publiées uniquement après réussite complète et ne remplacent jamais un fichier existant.

### Diagnostic expérimental de Z₁

`--diagnose-personalization <checkpoint.json> <parquet-dir> <manifest.json> <history> <iterations> <learning-rate> <new-report.json>` compare Z₀, l'adaptation en ligne inchangée, l'ajustement direct de Z sur le même support Train (NLL jointe ou action seule), puis l'ajustement action seule sur tout Train (diagnostic hors budget opérationnel). Les ajustements directs utilisent Adam plein lot dans les unités de l'écart type initial, sans régularisation, avec moyenne par main (puis par décision à l’intérieur de chaque main), depuis Z₀, avec budget explicite et sans sélection sur Validation. Ils ne constituent pas un oracle global ni une garantie de convergence. Le rapport contient les pertes et normes de gradient à chaque itération, les dérivées séparées par main et le déplacement effectif en ligne, les changements d'argmax et la matrice de confusion. Validation n'est utilisée que pour mesurer les profils déjà ajustés. Aucun modèle partagé ni checkpoint n'est modifié. Tous les chemins sont explicites ; la sortie ne remplace jamais un fichier existant.

### Sauvegarde et reprise

Le format unique est `lechiffre.hierarchical.checkpoint.v13-cubic-bb-nll`. Les anciens formats V11/V12/V12.1 sont refusés sans conversion. V13 repart de l’initialisation V11 avec Adam, mais la NLL sizing remplace le CRPS dans l’objectif de toutes les phases. Les anciennes configurations `personalization_history_hands` sont refusées ; `personalization_epochs` et `personalization_extra_epochs` restent des entiers obligatoires.

V13 conserve la grille de V11 (introduite en V10) (shared-BB), les trajectoires de Personalization, l'adaptation Z1, les têtes action/timing et OpenBLAS. Les classes ordinaires sont les dixièmes de BB, préflop et postflop. Un montant exact en chips est associé à `k = floor((20*chips + BB_chips)/(2*BB_chips))`, arrondi au dixième le plus proche, demi-intervalles vers le haut. La classe est autorisée si et seulement si elle contient au moins un montant légal non-all-in. L'all-in reste un atome distinct, même s'il partage une classe BB. Pour exécuter une classe, choisir le montant légal non-all-in le plus proche de k/10 BB (égalité vers le montant inférieur). Aucune classe vide n'est tirée. Le masque peut changer si la granularité légale change ; à masque identique, mêmes caractéristiques normalisées et mêmes paramètres, l'objectif sizing et ses gradients ne dépendent pas de l'échelle monétaire.

Pour un état G de largeur H >= 2 et une action Bet/Raise, une couche dense produit le logit all-in et K = 3H coefficients a_i. Pour les bins ordinaires occupés, x = log1p(k/10), u = (x - x_min)/(x_max - x_min). Les bornes sont les premier et dernier bins ordinaires, non l’atome all-in. Pour un bin unique, u = 0 par définition. E(u) = somme_i a_i B_i(u), où B_i est la base cubique ouverte uniforme (extrémités répétées quatre fois, K-3 intervalles égaux sur [0,1]). Les nœuds ne dépendent que du domaine légal, pas des paramètres appris. Aucun facteur scalaire additionnel. Initialisation Xavier uniforme, biais nuls, dimensions et tirages identiques à V10 : 193 sorties pour G64.

Le softmax est exact sur les seuls bins légaux. La récursion locale de Cox-de Boor calcule au plus quatre poids par bin ; la rétropropagation accumule B^T fois les résidus dans les K coefficients. Forward O(N), backward O(N+K), mémoire O(N+K), sans matrice N × K. La couche dense et sa rétropropagation utilisent les chemins OpenBLAS existants. Les tirages suivent la CDF des bins. La NLL sizing est une masse par bin BB, non comparable directement aux NLL par chip V1-V9. En V13, l’entraînement utilise uniquement la NLL jointe : la contribution sizing est la NLL de l’atome all-in ou du bin BB observé (Bernoulli all-in puis softmax conditionnel ordinaire). Aucun terme auxiliaire ni poids supplémentaire. La NLL sizing reste utilisée pour l’adaptation Z₁, les évaluations et la sélection par NLL marginale. Le CRPS exact de la distribution des représentants exécutables en BB, all-in inclus, divisé par le pot pré-action en BB, reste mesuré en diagnostic Validation sans contribuer au gradient. Le timing reste conditionné sur le montant exact observé/exécuté. Le diagnostic Validation exporte le MAP et la médiane exécutables, les bins BB et le CRPS en fraction du pot sur la distribution des représentants exécutables. L'ancien patch expérimental V10 à huit logistiques n'est pas compatible.

```bash
cargo run --release -- --resume-behavioural model-v13.json data/parquet hand-split-v2.json resumed-v13.json configs/hierarchical-resume.example.json
```

La configuration de reprise est stricte. Les phases ne peuvent pas être rejouées dans le mauvais ordre. Les changements de dataset, de sujets, d'épisode Support/Query ou de manifeste sont rejetés. Le checkpoint `lechiffre.ag.checkpoint` est **incompatible et explicitement refusé**.

## Mirror à couplage conservatif de l'action (V14)

Le mode `--train-z0-conservative-action-mirror` utilise un checkpoint original V14 `gain_protected_v2` (zéro époque Momentary et zéro pas Adam A), la population Train de la campagne et sa chronologie vérifiée. Le Blueprint, G de référence et son Adam sont immuables. Z₁ = Z₀, historique nul. Le prior de l'expérience est `N(Z₀, sigma² I)` avec sigma explicite, indépendant de l'Analyzer. A et son Adam sont initialisés de façon déterministe.

Pour un contexte, `r = G_action(C,Z₀)`, `d(z) = (G_action(C,z) - G_action(C,2Z₀-z))/2` et `m(z) = max_legal |d_a(z)|/r_a`. Le générateur expérimental emploie la loi d'action `r + exp(theta) d(z)/(1 + exp(theta) m(z))`. Le scalaire theta est entraînable, initialisé à zéro. Le masque légal reste exact, les probabilités légales strictement positives. Les lois de sizing et de timing conditionnelles à l'action sont celles de la référence G(C,Z₀). La perturbation d est impaire et de masse totale nulle ; m est paire. La loi conditionnelle au centre et la loi marginale sous tout prior symétrique autour de Z₀ sont donc la loi jointe de référence, aux erreurs numériques près.

Sur chaque décision Train, le latent est tiré du prior, les actions légales sont énumérées et les réponses conditionnelles sont tirées de la loi de référence. L'objectif commun est l'espérance de la NLL du latent sous le posterior gaussien d'A, par dimension. Les gradients d'A sont pondérés par les probabilités d'action ; le gradient du gain est la dérivée de ces probabilités multipliée par les NLL correspondantes. Les deux Adam sont mis à jour à partir du même snapshot, une fois par batch de contextes. Le gain est le seul paramètre entraînable du générateur expérimental ; les directions de spécialisation proviennent de G de référence. Aucun objectif supplémentaire de reconstruction ou d'information mutuelle ne s'ajoute à la NLL latente.

La Validation mesure l'information action, le gain bayésien entre deux actions indépendantes conditionnellement au même latent et contexte, la conservation de la mixture antithétique aux deux budgets, la calibration latente du posterior, sa NLL comparée au prior et à Bayes, la géométrie de son agrégat conditionnel (huit réponses indépendantes par action légale, pondérées par les probabilités de référence), la reconstruction des actions humaines et les scores marginaux de référence. La prédiction d'une seconde action est une expérience synthétique, pas une mesure de transfert temporel humain. La conservation marginale ne permet pas d'identifier les véritables états latents humains ; l'expérience ne spécialise ni le sizing ni le timing conditionnels.

```bash
docker compose run --rm -T behavioural --train-z0-conservative-action-mirror /host/original.json /host/parquet /host/manifest.json /host/chronology.json 0.15 1 0.01 512 32 /host/conservative-action-1.json
```

Le résultat `lechiffre.behavioural.conservative-action-mirror-experiment.v1` contient les empreintes de la campagne source, les rapports d'époque et de Validation, les paramètres d'A, les états Adam et le gain. C'est un artefact expérimental autonome associé au checkpoint original, distinct d'un checkpoint hiérarchique exécutable. L'artefact n'est pas chargé par le moteur courant. `--resume-z0-conservative-action-mirror` restaure A, les deux Adam, le gain logarithmique, le sigma, les learning rates, le flux aléatoire et l'historique des époques ; le checkpoint original, les empreintes des données et la chronologie doivent correspondre. Le nombre d'époques demandé est additionnel. `--diagnose-z0-conservative-action-mirror` effectue la même Validation sans mise à jour ni consommation du flux d'entraînement et publie un rapport distinct, sans état d'entraînement. Les fichiers de sortie sont publiés sans écrasement.

La saturation compare la loi à gain fini à sa limite analytique `r+d/m` pour `m>0`, ou `r` lorsque la direction impaire est identiquement nulle. Les deux lois sont évaluées sur les mêmes paires antithétiques, aux deux budgets de particules. La limite peut contenir des probabilités légales nulles ; elle est exclusivement diagnostique. Le rapport contient l'information action, le gain de prédiction bayésien d'une seconde action et les distances TV de la limite, ainsi que les marges restantes par rapport au gain courant. Ce plafond concerne uniquement la famille de couplage et les directions de référence fixées, pas toutes les décompositions possibles.

Le diagnostic `--diagnose-z0-conservative-joint-capacity` mesure en lecture seule la capacité d'un couplage joint antithétique préservant les probabilités d'action de l'artefact fourni pour chaque latent. Pour chaque action légale, les cellules sont tous les bins de sizing exécutables et l'atome all-in, croisés avec le timing inférieur ou égal à la médiane arrondie de référence, le timing supérieur représentable et l'événement d'erreur de dépassement de `u32`. Les actions sans choix de sizing ont un seul bin. Les masses conditionnelles des cellules sont calculées pour le centre et les deux profils réfléchis avec les têtes de Gain Géo. Le contraste signé `(r_plus-r_minus)/(r0+r_plus+r_minus)` est centré sous la référence sur les cellules valides, normalisé par son amplitude maximale absolue et multiplié par la plus petite des deux masses d'action. La masse des cellules d'erreur n'est pas spécialisée. La perturbation jointe est ajoutée au premier profil et soustraite au second. Les marginales d'action par profil et la moyenne antithétique de chaque cellule de la loi de référence sont ainsi conservées. La limite peut avoir des cellules de probabilité nulle ; elle est exclusivement diagnostique et ne sert pas à l’exécution. Le rapport `lechiffre.behavioural.conservative-joint-capacity.v1` mesure l'information des cellules, sa décomposition par préfixe action/sizing/timing, la borne antithétique de `ln(2)` nats, la masse de l'événement d'erreur et les écarts numériques de conservation aux deux budgets de particules. Les informations sont estimées sur les latents antithétiques mais les masses de la partition sont calculées analytiquement. Cette partition ne mesure pas toute l'information accessible dans le timing. Le rapport ne contient pas d'état d'entraînement.

```bash
docker compose run --rm -T behavioural --diagnose-z0-conservative-joint-capacity /host/original.json /host/parquet /host/manifest.json /host/chronology.json /host/conservative-action-2.json 128 128 /host/joint-capacity.json
```

```bash
docker compose run --rm -T behavioural --diagnose-z0-conservative-action-mirror /host/original.json /host/parquet /host/manifest.json /host/chronology.json /host/conservative-action-1.json 512 32 /host/conservative-action-diagnostic.json
docker compose run --rm -T behavioural --resume-z0-conservative-action-mirror /host/original.json /host/parquet /host/manifest.json /host/chronology.json /host/conservative-action-1.json 1 512 32 /host/conservative-action-2.json
```

## Mirror à couplage joint conservatif (V2.16)

Le mode `--train-z0-conservative-joint-mirror` prend le checkpoint original Gain Géo et un artefact Mirror action exact comme parent immuable. Le Blueprint, le prior `N(Z₀, sigma² I)`, Z₁ = Z₀, les paramètres de Gain Géo et le gain action du parent restent figés. Les poids d'A, son Adam et le flux d'entraînement sont initialisés depuis l'artefact parent. Le gain joint positif `g = exp(theta)` possède son propre Adam. Les probabilités d'action du parent sont conservées pour chaque latent.

La loi exécutable utilise les mêmes cellules que le diagnostic de capacité. Pour chaque action, le contraste de la loi conditionnelle jointe des profils réfléchis est centré sous la référence. Si `m` est son amplitude maximale absolue après centrage, la fraction de saturation est `g*m/(1+g*m)` ; elle multiplie la direction normalisée et la plus petite des masses d'action réfléchies. Pour un contraste nul, la perturbation est nulle par définition. La limite infinie est réservée au diagnostic. La moyenne des deux lois réfléchies restitue la référence cellule par cellule ; le centre est inchangé. Le tirage énumère la grille légale, sélectionne une cellule selon sa masse et inverse la CDF du timing de référence restreint à la cellule, sur les millisecondes entières. L'événement de dépassement conserve sa masse et entraîne une erreur s'il est tiré. Les erreurs de légalité ou de probabilité interrompent l'opération.

Le scoring exécutable emploie la masse du bin de sizing avec all-in séparé, puis la masse entière du timing en ms arrondies à l'intérieur de la cellule. Une mise humaine est projetée au représentant de son bin légal pour évaluer la loi de timing ; l'Analyzer lit l'ObservedAction humaine originale. Les scores humains projetés de référence, du parent et du posterior joint utilisent cette même mesure. La NLL historique du timing en densité log1p(ms) est présentée séparément (`human_z0_canonical`) et n'est pas comparée numériquement à ces NLL projetées.

Le trainer énumère les actions légales, tire une réponse jointe conditionnelle pour chaque action et minimise l'espérance de la NLL du latent sous le posterior d'A, par dimension. La dérivée du gain joint est estimée par la dérivée de la log-masse de la cellule tirée, pondérée par la probabilité d'action et la NLL latente centrée par la NLL du prior. Les deux Adam utilisent le même snapshot de batch. Aucun terme spécifique aux composantes n'est ajouté. La validation emploie des paires antithétiques, mesure la conservation et l'information des cellules aux deux budgets, la calibration latente et l'agrégat du posterior. Pour une observation synthétique, la prédiction de la seconde observation conditionnellement au même latent est intégrée sur les cellules. Le timing conditionnel intra-cellule est identique pour tout latent, donc son terme s'annule dans le gain de NLL prédictive. Le posterior bayésien est intégré avec les particules antithétiques ; la référence est analytique. Le gain prédictif synthétique n'est pas une validation de transfert temporel humain.

Le diagnostic en lecture seule `--diagnose-z0-conservative-joint-mirror` inclut `representation_oracle`. Sous la loi antithétique, avec `u=(Z₂-Z₀)/sigma`, le second moment conditionnel de u est exactement I ; la moyenne conditionnelle m est intégrée par une quadrature antithétique à poids égaux dont le second moment est I. Les colonnes des offsets gaussiens standardisés sont orthogonalisées et normalisées avant toute évaluation des vraisemblances de G sur ces nœuds. Chaque budget utilise sa propre quadrature avec un préfixe commun de tirages bruts ; les nœuds transformés ne sont pas imbriqués. Cette intégration converge vers les moments gaussiens du prior lorsque le budget croît ; à budget fini elle n'est pas un échantillonnage gaussien iid. L'information de la quadrature est rapportée séparément de l'information bayésienne estimée sur les particules gaussiennes ordinaires. Les projections gaussiennes optimales pour la KL directe depuis Bayes ont cette même moyenne et les covariances `I-mm^T` et `diag(1-m_i²)`, dans les coordonnées standardisées. Les scores optimaux estimés sur les cellules pondérées par leur masse de référence sont des estimations plug-in, non des bornes numériques garanties. Les NLL latentes hors échantillon utilisent le même latent synthétique indépendant et la même première observation que le diagnostic d'A et de Bayes. La prédiction d'une deuxième réponse utilise des tirages gaussiens indépendants des particules de moments et communs aux deux projections, avec des préfixes imbriqués de tirages prédictifs indépendants. Les rapports de vraisemblance des cellules sont calculés avant le produit par la masse conditionnelle de référence ; les moments et la NLL prédictive des projections utilisent ces rapports, sans matérialiser une masse prédictive sous-représentable avant son logarithme. La géométrie des projections est intégrée sur les cellules de référence (événement d'erreur inclus), sans recentrage ; celle d'A reste estimée par les réponses conditionnelles indépendantes. Les matrices non définies positives sont refusées. Ce diagnostic ne modifie aucun poids, gain ni état Adam.

Le checkpoint `lechiffre.behavioural.conservative-joint-mirror-experiment.v1` lie strictement le parent action, le checkpoint original, les empreintes des données et la chronologie. Il contient le nouvel état d'A, son Adam, le gain joint et son Adam, le flux d'entraînement et l'historique des époques jointes. Le gain action appartient au parent. La reprise requiert les deux artefacts exacts et un nombre d'époques additionnelles positif. Le diagnostic utilise les mêmes entrées sans mise à jour ni état d'entraînement publié. Les sorties sont nouvelles et atomiques. Le format est expérimental, distinct du checkpoint hiérarchique exécutable du moteur courant.

```bash
docker compose run --rm -T behavioural --train-z0-conservative-joint-mirror /host/original.json /host/parquet /host/manifest.json /host/chronology.json /host/conservative-action-2.json 10 0.01 1 128 128 /host/conservative-joint-1.json
docker compose run --rm -T behavioural --resume-z0-conservative-joint-mirror /host/original.json /host/parquet /host/manifest.json /host/chronology.json /host/conservative-action-2.json /host/conservative-joint-1.json 1 128 128 /host/conservative-joint-2.json
docker compose run --rm -T behavioural --diagnose-z0-conservative-joint-mirror /host/original.json /host/parquet /host/manifest.json /host/chronology.json /host/conservative-action-2.json /host/conservative-joint-1.json 128 128 /host/conservative-joint-1-report.json
```

### Entraînement d’A sur un couplage joint figé

Le mode `--resume-z0-conservative-joint-analyzer` prend un artefact Mirror joint entraîné ou un artefact Analyzer joint et un nombre positif d’époques additionnelles. Le checkpoint original Gain Géo, le parent action exact, les données, le manifeste et la chronologie sont contrôlés par les mêmes contrats que le Mirror joint. Z₀, Z₁ = Z₀, le prior isotrope, G et les deux gains restent figés. Le gain joint et son état Adam (moment premier, moment second et compteur) ne sont pas mis à jour. A conserve ses poids, son Adam et le flux d’entraînement du checkpoint fourni. Le batch énumère les actions légales et tire une réponse jointe conditionnelle avec la loi exécutable figée ; le seul objectif est la NLL du latent par dimension, pondérée par les masses d’action. La Validation utilise le diagnostic joint ordinaire, sans oracle de représentation pendant l’entraînement.

L’artefact `lechiffre.behavioural.conservative-joint-analyzer-experiment.v1` contient l’historique joint immuable `train_epochs`, l’historique d’A seul `analyzer_epochs`, l’empreinte de l’artefact joint d’origine `fixed_joint_parent_fingerprint` et l’état figé du gain joint `fixed_joint_gain_state`. Les compteurs des deux Adam sont contrôlés séparément : le compteur d’A augmente à chaque batch, le compteur joint reste celui du parent. Les époques d’A seul sont numérotées à partir de 1. Le mode de reprise joint n’accepte pas cet artefact ; le mode Analyzer seul peut le reprendre. `--diagnose-z0-conservative-joint-mirror` accepte les formats Mirror joint, Analyzer joint et moments joints, sans modifier l’état d’entraînement. Les artefacts et rapports sont distincts du checkpoint hiérarchique exécutable.

```bash
docker compose run --rm -T behavioural --resume-z0-conservative-joint-analyzer /host/original.json /host/parquet /host/manifest.json /host/chronology.json /host/conservative-action-2.json /host/conservative-joint-2.json 1 512 32 /host/conservative-joint-analyzer-1.json
docker compose run --rm -T behavioural --diagnose-z0-conservative-joint-mirror /host/original.json /host/parquet /host/manifest.json /host/chronology.json /host/conservative-action-2.json /host/conservative-joint-analyzer-1.json 512 32 /host/conservative-joint-analyzer-1-report.json
```

### Entraînement conditionnel par moments bayésiens

Le mode `--resume-z0-conservative-joint-moments` reprend un checkpoint Mirror joint ou un checkpoint de moments joints. G, les deux gains, leurs états d’optimiseur, Z₀, Z₁ = Z₀ et le prior restent figés ; les poids, Adam et le flux aléatoire d’A proviennent du checkpoint fourni. Le mode énumère les actions de la loi marginale de référence sur chaque contexte Train et tire une réponse conditionnelle par action. Il estime la moyenne standardisée du posterior de chaque cellule tirée par une quadrature antithétique à second moment contrôlé, avec réévaluation de G sur tous les nœuds. Pour chaque dimension, la moyenne absolue est `z0_i + sigma*m_i` et la variance est `sigma²*(1-m_i²)`. La seule perte est la NLL gaussienne latente par dimension intégrée conditionnellement, pondérée par les masses d’action de référence. Une variance invalide, une divergence de support ou un second moment de quadrature invalide entraîne un arrêt explicite.

Le budget Train est distinct du budget Validation. Chaque 128e contexte Train, le demi-budget partage le préfixe des nœuds gaussiens bruts et possède sa propre orthogonalisation. `moment_supervision` indique l’information mutuelle des deux budgets sur ces contextes, l’écart RMS des moyennes conditionnelles et des variances, la norme conditionnelle maximale et l’erreur maximale du second moment de quadrature. Les cibles sont des approximations numériques du posterior ; la précision de la quadrature doit être mesurée. La NLL prior Train est l’entropie analytique du prior gaussien, et la NLL posterior Train est l’espérance sous les moments estimés. La Validation utilise la même loi jointe et les mêmes graines que le Mirror joint ordinaire, sans oracle pendant l’entraînement.

L’artefact `lechiffre.behavioural.conservative-joint-moments-experiment.v1` contient les champs du format Analyzer joint et le budget immuable `moment_training_particles`. Les historiques `train_epochs` et `analyzer_epochs` sont séparés ; les époques d’A déclarent `supervision` et `moment_supervision`. Les modes de reprise joint, Analyzer sur latent tiré et moments joints ne mélangent pas leurs historiques. Le diagnostic joint accepte cet artefact.

```bash
docker compose run --rm -T behavioural --resume-z0-conservative-joint-moments /host/original.json /host/parquet /host/manifest.json /host/chronology.json /host/conservative-action-2.json /host/conservative-joint-2.json 1 256 512 32 /host/conservative-joint-moments-1.json
```

## Persistance des baselines Z₁

Chaque `PlayerBaselineState` possède le vecteur, l'incertitude, la précision diagonale, les compteurs de mains/décisions, la dernière main exploitée et une frontière globale **exclusive** `processed_before_hand_index`. Ces informations sont stockées à part du modèle global dans le format `lechiffre.player_baseline.v1`.

```bash
# Première construction (depuis Z₀, avant la main d'index 800)
cargo run --release -- --create-player-baseline model-v13.json data/parquet 42 800 player42-v1.json

# Mise à jour uniquement sur les mains nouvelles d'index < 1000
cargo run --release -- --advance-player-baseline model-v13.json data/parquet 42 1000 player42-v1.json player42-v2.json
```

Les profils sont liés au **model_id exact** et au `subject_id` pseudonyme. Toute discordance est bloquante. Le nouvel état est écrit atomiquement dans un fichier inédit : ni l'entrée, ni le modèle, ni les poids A/G ne sont modifiés. Une erreur de légalité ou de décodage annule l'intégralité de la mise à jour. Le dernier index déjà couvert interdit de rejouer les mêmes mains. Un autre modèle global nécessite une personnalisation distincte ; les coordonnées Z₁ ne sont pas interchangeables entre versions.

Z₂ n'est pas un profil permanent. Il se calcule lors de l'observation d'une décision ou lorsqu'un prior est demandé avant celle-ci. Son archivage n'est pas nécessaire à la persistance de Z₁.

## Contrôles d'intégration

```bash
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-targets --all-features
cargo test --locked --doc --all-features
```

Un résultat CI positif prouve seulement que les contrôles automatisés du dépôt réussissent. Une validation sur des mains réelles retenues pour test doit encore démontrer la valeur prédictive de Z₁/Z₂, les diagnostics de collapse et la calibration du modèle.

### Coût de calcul de l'adaptation

L'adaptation de Z₁ conserve la NLL jointe et la rétropropagation d’entrée, sans allouer ni calculer les produits extérieurs des gradients de paramètres. Les batches Blueprint/Personalization utilisent leur snapshot G immuable directement, puis vérifient encore l'identité du modèle avant Adam. Le buffer de gradients par décision est réutilisé pour la somme candidate ; une erreur n'altère pas l'accumulateur précédent. G utilise OpenBLAS LP64 de Debian (dépendance de compilation et d'exécution obligatoire) : DGEMV pour les couches denses et la propagation des dérivées, DGER pour les gradients individuels, et DGEMM pour les sommes de produits extérieurs des batches Blueprint/Personalization. Les lignes de X et D sont accumulées par décision, puis la matrice DᵀX est calculée avant Adam. Les poids persistés restent f32, leurs conversions f64 sont mises en cache et rafraîchies après Adam. Les calculs restent f64, mais l'ordre des sommes et les arrondis peuvent différer. Les images fixent OPENBLAS_NUM_THREADS=1. Le réseau A conserve son implémentation actuelle.
