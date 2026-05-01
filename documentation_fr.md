## Table des matières

1. [Prétraitement d'image pour l'OCR](#1-pretraitement-dimage-pour-locr)
   - 1.1 [Redimensionnement : agrandissement bicubique et réduction par interpolation d'aire](#11-redimensionnement--agrandissement-bicubique-et-reduction-par-interpolation-daire)
   - 1.2 [Débruitage par moyennes non locales](#12-debruitage-par-moyennes-non-locales)
   - 1.3 [Seuillage global d'Otsu](#13-seuillage-global-dotsu)
   - 1.4 [Seuillage adaptatif gaussien](#14-seuillage-adaptatif-gaussien)
   - 1.5 [Correction de polarité](#15-correction-de-polarite)
   - 1.6 [Morphologie mathématique](#16-morphologie-mathematique)
2. [Analyse des composantes connexes pour la segmentation des caractères](#2-analyse-des-composantes-connexes-pour-la-segmentation-des-caracteres)
3. [OCR par appariement de gabarits](#3-ocr-par-appariement-de-gabarits)
   - 3.1 [Vue d'ensemble du pipeline complet](#31-vue-densemble-du-pipeline-complet)
   - 3.2 [Génération et normalisation des gabarits](#32-generation-et-normalisation-des-gabarits)
   - 3.3 [Similarité cosinus comme métrique de reconnaissance](#33-similarite-cosinus-comme-metrique-de-reconnaissance)
   - 3.4 [Regroupement des lignes par proximité verticale](#34-regroupement-des-lignes-par-proximite-verticale)
   - 3.5 [Espacement des mots à partir de l'écart inter-caractères](#35-espacement-des-mots-a-partir-de-lecart-inter-caracteres)
4. [OCR pour afficheurs à sept segments](#4-ocr-pour-afficheurs-a-sept-segments)
   - 4.1 [Disposition des segments et encodage](#41-disposition-des-segments-et-encodage)
   - 4.2 [Localisation des chiffres par projection en colonnes](#42-localisation-des-chiffres-par-projection-en-colonnes)
   - 4.3 [Activation des segments par rapport d'aire](#43-activation-des-segments-par-rapport-daire)
   - 4.4 [Décodage par plus proche voisin en distance de Hamming](#44-decodage-par-plus-proche-voisin-en-distance-de-hamming)
5. [OCR avec Tesseract](#5-ocr-avec-tesseract)
   - 5.1 [Contexte historique : des heuristiques aux LSTM](#51-contexte-historique--des-heuristiques-aux-lstm)
   - 5.2 [Le pipeline LSTM de Tesseract 4/5](#52-le-pipeline-lstm-de-tesseract-45)
   - 5.3 [Modes de segmentation de page (PSM)](#53-modes-de-segmentation-de-page-psm)
   - 5.4 [Prise en charge multilingue](#54-prise-en-charge-multilingue)
6. [EasyOCR : détection CRAFT et reconnaissance CRNN](#6-easyocr--detection-craft-et-reconnaissance-crnn)
   - 6.1 [Détection de régions de texte par CRAFT](#61-detection-de-regions-de-texte-par-craft)
   - 6.2 [Reconnaissance séquentielle par CRNN](#62-reconnaissance-sequentielle-par-crnn)
   - 6.3 [Classification temporelle connexionniste (CTC)](#63-classification-temporelle-connexionniste-ctc)

---

## 1. Prétraitement d'image pour l'OCR

Les images brutes de documents peuvent subir de nombreuses dégradations : illumination non uniforme, bruit de capteur, flou, faible contraste et fonds variables. Un pipeline de prétraitement robuste est donc essentiel pour maximiser le signal disponible pour tout moteur de reconnaissance en aval, qu'il soit classique ou fondé sur l'apprentissage. Le pipeline appliqué ici comprend un redimensionnement optionnel, un débruitage, une binarisation et un raffinement morphologique.

### 1.1 Redimensionnement : agrandissement bicubique et réduction par interpolation d'aire

De nombreux échecs de l'OCR sur des images de faible résolution apparaissent lorsque l'épaisseur des traits des caractères devient inférieure au nombre minimal de pixels nécessaire à une reconnaissance fiable. Agrandir l'image d'un facteur $s > 1$ avant la reconnaissance constitue une solution simple mais efficace.

**L'agrandissement** est réalisé par **interpolation bicubique**, qui estime la valeur d'un nouveau pixel à la position sous-pixelique $(x, y)$ comme une somme pondérée de la grille $4 \times 4$ des voisins les plus proches dans l'image originale :

$$
f(x, y) = \sum_{i=-1}^{2} \sum_{j=-1}^{2} f(x_0 + i,\, y_0 + j)\; W_c(x - x_0 - i)\; W_c(y - y_0 - j)
$$

où $(x_0, y_0) = (\lfloor x \rfloor, \lfloor y \rfloor)$ est la partie entière de la position et $W_c$ est le **noyau de convolution cubique** :

$$
W_c(t) = \begin{cases}
(a+2)|t|^3 - (a+3)|t|^2 + 1 & |t| \leq 1 \\
a|t|^3 - 5a|t|^2 + 8a|t| - 4a & 1 < |t| < 2 \\
0 & \text{sinon}
\end{cases}
$$

avec $a = -0.5$ (choix standard en traitement d'image, Keys 1981). L'interpolation bicubique assure une continuité $C^1$ (dérivée première continue aux frontières des pixels), produisant des résultats plus lisses que l'interpolation bilinéaire ($C^0$) tout en restant moins coûteuse que des splines d'ordre supérieur. Dans le contexte de l'OCR, cette reconstruction plus douce réduit les artefacts de sonnerie autour des traits fins qui perturberaient l'étape de binarisation.

**La réduction** ($s < 1$) est réalisée par **interpolation d'aire** (équivalente à un filtrage par boîte), qui calcule la valeur de chaque pixel de sortie comme la moyenne de tous les pixels d'entrée compris dans la zone source correspondante. C'est la méthode optimale d'anti-crénelage pour la réduction : elle supprime le contenu haute fréquence au-dessus de la nouvelle fréquence de Nyquist, évitant ainsi les artefacts de Moiré et l'aliasing sur les contours des traits. L'interpolation bicubique, en revanche, introduit des oscillations lors d'une réduction. La réduction est utile pour les numérisations à très haute résolution où la reconnaissance est lente et où la résolution excédentaire n'apporte aucune information supplémentaire au moteur OCR.

### 1.2 Débruitage par moyennes non locales

Le bruit de capteur, les artefacts de compression JPEG et le bruit de numérisation peuvent être modélisés comme un **bruit blanc gaussien additif (AWGN)** :

$$
g[m, n] = f[m, n] + \eta[m, n], \quad \eta[m, n] \sim \mathcal{N}(0, \sigma^2)
$$

Le filtre des **moyennes non locales** (Non-Local Means, NLM ; Buades et al., 2005) restaure l'image propre en exploitant l'auto-similarité des images naturelles. La valeur restaurée au pixel $\mathbf{p}$ est une moyenne pondérée de tous les pixels $\mathbf{q}$ dans une fenêtre de recherche $\Omega$ :

$$
\hat{f}[\mathbf{p}] = \frac{1}{Z(\mathbf{p})} \sum_{\mathbf{q} \in \Omega} w(\mathbf{p}, \mathbf{q})\; g[\mathbf{q}]
$$

où $Z(\mathbf{p}) = \sum_{\mathbf{q}} w(\mathbf{p}, \mathbf{q})$ est la constante de normalisation, et le poids décroît exponentiellement avec la distance $\ell_2$ au carré entre les patchs locaux $P(\mathbf{p})$ et $P(\mathbf{q})$ de taille $p \times p$ :

$$
w(\mathbf{p}, \mathbf{q}) = \exp\!\left(-\frac{\|P(\mathbf{p}) - P(\mathbf{q})\|_{2}^2}{h^2}\right)
$$

Le paramètre $h$ contrôle la force du filtrage : un $h$ grand produit un lissage fort, un $h$ petit préserve davantage les détails. Ici, $p = 7$ (fenêtre de gabarit), fenêtre de recherche $= 21 \times 21$ et $h = 10$.

Le NLM préserve les contours et les traits de texte bien mieux qu'un filtrage gaussien ou médian, car les poids reposent sur la similarité de patchs plutôt que sur la seule proximité spatiale : un patch situé sur le même trait de texte ailleurs dans l'image reçoit un poids élevé quel que soit son éloignement, ce qui permet au filtre de moyenner des voisinages cohérents et de supprimer les pixels de bruit isolés.

### 1.3 Seuillage global d'Otsu

La **binarisation** convertit l'image en niveaux de gris $g[m,n] \in [0, 255]$ en une image binaire $b[m,n] \in \{0, 255\}$ en comparant chaque pixel à un seuil global $T$ :

$$
b[m, n] = \begin{cases} 255 & g[m,n] \geq T \\ 0 & g[m,n] < T \end{cases}
$$

La **méthode d'Otsu** (Otsu, 1979) détermine le seuil $T^*$ qui **maximise la variance inter-classe** entre la population de pixels de premier plan (texte) et celle d'arrière-plan :

$$
T^* = \arg\max_{T \in \{0,\ldots,255\}} \;\sigma_B^2(T)
$$

où :

$$
\sigma_B^2(T) = \omega_0(T)\,\omega_1(T)\,\left[\mu_0(T) - \mu_1(T)\right]^2
$$

Ici, $\omega_0(T) = \sum_{k=0}^{T} p(k)$ et $\omega_1(T) = \sum_{k=T+1}^{255} p(k)$ sont les poids cumulatifs de l'histogramme (probabilités de classe) en dessous et au-dessus de $T$, $p(k) = N_k / (WH)$ est l'histogramme normalisé, et $\mu_0(T) = \frac{1}{\omega_0} \sum_{k=0}^{T} k\, p(k)$, $\mu_1(T) = \frac{1}{\omega_1} \sum_{k=T+1}^{255} k\, p(k)$ sont les moyennes de classe. Maximiser $\sigma_B^2$ est équivalent à minimiser la **variance intra-classe** totale $\sigma_W^2 = \omega_0 \sigma_0^2 + \omega_1 \sigma_1^2$.

**Calcul efficace.** Plutôt que de réévaluer $\sigma_B^2$ depuis le début pour chaque $T$ candidat, toutes les quantités $\omega_0, \omega_1, \mu_0, \mu_1$ sont mises à jour de façon incrémentale lorsque $T$ balaie de 0 à 255, de sorte que l'optimisation complète s'exécute en $O(256)$ en utilisant uniquement l'histogramme — pas l'image elle-même.

La méthode d'Otsu suppose implicitement que l'histogramme est **bimodal** — un mode pour l'arrière-plan, un pour le texte. Elle fonctionne bien sur des documents uniformément éclairés et fortement contrastés, mais se dégrade sur les images à illumination non uniforme.

### 1.4 Seuillage adaptatif gaussien

Pour les documents avec **illumination non uniforme** ou contraste variable spatialement, un seuil global échoue car la valeur optimale varie dans l'image. Le **seuillage adaptatif** répond à ce problème en calculant un seuil local $T[m,n]$ pour chaque pixel :

$$
b[m, n] = \begin{cases} 255 & g[m,n] \geq T[m,n] - C \\ 0 & g[m,n] < T[m,n] - C \end{cases}
$$

Dans le **seuillage adaptatif gaussien**, le seuil local $T[m,n]$ est la **moyenne locale pondérée gaussienne** des intensités dans un voisinage $B \times B$ centré en $(m, n)$ :

$$
T[m, n] = \sum_{(i,j) \in \mathcal{N}_B} g[m+i,\, n+j]\; G_\sigma(i, j), \quad G_\sigma(i,j) = \frac{e^{-\frac{i^2+j^2}{2\sigma^2}}}{\sum_{(i,j)} e^{-\frac{i^2+j^2}{2\sigma^2}}}
$$

où $G_\sigma$ est un noyau gaussien 2D normalisé (la normalisation assure que les poids somment à 1, de sorte que $T[m,n]$ est bien une moyenne pondérée). L'écart-type $\sigma$ est choisi pour que la gaussienne couvre la majeure partie de la fenêtre $B \times B$.

La constante $C$ (ici $C = 11$) est soustraite à la moyenne locale avant comparaison, ce qui décale la frontière de décision vers le bas pour réduire les faux positifs sur les fonds variant lentement. La taille de bloc $B = 31$ (réduite automatiquement à 15 pour les petites images) doit être impaire pour définir un pixel central.

L'avantage principal par rapport à Otsu est la localité : le seuil s'adapte aux gradients d'illumination, aux zones d'ombre et à la courbure du papier. Si $B$ est trop petit, le bruit domine l'estimation locale ; si $B$ est trop grand, la méthode se rapproche d'un seuillage global.

### 1.5 Correction de polarité

Les moteurs OCR tels que Tesseract sont conçus pour travailler sur du **texte noir sur fond blanc** (pixels de texte $= 0$, arrière-plan $= 255$). La morphologie mathématique, en revanche, définit conventionnellement le premier plan comme la structure lumineuse (valeur 255) ; les opérateurs morphologiques d'OpenCV suivent cette convention : l'érosion rétrécit les régions lumineuses, la dilatation les agrandit. Après seuillage, la polarité de l'image binaire $bw$ est donc vérifiée et corrigée automatiquement afin que texte $= 0$ et arrière-plan $= 255$, conformément à la convention de Tesseract. Les opérations morphologiques de la section 1.6 sont ensuite appliquées à la couche de premier plan inversée $fg = 255 - bw$ (texte $= 255$), conformément à la définition standard.

La vérification échantillonne la **valeur moyenne des pixels de bordure** (les quatre bords de l'image). Pour un document à fond blanc, la bordure correspond presque entièrement à l'arrière-plan et sa moyenne doit être proche de 255. Si la moyenne est inférieure à 127, l'image a une polarité inversée (texte blanc sur fond noir) et elle est inversée par :

$$
b[m, n] \leftarrow 255 - b[m, n]
$$

Cette heuristique est robuste pour la plupart des images de documents, où la région de bord contient rarement une densité importante de texte.

### 1.6 Morphologie mathématique

La **morphologie mathématique** fournit un ensemble d'opérateurs non linéaires qui modifient la forme et la connectivité des régions binaires à partir d'un **élément structurant** $K$ — un petit masque binaire qui définit la forme du voisinage. Ici $K$ est un carré $2 \times 2$ de uns. Toutes les opérations agissent sur la couche de premier plan $fg = 255 - bw$ (pixels de texte à la valeur 255, arrière-plan à 0), conformément à la convention morphologique standard où les structures lumineuses constituent l'objet d'intérêt.

**L'érosion** conserve un pixel de premier plan uniquement si $K$, centré en ce pixel, est entièrement recouvert par d'autres pixels de premier plan :

$$
(b \ominus K)[m,n] = \min_{(i,j) \in K} b[m+i,\, n+j]
$$

Pour les images binaires, c'est un ET logique sur le voisinage $K$. L'érosion rétrécit toutes les régions de premier plan : les traits épais deviennent plus fins, et les petits blobs isolés plus petits que $K$ disparaissent. Appliquée au texte, elle amincit les traits et peut séparer des caractères connectés de façon indésirable.

**La dilatation** attribue la valeur de premier plan à un pixel si $K$ centré en ce pixel recouvre au moins un pixel de premier plan :

$$
(b \oplus K)[m,n] = \max_{(i,j) \in K} b[m+i,\, n+j]
$$

Pour les images binaires, c'est un OU logique sur le voisinage $K$. La dilatation étend toutes les régions de premier plan et comble les petits trous. Appliquée au texte, elle épaissit les traits et peut refermer de petites ruptures causées par le bruit ou des pertes d'encre.

**L'ouverture** ($b \ominus K \oplus K$, érosion puis dilatation avec le même $K$) supprime les petites structures de premier plan dont la taille est inférieure à $K$, tout en préservant approximativement la forme et la taille des structures plus grandes. L'ouverture est **idempotente** et **anti-extensive** : le résultat est toujours inclus dans l'image d'entrée.

**La fermeture** ($b \oplus K \ominus K$, dilatation puis érosion) comble les petits trous et les fines ruptures dans les régions de premier plan, ce qui est utile pour reconnecter des traits interrompus dans des documents dégradés. La fermeture est **idempotente** et **extensive** : le résultat contient toujours l'image d'entrée.

Le choix de l'opération doit être guidé par la nature de la dégradation : ouverture pour les images avec bruit impulsionnel ou particules d'encre isolées ; fermeture pour les images avec pertes d'encre ou caractères délavés ; dilatation ou érosion pour ajuster l'épaisseur des traits avant de les transmettre à un moteur de reconnaissance.

---

## 2. Analyse des composantes connexes pour la segmentation des caractères

Avant la reconnaissance, les caractères individuels doivent être **isolés** comme régions d'image séparées. L'approche standard en OCR classique est l'**analyse des composantes connexes** (Connected Component Analysis, CCA), qui partitionne l'ensemble des pixels de premier plan en groupes maximaux de pixels mutuellement connectés.

Deux pixels de premier plan sont **8-connexes** s'ils peuvent être reliés par une chaîne de déplacements vers des pixels immédiatement adjacents, l'adjacence incluant à la fois les voisins partageant une arête et ceux ne partageant qu'un coin :

$$
\mathcal{N}_8(m,n) = \{(m+i, n+j) \;:\; i, j \in \{-1,0,1\},\; (i,j) \neq (0,0)\}
$$

Chaque pixel dispose ainsi de jusqu'à 8 voisins. La 8-connexité est préférée à la 4-connexité pour le texte car les traits diagonaux (dans `A`, `V`, `X`) forment des chemins connexes uniquement sous la 8-connexité.

**Algorithme.** La CCA est calculée en deux passes sur l'image binaire à l'aide d'une structure union-find (ensemble disjonctif) :
- **Passe 1 (étiquetage).** Parcourir l'image de haut en bas et de gauche à droite. Attribuer une étiquette provisoire à chaque pixel de premier plan en fonction de ses voisins déjà visités, en fusionnant les équivalences dans la structure union-find.
- **Passe 2 (résolution).** Remplacer chaque étiquette provisoire par la racine canonique de sa classe d'équivalence, produisant la carte d'étiquettes finale.

La sortie est, pour chaque composante connexe $c$ : une étiquette entière unique, sa **boîte englobante** $(x_c, y_c, w_c, h_c)$ (coin supérieur gauche, largeur, hauteur) et son **aire** $A_c$ (nombre de pixels de premier plan). La complexité est $O(WH \cdot \alpha(WH))$ où $\alpha$ est la fonction inverse d'Ackermann — effectivement $O(WH)$.

**Filtrage.** Les critères suivants permettent de ne conserver que les composantes correspondant à des caractères :

- $A_c \geq A_\text{min}$ : supprime les taches de bruit (par défaut $A_\text{min} = 35$ pixels).
- $w_c \geq 3$ et $h_c \geq 5$ : supprime les composantes dégénérées trop petites pour représenter un trait de caractère.
- $A_c \leq 0.5 \cdot W \cdot H$ : supprime les blobs occupant presque toute l'image.
- $w_c \leq 0.95 \cdot W$ et $h_c \leq 0.95 \cdot H$ : supprime les composantes couvrant presque toute l'image.

Après filtrage, les boîtes englobantes restantes sont des régions candidates de caractères, transmises à l'étape de reconnaissance.

---

## 3. OCR par appariement de gabarits

L'appariement de gabarits est une approche de reconnaissance **non paramétrique** et sans apprentissage. Chaque image candidate de caractère extraite par la CCA est comparée à une bibliothèque d'images de référence synthétiques rendues à partir de polices connues, et la correspondance la plus proche détermine le caractère reconnu.

### 3.1 Vue d'ensemble du pipeline complet

Il est important de comprendre la séquence complète des opérations avant d'entrer dans les détails de chaque étape :

1. **Prétraitement** (section 1) : l'image d'entrée est redimensionnée, débruitée, binarisée, corrigée en polarité et raffinée morphologiquement, produisant une image binaire de premier plan propre $fg$.
2. **CCA et filtrage** (section 2) : $fg$ est analysée pour extraire un ensemble de boîtes englobantes $\{(x_c, y_c, w_c, h_c)\}$, une par caractère candidat.
3. **Construction de la bibliothèque de gabarits** (section 3.2) : une bibliothèque de vecteurs de référence normalisés $\{\hat{\mathbf{v}}_c\}$ est construite une fois (et mise en cache) à partir de caractères rendus de façon programmatique.
4. **Reconnaissance par caractère** (section 3.3) : pour chaque boîte englobante, le crop de premier plan correspondant est extrait, normalisé selon la même forme canonique que les gabarits, puis comparé à la bibliothèque par similarité cosinus.
5. **Reconstruction spatiale** (sections 3.4–3.5) : les caractères reconnus sont regroupés en lignes par proximité verticale, puis les espaces entre mots sont inférés à partir des écarts inter-caractères, reconstruisant la mise en page textuelle complète.

### 3.2 Génération et normalisation des gabarits

**Génération des gabarits.** Les gabarits sont générés de façon programmatique à l'aide de cinq polices raster OpenCV (SIMPLEX, PLAIN, DUPLEX, COMPLEX, TRIPLEX) avec deux épaisseurs de trait (1 et 2 pixels), produisant **10 versions rendues par caractère**. Chaque caractère est dessiné sur un canevas $96 \times 96$, centré horizontalement et verticalement.

L'utilisation de plusieurs styles de police augmente la robustesse : un caractère d'entrée sans empattement peut correspondre à un gabarit SIMPLEX, tandis qu'un caractère plus gras peut correspondre à TRIPLEX. Comme les gabarits et les crops d'entrée seront normalisés selon la même forme canonique (décrite ci-dessous), les différences de police n'affectent que la forme globale, pas l'échelle ni le rapport d'aspect.

**Procédure de normalisation.** La même procédure en quatre étapes est appliquée à la fois à chaque gabarit rendu et à chaque crop de caractère d'entrée, avant toute comparaison :

1. **Crop serré.** Trouver la boîte englobante de tous les pixels de premier plan et supprimer les marges blanches. Formellement, soit $\mathcal{F} = \{(m,n) : fg[m,n] > 0\}$ ; le crop serré est $fg[y_\min:y_\max+1,\, x_\min:x_\max+1]$.

2. **Mise au carré.** Soient $h, w$ la hauteur et la largeur du crop serré. Le centrer dans un canevas carré de côté $s = \max(h, w)$, complété de zéros. Cette étape découple le rapport d'aspect de l'échelle : un caractère haut et étroit comme `I` et un caractère large comme `W` remplissent tous deux leurs carrés respectifs de façon proportionnelle.

3. **Redimensionnement en $64 \times 64$.** Rééchantillonner le carré en $64 \times 64$ pixels par **interpolation d'aire** (INTER_AREA). L'interpolation d'aire calcule la valeur du pixel de sortie comme la moyenne de tous les pixels d'entrée compris dans la zone correspondante de l'image source, ce qui constitue le filtre anti-crénelage optimal pour le sous-échantillonnage — elle évite la disparition des traits fins et les artefacts de Moiré.

4. **Re-binarisation.** Appliquer un seuil nul (tout pixel non nul devient 255) pour supprimer les valeurs de gris intermédiaires introduites par le rééchantillonnage. Cela restaure une image binaire propre.

Après normalisation, chaque caractère — qu'il provienne de la bibliothèque de gabarits ou de l'entrée — est représenté par une image binaire $64 \times 64$.

### 3.3 Similarité cosinus comme métrique de reconnaissance

**Vectorisation.** Chaque image binaire normalisée $64 \times 64$ est aplatie ligne par ligne en un vecteur $\mathbf{v} \in \{0, 255\}^{4096}$, puis **normalisé en norme $\ell_2$** :

$$
\hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|_2}, \quad \|\hat{\mathbf{v}}\|_2 = 1
$$

Géométriquement, $\hat{\mathbf{v}}$ est un point sur la sphère unité dans $\mathbb{R}^{4096}$.

**Reconnaissance.** Le caractère reconnu est celui dont le vecteur de gabarit forme le plus petit angle avec le vecteur d'entrée, c'est-à-dire maximise le produit scalaire (cosinus) :

$$
\hat{c} = \arg\max_{c} \;\hat{\mathbf{v}}_\text{input} \cdot \hat{\mathbf{v}}_c = \cos\theta_{c}
$$

Pour deux vecteurs unitaires, $\hat{\mathbf{v}}_\text{input} \cdot \hat{\mathbf{v}}_c = \cos\theta \in [-1, 1]$, où $\theta$ est l'angle entre eux. Le produit scalaire vaut explicitement :

$$
\hat{\mathbf{v}}_\text{input} \cdot \hat{\mathbf{v}}_c = \frac{\sum_{k} v_k^{(\text{input})} \cdot v_k^{(c)}}{\|\mathbf{v}^{(\text{input})}\|_2 \cdot \|\mathbf{v}^{(c)}\|_2}
$$

Le numérateur compte les **pixels co-actifs** — les positions où l'entrée et le gabarit ont tous deux un pixel de premier plan — normalisé par la moyenne géométrique des nombres totaux de pixels de premier plan. Un score de 1 signifie un recouvrement pixel par pixel parfait ; un score de 0 signifie que les deux formes ne partagent aucune position de pixel de premier plan.

**Pourquoi la similarité cosinus plutôt que la distance euclidienne ?** La distance euclidienne $\|\mathbf{v}^{(\text{input})} - \mathbf{v}^{(c)}\|_2$ dépend du nombre total de pixels de premier plan dans chaque image : un `A` à trait fin et un `A` gras peuvent être éloignés dans l'espace euclidien même s'ils ont la même forme. La similarité cosinus est insensible à ce **facteur de densité**, car la normalisation $\ell_2$ le supprime. Deux images de même forme mais d'épaisseurs de trait différentes sont orientées de façon identique dans l'espace des caractéristiques, donc leur similarité cosinus est élevée.

Cette mesure est algébriquement équivalente à la **corrélation croisée normalisée** de deux images binaires évaluée au décalage spatial nul (c'est-à-dire globalement, sans recherche spatiale).

### 3.4 Regroupement des lignes par proximité verticale

Les caractères d'une même ligne de texte partagent approximativement la même position verticale. Les boîtes englobantes issues de la CCA sont regroupées en lignes de texte à l'aide d'un **algorithme glouton de proximité** :

1. Calculer la **hauteur médiane des caractères** $\bar{h} = \text{median}\{h_c\}$ sur toutes les boîtes englobantes conservées, comme référence robuste à l'échelle. La médiane est utilisée plutôt que la moyenne pour éviter la distorsion par quelques composantes très hautes (crochets, par exemple) ou très courtes (ponctuation).

2. Trier toutes les boîtes englobantes par centroïde vertical $c_y^{(k)} = y_k + h_k / 2$ dans l'ordre croissant.

3. Maintenir une liste de lignes ouvertes, chacune caractérisée par son **centroïde moyen courant** $\bar{c}_y^\text{ligne}$. Pour chaque boîte (dans l'ordre trié) :
   - Calculer $\bar{c}_y^\text{ligne}$ pour chaque ligne existante comme la moyenne des centroïdes verticaux de toutes les boîtes déjà affectées à cette ligne.
   - Si $|c_y^{(k)} - \bar{c}_y^\text{ligne}| \leq 0.7\bar{h}$ pour une ligne existante, affecter la boîte à cette ligne et mettre à jour son centroïde moyen courant.
   - Sinon, ouvrir une nouvelle ligne contenant uniquement cette boîte.

4. Dans chaque ligne, trier les boîtes de gauche à droite par $x_k$.

5. Trier les lignes de haut en bas par la coordonnée $y$ moyenne de leurs boîtes.

Le seuil $0.7\bar{h}$ est une heuristique normalisée par l'échelle qui tolère les désalignements verticaux modérés (jambages descendants, indices, légère inclinaison) tout en séparant correctement des lignes espacées d'environ une hauteur de caractère.

### 3.5 Espacement des mots à partir de l'écart inter-caractères

Dans chaque ligne, les caractères consécutifs sont séparés par un écart. Pour décider si un écart représente un espacement inter-glyphes normal ou une frontière de mot, l'écart est comparé à la **largeur médiane des caractères** $\bar{w}$ dans la ligne :

$$
\text{gap}_k = x_{k+1} - (x_k + w_k)
$$

où $x_k + w_k$ est le bord droit du caractère $k$ et $x_{k+1}$ est le bord gauche du caractère $k+1$. Si $\text{gap}_k > 1.3\,\bar{w}$, un espace est inséré entre les deux glyphes reconnus. Le seuil 1.3 est une heuristique normalisée par l'échelle : l'espacement inter-glyphes typique dans les polices proportionnelles est de 0 à 0,3 largeur de caractère, tandis que l'espacement inter-mots est typiquement de 0,5 à 1,5 largeur de caractère selon la justification.

---

## 4. OCR pour afficheurs à sept segments

Les afficheurs à sept segments, présents dans les horloges numériques, les multimètres et les panneaux industriels, constituent un problème OCR fortement contraint : l'alphabet est exactement l'ensemble des dix chiffres $\{0, \ldots, 9\}$, et chaque chiffre est encodé par l'état d'activation de **sept segments à positions fixes**. Ce prior structurel permet un décodeur très fiable ne nécessitant aucune donnée d'apprentissage.

### 4.1 Disposition des segments et encodage

Un afficheur à sept segments standard a la géométrie suivante, représentée sur un canevas normalisé $100 \times 200$ (largeur × hauteur) :

```
    ┌──────────── seg 0 (haut) ───────────┐
    │  x : 20–80,  y : 0–22              │
    └────────────────────────────────────┘
┌── seg 5 ──┐                  ┌── seg 1 ──┐
│ sup gauche│                  │ sup droite│
│x : 0–25   │                  │x : 75–100 │
│y : 20–95  │                  │y : 20–95  │
└───────────┘                  └───────────┘
    ┌──────────── seg 6 (milieu) ─────────┐
    │  x : 20–80,  y : 88–112            │
    └────────────────────────────────────┘
┌── seg 4 ──┐                  ┌── seg 2 ──┐
│ inf gauche│                  │ inf droite│
│x : 0–25   │                  │x : 75–100 │
│y : 105–180│                  │y : 105–180│
└───────────┘                  └───────────┘
    ┌──────────── seg 3 (bas) ────────────┐
    │  x : 20–80,  y : 178–200           │
    └────────────────────────────────────┘
```

L'**encodage canonique** de chaque chiffre sous forme de tuple binaire $(s_0, s_1, s_2, s_3, s_4, s_5, s_6)$ est :

| Chiffre | $s_0$ | $s_1$ | $s_2$ | $s_3$ | $s_4$ | $s_5$ | $s_6$ | Description visuelle |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| 0 | 1 | 1 | 1 | 1 | 1 | 1 | 0 | Tous sauf le milieu |
| 1 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | Colonne droite uniquement |
| 2 | 1 | 1 | 0 | 1 | 1 | 0 | 1 | Haut, sup droite, milieu, inf gauche, bas |
| 3 | 1 | 1 | 1 | 1 | 0 | 0 | 1 | Tous sauf la colonne gauche |
| 4 | 0 | 1 | 1 | 0 | 0 | 1 | 1 | Sup droite, sup gauche, milieu, inf droite |
| 5 | 1 | 0 | 1 | 1 | 0 | 1 | 1 | Haut, sup gauche, milieu, inf droite, bas |
| 6 | 1 | 0 | 1 | 1 | 1 | 1 | 1 | Tous sauf sup droite |
| 7 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | Haut et colonne droite |
| 8 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | Tous les segments |
| 9 | 1 | 1 | 1 | 1 | 0 | 1 | 1 | Tous sauf inf gauche |

Cette table de correspondance est le cœur du décodeur : elle associe chaque motif binaire valide à son chiffre.

### 4.2 Localisation des chiffres par projection en colonnes

Les régions de chiffres individuels sont identifiées par **profil de projection en colonnes** — une technique classique d'analyse de mise en page de documents. Pour une image binaire de premier plan $b[m,n]$ de hauteur $H$ et de largeur $W$, la projection en colonnes somme le nombre de pixels de premier plan de chaque colonne :

$$
P[n] = \sum_{m=0}^{H-1} \mathbf{1}[b[m, n] > 0], \quad n = 0, \ldots, W-1
$$

Une colonne $n$ est déclarée **active** (contenant de l'encre) si $P[n]$ dépasse un seuil adaptatif :

$$
\tau = \max(2,\; 0.02 \cdot H)
$$

qui dépend de la hauteur de l'image pour rester significatif à différentes résolutions (une colonne où seulement 2 % des lignes contiennent de l'encre est considérée active).

**Détection et fusion des séquences.** Parcourir $P$ de gauche à droite pour identifier les séquences maximales contiguës de colonnes actives. Fusionner ensuite toute paire de séquences séparées par un écart $\leq \Delta_\text{max} = \max(2,\; 0.003 \cdot W)$ pixels. Cette fusion est nécessaire car certains chiffres (par exemple `1`, `4`) présentent des ruptures verticales internes dans leur projection en colonnes.

**Étendue verticale.** Pour chaque séquence conservée $[x_1, x_2]$, extraire la bande $b[:, x_1:x_2+1]$ et trouver les première et dernière lignes contenant au moins un pixel de premier plan :

$$
y_\text{haut} = \min\{m : \exists\, n \in [x_1, x_2],\; b[m,n] > 0\}, \quad
y_\text{bas} = \max\{m : \exists\, n \in [x_1, x_2],\; b[m,n] > 0\}
$$

La ROI du chiffre est alors $b[y_\text{haut}:y_\text{bas}+1,\; x_1:x_2+1]$. Les ROIs de largeur $< 5$ ou de hauteur $< 10$ pixels sont rejetées comme artefacts.

### 4.3 Activation des segments par rapport d'aire

Chaque ROI de chiffre est **normalisée en $100 \times 200$ pixels** (largeur × hauteur) par interpolation au plus proche voisin, ce qui préserve la netteté des bords binaires sans introduire de valeurs de gris d'anti-crénelage.

Pour chacune des sept boîtes de segments définies à la section 4.1, le **rapport d'activation** $r_i$ mesure la proportion de pixels de premier plan dans la sous-région correspondante de la ROI normalisée :

$$
r_i = \frac{\#\{(m,n) \in \text{seg}_i : b[m,n] > 0\}}{|\text{seg}_i|}
$$

où $|\text{seg}_i| = (x_\text{max} - x_\text{min}) \times (y_\text{max} - y_\text{min})$ est l'aire totale de la boîte de segment. Un segment est déclaré **actif** ($s_i = 1$) si $r_i \geq \tau_\text{seg}$, sinon inactif ($s_i = 0$) :

$$
s_i = \mathbf{1}[r_i \geq \tau_\text{seg}]
$$

Le seuil $\tau_\text{seg}$ (par défaut 0.20) est ajustable par l'utilisateur. Une valeur de 0.20 signifie que la boîte de segment doit être remplie d'au moins 20 % de pixels de premier plan pour être considérée active, ce qui est robuste face au bruit mineur ou à l'effacement de l'encre. Les sept décisions produisent le tuple binaire observé $\mathbf{s} = (s_0, s_1, \ldots, s_6) \in \{0,1\}^7$.

### 4.4 Décodage par plus proche voisin en distance de Hamming

**Recherche exacte.** Si le tuple observé $\mathbf{s}$ correspond à l'un des dix encodages canoniques de la table (section 4.1), le chiffre correspondant est retourné immédiatement.

**Décodage approximatif.** Lorsque le bruit, une occlusion partielle ou des artefacts de binarisation causent l'erreur d'un ou quelques segments, $\mathbf{s}$ peut ne pas apparaître dans la table. Dans ce cas, le système utilise le **décodage par plus proche voisin dans l'espace de Hamming** : trouver le chiffre canonique dont l'encodage diffère de $\mathbf{s}$ sur le moins de positions de bits :

$$
\hat{d} = \arg\min_{d \in \{0,\ldots,9\}} \;d_H(\mathbf{s},\, \mathbf{s}^{(d)}), \quad d_H(\mathbf{s},\, \mathbf{s}^{(d)}) = \sum_{i=0}^{6} \mathbf{1}\left[s_i \neq s_i^{(d)}\right]
$$

**Seuil de confiance.** Si la distance de Hamming minimale dépasse 2, le chiffre est retourné sous la forme `?`. Le seuil $d_H > 2$ est une heuristique pratique et non la conséquence d'une garantie de code correcteur d'erreurs. En effet, les dix codes à sept segments canoniques ne forment **pas** un code de distance minimale 2 : plusieurs paires de chiffres ne diffèrent que d'une seule position de segment (par exemple, 1 et 7 ne diffèrent que par le segment supérieur $s_0$ ; 0 et 8 ne diffèrent que par le segment central $s_6$ ; 3 et 9 ne diffèrent que par $s_4$). Une erreur sur un seul segment peut donc produire un motif qui correspond exactement à un autre chiffre valide, ce qui la rend indétectable. Le seuil est en revanche motivé empiriquement : le bruit réel et les artefacts de binarisation font rarement basculer plus de deux décisions de segments simultanément, de sorte qu'exiger $d_H \leq 2$ pour accepter un résultat permet de couvrir la grande majorité des lectures récupérables tout en rejetant les motifs trop corrompus pour être décodés de façon fiable.

---

## 5. OCR avec Tesseract

Tesseract est l'un des moteurs OCR open source les plus anciens et les plus utilisés, développé à l'origine chez Hewlett-Packard dans les années 1980 et maintenu aujourd'hui par Google. Depuis la version 4, son cœur de reconnaissance a été entièrement reconstruit autour d'un réseau **Long Short-Term Memory (LSTM)** profond.

### 5.1 Contexte historique : des heuristiques aux LSTM

Le Tesseract original (versions 1 à 3) utilisait un pipeline classique en plusieurs étapes : seuillage adaptatif, ajustement de ligne de base, segmentation des mots et classifieur de caractères fondé sur des caractéristiques conçues manuellement (contours, moments). Bien qu'efficace sur du texte typographié propre, cette approche était fragile sur les documents manuscrits, déformés ou de faible résolution.

Tesseract 4 a remplacé le classifieur de caractères par un **LSTM séquence-à-séquence** qui traite des lignes entières plutôt que des caractères isolés, améliorant nettement la robustesse aux espacements irréguliers, aux écritures connectées et aux entrées dégradées.

### 5.2 Le pipeline LSTM de Tesseract 4/5

Le pipeline de reconnaissance suit les étapes suivantes :

**Analyse de mise en page.** L'image d'entrée est segmentée en régions (colonnes, blocs, paragraphes, lignes) à l'aide d'un algorithme d'analyse de page fondé sur les composantes connexes. Le résultat est une séquence de lignes de texte dans l'ordre de lecture.

**Normalisation des lignes.** Chaque image de ligne est normalisée à une hauteur fixe (typiquement 48 pixels) en préservant le rapport d'aspect. La détection de la ligne de base aligne tous les caractères sur une référence commune, supprimant les variations verticales dues aux jambages.

**Reconnaissance par LSTM.** L'image de ligne normalisée est traitée colonne par colonne par un LSTM bidirectionnel. À chaque pas de temps $t$, le LSTM reçoit une tranche verticale de l'image et produit une distribution de probabilité sur le vocabulaire de caractères plus un symbole blanc spécial. Formellement :

$$
\mathbf{h}_t = \text{LSTM}(\mathbf{x}_t,\, \mathbf{h}_{t-1})
$$

$$
P(c \mid t) = \text{softmax}(W\,\mathbf{h}_t + \mathbf{b})
$$

L'architecture **bidirectionnelle** traite la ligne dans les deux sens, permettant à chaque sortie d'exploiter le contexte précédent et suivant.

**Décodage CTC.** La séquence de distributions softmax par colonne est décodée par la **classification temporelle connexionniste** (CTC), détaillée à la section 6.3, qui fusionne les sorties répétées et supprime les symboles blancs pour produire la séquence finale de caractères.

**Post-traitement par modèle de langue.** Tesseract peut appliquer un modèle de langue en $n$-grammes de caractères et un dictionnaire de mots pour reclasser la sortie CTC et corriger des séquences peu plausibles. C'est à ce niveau qu'intervient la prise en charge multilingue : chaque langue apporte ses propres poids LSTM et sa propre liste de mots.

### 5.3 Modes de segmentation de page (PSM)

Le **mode de segmentation de page** (PSM) contrôle la manière dont Tesseract analyse la disposition spatiale du texte avant de transmettre les lignes au LSTM. Les modes disponibles dans cette application sont :

| PSM | Description |
|:---:|:---|
| 3 | Segmentation de page entièrement automatique, sans OSD (défaut) |
| 4 | Supposer une seule colonne de texte de tailles variables |
| 6 | Supposer un seul bloc uniforme de texte |
| 7 | Traiter l'image comme une seule ligne de texte |
| 8 | Traiter l'image comme un seul mot |
| 11 | Texte épars : trouver autant de texte que possible sans ordre particulier |
| 13 | Ligne brute : traiter l'image comme une seule ligne de texte en contournant certaines heuristiques |

Choisir le bon PSM est crucial. Pour une ligne unique déjà recadrée, les PSM 7 ou 13 évitent une analyse de mise en page inutile. Pour une page complète, les PSM 3 ou 4 permettent une détection correcte des colonnes et des paragraphes.

### 5.4 Prise en charge multilingue

Tesseract stocke ses poids LSTM et son modèle de langue dans des fichiers **traineddata**, un par langue, en suivant la convention ISO 639-2 (par exemple `eng`, `fra`, `deu`). Plusieurs langues peuvent être chargées simultanément en concaténant leurs codes avec `+` (par exemple `eng+fra`), ce qui permet d'utiliser conjointement tous les ensembles de caractères et modèles de langue chargés.

---

## 6. EasyOCR : détection CRAFT et reconnaissance CRNN

EasyOCR (Jaided AI, 2020) est un système OCR moderne de bout en bout qui décompose le problème en deux étapes d'apprentissage profond séquentielles : la **détection de régions de texte** avec CRAFT et la **reconnaissance de texte** avec un CRNN et un décodage CTC.

### 6.1 Détection de régions de texte par CRAFT

**CRAFT** (Character Region Awareness For Text detection, Baek et al., 2019) est un réseau entièrement convolutionnel fondé sur un backbone VGG-16 avec un décodeur de type pyramide de caractéristiques. Plutôt que de prédire directement des boîtes englobantes de mots, CRAFT prédit deux **cartes de score** en chaque pixel :

- **Score de région** $s_r[m,n] \in [0,1]$ : probabilité que le pixel $(m,n)$ soit au centre d'un caractère.
- **Score d'affinité** $s_a[m,n] \in [0,1]$ : probabilité que le pixel $(m,n)$ soit au centre de l'espace entre deux caractères adjacents.

Ces cartes sont générées par régression vers des cartes de chaleur gaussiennes centrées sur les boîtes de caractères de vérité terrain :

$$
G[m, n] = \exp\!\left(-\frac{(m - m_c)^2 + (n - n_c)^2}{2\sigma^2}\right)
$$

L'utilisation de cibles gaussiennes plutôt que de masques binaires durs fournit un signal de supervision lisse et rend les prédictions robustes aux légères erreurs de localisation.

Après inférence, les cartes sont seuillées et post-traitées par analyse des composantes connexes. Les régions de niveau caractère sont reliées en boîtes de mots via la carte d'affinité. Cette représentation à deux niveaux permet à CRAFT de généraliser au **texte de forme arbitraire** — courbé, tourné, déformé par perspective — car les cartes de chaleur sont alignées sur les caractères individuels. EasyOCR expose ces détections comme des **polygones quadrilatères**.

### 6.2 Reconnaissance séquentielle par CRNN

Chaque région de texte détectée est rectifiée en une bande horizontale puis transmise à un **CRNN** (Convolutional Recurrent Neural Network, Shi et al., 2016). L'architecture comprend trois étapes :

**Extracteur de caractéristiques convolutionnel.** Un CNN standard traite l'image de ligne et produit une séquence de vecteurs $\mathbf{f}_1, \mathbf{f}_2, \ldots, \mathbf{f}_T$, où $T$ est proportionnel à la largeur de la ligne. Chaque $\mathbf{f}_t$ résume les caractéristiques visuelles locales à la position horizontale $t$.

**LSTM bidirectionnel.** La séquence est traitée par des couches LSTM bidirectionnelles :

$$
\mathbf{h}_t = [\overrightarrow{\text{LSTM}}(\mathbf{f}_t,\, \overrightarrow{\mathbf{h}}_{t-1});\; \overleftarrow{\text{LSTM}}(\mathbf{f}_t,\, \overleftarrow{\mathbf{h}}_{t+1})]
$$

Le passage avant capture le contexte de gauche à droite, le passage arrière de droite à gauche. Chaque sortie $\mathbf{h}_t$ encode ainsi le contexte bidirectionnel complet.

**Projection linéaire et softmax.** Une couche linéaire projette chaque $\mathbf{h}_t$ vers une distribution sur les $|\Sigma| + 1$ classes (vocabulaire $\Sigma$ plus le symbole blanc $\epsilon$) :

$$
P(c \mid t) = \text{softmax}(W\,\mathbf{h}_t + \mathbf{b}), \quad c \in \Sigma \cup \{\epsilon\}
$$

### 6.3 Classification temporelle connexionniste (CTC)

Le CRNN produit une distribution de probabilité à chacun des $T$ pas de temps, soit une **matrice de probabilités a posteriori** $P \in \mathbb{R}^{T \times (|\Sigma|+1)}$. L'enjeu est de décoder cette matrice en une chaîne de longueur inconnue $L \leq T$, sans connaître l'alignement entre pas de temps et caractères.

La **CTC** (Graves et al., 2006) définit une application plusieurs-vers-un $\mathcal{B}$ des **chemins** $\pi \in (\Sigma \cup \{\epsilon\})^T$ vers les **séquences de labels** $\mathbf{l} \in \Sigma^*$. $\mathcal{B}$ fusionne d'abord les labels consécutifs répétés, puis supprime tous les symboles blancs :

$$
\mathcal{B}(\pi) = \text{suppr\_blancs}\!\left(\text{fusion\_répétitions}(\pi)\right)
$$

Par exemple, $\mathcal{B}(\texttt{a, a, }\epsilon\texttt{, b, }\epsilon\texttt{, b}) = \texttt{ab}$, tandis que $\mathcal{B}(\texttt{a, }\epsilon\texttt{, a, b, b}) = \texttt{aab}$ (le symbole blanc sépare les deux `a`, empêchant leur fusion).

La probabilité d'une séquence de labels $\mathbf{l}$ est la somme sur tous les chemins qui se contractent en $\mathbf{l}$ :

$$
P(\mathbf{l} \mid \mathbf{x}) = \sum_{\pi \in \mathcal{B}^{-1}(\mathbf{l})} \prod_{t=1}^{T} P(\pi_t \mid t)
$$

Cette somme est calculée efficacement pendant l'entraînement par l'**algorithme forward-backward** sur le treillis CTC. En inférence, le **décodeur glouton** choisit le label le plus probable à chaque pas de temps puis applique $\mathcal{B}$ :

$$
\hat{\pi}_t = \arg\max_c P(c \mid t)
$$

La CTC possède trois propriétés clés pour la reconnaissance de texte : elle ne nécessite **aucune pré-segmentation** (l'alignement est appris implicitement) ; elle gère naturellement des **sorties de longueur variable** à partir de séquences de longueur fixe ; et le symbole blanc permet d'exprimer l'**incertitude** sur les frontières de caractères.

---

## Références

- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66.
- Buades, A., Coll, B., & Morel, J.-M. (2005). A non-local algorithm for image denoising. *CVPR*, 2, 60–65.
- Keys, R. G. (1981). Cubic convolution interpolation for digital image processing. *IEEE Transactions on Acoustics, Speech, and Signal Processing*, 29(6), 1153–1160.
- Baek, Y., Lee, B., Han, D., Yun, S., & Lee, H. (2019). Character Region Awareness for Text Detection. *CVPR 2019*.
- Shi, B., Bai, X., & Yao, C. (2016). An End-to-End Trainable Neural Network for Image-based Sequence Recognition. *IEEE TPAMI*, 39(11), 2298–2304.
- Graves, A., Fernández, S., Gomez, F., & Schmidhuber, J. (2006). Connectionist Temporal Classification: Labelling unsegmented sequence data with recurrent neural networks. *ICML 2006*.
- Smith, R. (2007). An Overview of the Tesseract OCR Engine. *ICDAR 2007*.
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
- Serra, J. (1982). *Image Analysis and Mathematical Morphology*. Academic Press.
