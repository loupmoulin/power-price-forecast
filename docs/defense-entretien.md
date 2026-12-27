# Defense en entretien, projet prevision day-ahead power FR et DE-LU

A lire, comprendre et savoir refaire seul avant de mettre ce projet
sur GitHub et sur le CV. Projet construit avec assistance IA le
27 decembre 2026, a s'approprier ligne par ligne. En entretien,
dire la verite : projet personnel, donnees publiques, demarre en
mode demo synthetique, vraies donnees ENTSO-E ensuite. Ne jamais
presenter les metriques demo comme des resultats de marche.

## Le probleme en 30 secondes
Un desk power previsionne le prix day-ahead horaire de demain a
partir de fondamentaux connus avant l'enchere : prevision de
charge, prevision eolien et solaire, meteo prevue, et charge
residuelle, charge moins eolien moins solaire. Charge residuelle
basse, prix bas voire negatifs. Charge residuelle haute, le merit
order monte vers les centrales gaz cheres, prix en pointe.

## Questions probables et reponses

Pourquoi le prix de l'electricite peut-il etre negatif ?
L'electricite ne se stocke pas a grande echelle de facon rentable.
En surplus renouvelable, solaire et eolien forts, demande faible,
certains producteurs preferent payer plutot qu'arreter leurs actifs
ou payer des penalites de desequilibre, et les subventions par MWh
produit renforcent l'effet. En modelisation, un brownien
geometrique est inadapte car il impose des prix positifs. Ici le
modele apprend la zone negative via la charge residuelle prevue,
et on mesure precision et rappel de detection des heures negatives.

C'est quoi la charge residuelle et pourquoi elle compte ?
Charge moins production eolienne et solaire prevues. C'est la
demande qui reste a couvrir par le thermique, l'hydraulique, le
nucleaire et les imports. Le prix suit le cout marginal de la
derniere centrale appelee dans le merit order, donc une fonction
convexe croissante de la charge residuelle. Le graphique
residual_load_vs_price le montre.

Comment as-tu evite le leakage ?
Trois regles. Un, features ex-ante uniquement, previsions de
charge, vent, solaire et meteo, jamais le realise. Deux, lags prix
a 24h minimum, les prix de demain sont inconnus avant l'enchere,
ceux d'hier sont connus. Trois, validation walk-forward expanding
window, chaque bloc de test est prevu par un modele entraine
uniquement sur le passe strict. Jamais de k-fold aleatoire, il
melange passe et futur. Meme logique que le challenge QRT x ENS.
Piege meteo : l'archive Open-Meteo classique est de la reanalyse,
proche du realise, donc leakage. On utilise l'API historical
forecast, des previsions archivees.

Pourquoi ridge et gradient boosting, pas un reseau de neurones ?
Baseline d'abord. Naive lag 24 et 168 pour le plancher, ridge
transparent et stable, proche de l'esprit LEAR de la litterature
prevision de prix, puis gradient boosting pour les non-linearites,
seuil prix negatifs et convexite du merit order. Un reseau
demanderait plus de donnees et d'ingenierie pour un gain incertain
a cette echelle, et serait plus dur a defendre.

Pourquoi MAE et pas seulement RMSE ?
La MAE est robuste aux pointes et lisible en EUR/MWh. La RMSE
penalise les grosses erreurs, importantes en pointe. On ajoute
biais, MAE sur heures negatives, precision et rappel prix
negatifs. Etape suivante desk : prevision probabiliste, perte
pinball et calibration des quantiles.

Quelles sont les limites ?
Donnees demo synthetiques tant que le token ENTSO-E n'est pas
branche. Un point meteo par zone, Paris et Berlin, proxy grossier.
Pas d'interconnexions, pas d'indisponibilites de centrales, pas de
prix gaz et carbone, pas de comportement strategique des acteurs.
Prevision ponctuelle seulement. Et battre un naive en MAE ne fait
pas une strategie rentable, aucun PnL revendique.

Que ferait un desk de mieux ?
Previsions meteo et renouvelables proprietaires, donnees
d'indisponibilites en temps reel, flux d'interconnexion, prix des
combustibles et du CO2, modeles par heure, prevision probabiliste,
et surtout une boucle de decision, nomination, hedging, gestion
du desequilibre intraday.

## Ce que tu dois savoir refaire seul
- Expliquer chaque feature et pourquoi elle est ex-ante.
- Reecrire build_features et walk_forward sans regarder.
- Dire pourquoi le lag 1h serait du leakage en day-ahead.
- Lire les metriques demo comme demo, et refaire le tableau sur
  vraies donnees apres token ENTSO-E.
- Corriger le parser A69 par psrType, B16 solaire, B18 et B19
  eolien, avant tout usage serieux.
- Repondre a : ton modele se trompe quand, et pourquoi.

## Phrase LinkedIn, une seule, sans survendre
Je construis un projet public de prevision day-ahead power France
et Allemagne, charge residuelle et prix negatifs, validation
walk-forward sans leakage, donnees ENTSO-E et Open-Meteo.
Lien seulement quand les vraies donnees tournent et que tu sais
defendre chaque choix.
