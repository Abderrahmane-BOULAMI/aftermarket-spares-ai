# Guide de prise en main (planificateurs)

## À quoi sert l'outil
Chaque mois, il classe les références de pièces de rechange selon leur risque de rupture le mois suivant.
Il ne passe aucune commande : il dit où regarder en premier.

## Lire la liste
- **risque** : probabilité estimée de ne pas pouvoir servir toute la demande le mois prochain.
- **pourquoi** : les trois éléments qui font monter ce risque (stock disponible, programme de vols, délai fournisseur...).
- **alerte de la règle** : ce que dirait la règle actuelle (stock du mois prochain inférieur à la demande moyenne des 3 derniers mois).

## Que faire d'une alerte
1. Vérifier le stock réel et les livraisons attendues dans l'ERP.
2. Si la cause est le programme de vols (hausse d'activité d'un client), confirmer avec le support client.
3. Accélérer une commande, transférer du stock ou prévenir le client, puis noter la décision.

## Ce que l'outil ne sait pas faire
- Il n'a pas vu de pièce nouvelle sans historique : pour celles-ci, la décision reste humaine.
- Il apprend sur le passé : si le contexte change (nouveau programme, nouveau fournisseur), il faut le réentraîner.
- Les chiffres de ce dépôt viennent de données simulées.

## Mise à jour mensuelle
`python -m spares --s3 <bucket>` recharge les données, refait les contrôles qualité et recalcule la liste.
Les lignes rejetées sont dans `silver/orders_quarantine`, avec la raison : à corriger à la source.
