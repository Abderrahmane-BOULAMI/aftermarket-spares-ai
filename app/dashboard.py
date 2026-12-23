"""Tableau de bord pour les planificateurs : risque de rupture du mois prochain, qualité des données, prévisions.

streamlit run app/dashboard.py   (après python -m spares)
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

R = Path(__file__).resolve().parents[1] / "results"
st.set_page_config(page_title="Pièces de rechange : risque de rupture", layout="wide")
if not (R / "summary.json").exists():
    st.error("Lancez d'abord : python -m spares")
    st.stop()
S = json.loads((R / "summary.json").read_text())
risk = pd.read_csv(R / "risk_next_month.csv")
NAMES = {"coverage": "couverture du stock", "on_order": "commandes en cours", "on_hand_end": "stock disponible",
         "plan_ratio": "programme de vols", "expected_next": "demande attendue", "trend3_12": "tendance récente",
         "cv12": "irrégularité de la demande", "arriving_next": "livraisons du mois", "lead_time": "délai fournisseur",
         "avg3": "demande des 3 derniers mois", "backorder_end": "reliquats", "aog_share12": "part AOG",
         "months_since_stockout": "dernière rupture", "d_last": "demande du dernier mois", "avg12": "demande sur 12 mois",
         "avg6": "demande sur 6 mois", "zero_share12": "mois sans demande", "family_code": "famille",
         "segment_code": "segment", "on_order_": "commandes"}

st.title("Pièces de rechange train d'atterrissage : où agir le mois prochain ?")
st.caption("Données simulées, aucune donnée client réelle. Modèle entraîné jusqu'à 2024-12, testé sur les 17 mois suivants.")
t1, t2, t3, t4 = st.tabs(["Risque de rupture", "Performance du modèle", "Qualité des données", "Prévision de demande"])

with t1:
    n = st.slider("Nombre d'alertes que l'équipe peut traiter", 5, 60, 20)
    seg = st.multiselect("Segment", sorted(risk.segment.unique()), default=sorted(risk.segment.unique()))
    view = risk[risk.segment.isin(seg)].head(n).copy()
    view["pourquoi"] = view["drivers"].map(lambda s: ", ".join(NAMES.get(x.strip(), x) for x in s.split(",")))
    st.dataframe(view.rename(columns={"part": "référence", "family": "famille", "risk": "risque",
                                      "rule_alert": "alerte de la règle", "available_next": "dispo. mois prochain",
                                      "avg3": "demande moy. 3 mois", "expected_next": "demande attendue",
                                      "lead_time": "délai (mois)"}).drop(columns=["drivers", "segment"]),
                 width="stretch", hide_index=True,
                 column_config={"risque": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
    st.info("Chaque ligne indique les trois éléments qui font monter le risque. Une alerte n'est pas une commande : "
            "elle demande une vérification par le planificateur.")

with t2:
    r = S["risk"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Ruptures sur la période de test", r["stockouts"])
    c2.metric("PR-AUC du modèle", r["pr_auc_model"], f"{r['pr_auc_model'] - r['pr_auc_coverage']:+.2f} vs couverture")
    b = r["budgets"]["50"] if "50" in r["budgets"] else r["budgets"][50]
    c3.metric("Ruptures détectées avec 50 alertes", b["model_caught"], f"{b['model_caught'] - b['coverage_caught']:+d} vs couverture")
    st.image(str(R / "figures" / "fig2_risk_ranking.png"))
    st.write(f"À nombre d'alertes égal à la règle actuelle ({r['rule']['alerts']}), le modèle fait aussi bien que la règle "
             f"({r['model_same_alerts']['stockouts_caught']} contre {r['rule']['stockouts_caught']}). Son apport est de "
             "mettre les vrais risques en tête de liste quand le temps manque.")

with t3:
    q = S["data_quality"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lignes reçues", f"{q['raw_lines']:,}")
    c2.metric("Doublons retirés", q["duplicates_removed"])
    c3.metric("En quarantaine", q["quarantined"])
    c4.metric("Unités retrouvées", f"{q['units_recovered_pct']} %")
    st.image(str(R / "figures" / "fig4_data_quality.png"))
    st.dataframe(pd.read_csv(R / "data_quality_quarantine_sample.csv"), width="stretch", hide_index=True)

with t4:
    st.image(str(R / "figures" / "fig3_forecast.png"))
    st.write("Au niveau d'une référence, la demande mensuelle est surtout aléatoire : la moyenne sur 12 mois corrigée par "
             "le programme de vols des clients fait mieux qu'un modèle de machine learning. On garde donc le plus simple.")
    st.image(str(R / "figures" / "fig1_fleet_demand_stockouts.png"))
