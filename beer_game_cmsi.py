#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Beer Game — Version CMSI (Solo)
-------------------------------------------------
- Rôle joué : Retailer (détaillant)
- Les autres maillons sont "agrégés" en un fournisseur avec un délai fixe.
- Objectif pédagogique : observer l'effet bullwhip et l'impact d'un meilleur SI (ERP)
  sur les décisions de commande et la satisfaction client.

UTILISATION (local ou Replit) :
1) Lance le script : python beer_game_cmsi.py
2) Choisis le mode d'information : "basic" (sans ERP) ou "erp" (ERP activé)
3) Pour chaque semaine, tape la quantité à commander (Enter = recommandation auto)
4) À la fin, récupère :
   - results_beer_cmsi.csv  : toutes les semaines et KPIs
   - summary_beer_cmsi.txt  : synthèse à copier dans ton rapport

Option : tu peux relancer 2 fois (basic puis erp) et comparer les KPIs.
"""

import csv
import random
from statistics import mean, pstdev
from pathlib import Path
import json
import os



def demand_series(weeks=20, erp=False, seed=42):
    random.seed(seed)
    series = []
    for w in range(1, weeks+1):
        if w <= 4:
            base = 4
            noise = 0
        else:
            base = 8
            noise = random.choice([-2, -1, 0, 1, 2]) if not erp else random.choice([-1, 0, 1])
        d = max(0, base + noise)
        series.append(d)
    return series

def simulate(weeks=20, erp=False, lead_time=2, initial_stock=20,
             holding_cost=0.5, backorder_cost=1.0, alpha=None):
    # alpha = lissage exponentiel pour la prévision (lié à la qualité SI)
    if alpha is None:
        alpha = 0.7 if not erp else 0.3

    dem = demand_series(weeks, erp=erp, seed=123)  # fixe pour reproductibilité
    # --- PATCH MARKETING : ajuste la demande avec prix/promo/pub s'ils existent ---
    try:
        _mfile = Path(__file__).with_name("marketing_params.json")
        _M = json.loads(_mfile.read_text(encoding="utf-8")) if _mfile.exists() else None
    except Exception:
        _M = None

    if _M:
        base_p = float(_M.get("base_price", 10.0))
        e = float(_M.get("elasticity", -1.0))  # élasticité (négative)
        Wp = _M.get("weekly_price", [])  # prix par semaine
        Wu = _M.get("weekly_uplift", [])  # uplift pub par semaine (0..)

        for w in range(min(weeks, len(dem))):  # 0..weeks-1
            price_t = float(Wp[w]) if w < len(Wp) else base_p
            uplift_t = float(Wu[w]) if w < len(Wu) else 0.0
            dem[w] = max(0, int(round(dem[w] * (price_t / base_p) ** e * (1.0 + uplift_t))))

        print(f"[MARKETING] Patch actif: base_p={base_p}, e={e}, "
              f"promo_weeks={sum(int(p != base_p) for p in Wp[:weeks])}, "
              f"uplift={Wu[:weeks]}")

    # --- FIN PATCH MARKETING ---
    on_hand = initial_stock
    backlog = 0
    pipeline = [0]*lead_time   # livraisons à venir
    on_order_hist = []
    orders = []
    shipments = []
    inv_hist = []
    backlog_hist = []
    fill_rate_hist = []
    demand_hist = []
    forecast = dem[0]  # initialisation simple
    safety_stock = 6

    print("\n=== BEER GAME — Version CMSI ===")
    print(f"Mode d'information : {'ERP' if erp else 'BASIC'} | Semaines : {weeks} | Délai fournisseur : {lead_time}")
    print("Rappel : Enter = commande recommandée (politique Order-Up-To).\n")

    for w in range(weeks):
        # Réception des livraisons
        arrived = pipeline.pop(0) if len(pipeline) > 0 else 0
        on_hand += arrived

        d = dem[w]
        demand_hist.append(d)

        # Satisfaire la demande + retard en priorité
        required = backlog + d
        shipped = min(on_hand, required)
        on_hand -= shipped
        backlog = max(0, required - shipped)
        shipments.append(shipped)

        # Prévision MAJ (exponential smoothing)
        forecast = alpha * d + (1-alpha) * forecast
        on_order = sum(pipeline)
        target = int(round(forecast * (lead_time + 1) + safety_stock))
        suggested = max(0, target - (on_hand - backlog) - on_order)

        # Saisie décision
        while True:
            try:
                raw = input(f"Semaine {w+1:02d} | Demande={d} | Stock={on_hand} | Backlog={backlog} | En-cours={on_order} | Suggestion={suggested} -> Ta commande : ")
                if raw.strip() == "":
                    q = suggested
                else:
                    q = max(0, int(raw))
                break
            except Exception:
                print("⚠️  Tape un entier valide (ou Enter pour la suggestion).")
        orders.append(q)

        # Ajout au pipeline (livraison dans lead_time semaines)
        if lead_time > 0:
            pipeline.append(q)

        # KPIs hebdo
        on_order_hist.append(on_order)
        inv_hist.append(on_hand)
        backlog_hist.append(backlog)
        fill = 1.0 if (backlog == 0) else shipped / max(1, required)
        fill_rate_hist.append(fill)

    # KPIs finaux
    total_demand = sum(demand_hist)
    total_shipped = sum(shipments)
    service_level = total_shipped / max(1, total_demand)
    avg_inv = mean(inv_hist)
    avg_backlog = mean(backlog_hist)
    holding_cost_total = holding_cost * sum(inv_hist)
    backlog_cost_total = backorder_cost * sum(backlog_hist)
    total_cost = holding_cost_total + backlog_cost_total
    bullwhip_ratio = (pstdev(orders)**2 / max(1e-6, pstdev(demand_hist)**2)) if weeks > 1 else 0.0

    # Sauvegardes
    mode = "erp" if erp else "basic"
    csv_name = f"results_beer_cmsi_{mode}.csv"
    with open(csv_name, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["week","demand","shipped","order","on_hand","backlog","on_order","fill_rate"])
        for w in range(weeks):
            writer.writerow([w+1, demand_hist[w], shipments[w], orders[w],
                             inv_hist[w], backlog_hist[w], on_order_hist[w], round(fill_rate_hist[w],3)])

    txt_name = f"summary_beer_cmsi_{mode}.txt"
    with open(txt_name, "w", encoding="utf-8") as f:
        f.write("=== Synthèse — Beer Game CMSI ===\n")
        f.write(f"Mode d'information : {'ERP' if erp else 'BASIC'}\n")
        f.write(f"Semaines : {weeks} | Délai : {lead_time}\n\n")
        f.write(f"Service level (fill rate) : {service_level:.2%}\n")
        f.write(f"Stock moyen : {avg_inv:.2f} u\n")
        f.write(f"Retard moyen : {avg_backlog:.2f} u\n")
        f.write(f"Coût total (stock + retard) : {total_cost:.2f}\n")
        f.write(f"Bullwhip ratio (Var(orders)/Var(demand)) : {bullwhip_ratio:.2f}\n")
        f.write("\nConseils CMSI rapides :\n")
        f.write("- Activer un partage de la demande réelle (POS) aux amonts pour réduire le bullwhip.\n")
        f.write("- Utiliser une politique 'order-up-to' avec prévision lissée (ERP -> alpha plus faible).\n")
        f.write("- Réduire le lead time par EDI/VMI et synchronisation fournisseurs.\n")

    print("\n--- FIN DE LA SIMULATION ---")
    print(f"Fichiers générés : {csv_name} et {txt_name}")
    print("Tu peux ouvrir le .csv pour faire des graphiques (stock, backlog, commandes vs demande).")
    print("Relance en mode 'erp' puis compare les deux synthèses pour ton rapport.")
    return {
        "service_level": service_level,
        "avg_inventory": avg_inv,
        "avg_backlog": avg_backlog,
        "total_cost": total_cost,
        "bullwhip_ratio": bullwhip_ratio
    }

if __name__ == "__main__":
    print("Choisis le mode d'information :")
    print("  1) BASIC (sans ERP, info plus bruitée)")
    print("  2) ERP   (meilleure qualité de l'information)")
    choice = input("Tape 1 ou 2 [1 par défaut] : ").strip()
    erp = (choice == "2")

    # permet de couper la simu à N semaines (pour le pas-à-pas)
    w_env = os.getenv("CMSI_WEEKS")
    try:
        weeks_override = int(w_env) if w_env else None
    except Exception:
        weeks_override = None

    simulate(erp=erp, weeks=weeks_override or 20)

