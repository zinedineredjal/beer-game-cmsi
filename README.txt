# 🍺 Beer Game CMSI — Simulation pédagogique (Streamlit)

**Beer Game CMSI** est une application interactive développée en **Python / Streamlit** dans le cadre du Master CMSI de l’IAE de Montpellier.  
Elle permet de simuler la **chaîne logistique du jeu de la bière (Beer Game)** et d’analyser les impacts du système d’information sur les décisions d’approvisionnement et de production.

---

## 🎯 Objectifs pédagogiques

- Observer l’**effet Bullwhip** (effet coup de fouet) à travers les fluctuations de commandes et de stocks.  
- Comparer deux modes de gestion :
  - **Mode BASIC** (sans système d’information intégré),
  - **Mode ERP** (avec synchronisation et visibilité totale).
- Visualiser les **KPI logistiques et financiers** : coûts, stocks, ruptures, taux de service, etc.
- Sensibiliser à l’importance du **partage de l’information** dans la chaîne d’approvisionnement.

---

## ⚙️ Technologies utilisées

- **Python 3.10+**
- **Streamlit**
- **Pandas / Numpy**
- **Matplotlib / Plotly**
- Interface hébergée sur **GitHub Codespaces** ou **Hugging Face Spaces**

---

## 🚀 Exécution locale

```bash
# 1️⃣ Cloner le dépôt
git clone https://github.com/zinedineredjal/beer-game-cmsi.git
cd beer-game-cmsi

# 2️⃣ Créer un environnement virtuel
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3️⃣ Installer les dépendances
python -m pip install streamlit plotly pandas numpy matplotlib(dans le terminal si besoin)
pip install -r requirements.txt

# 4️⃣ Lancer la simulation
python -m streamlit run app.py
