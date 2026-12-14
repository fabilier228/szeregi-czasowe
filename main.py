# Projekt: Wprowadzenie do analizy szeregów czasowych 2026/2027
# Szereg: miesięczne ceny zamknięcia akcji Dynatrace Inc. (DT.US), źródło: Stooq
# Dane: https://stooq.com/q/d/?s=dt.us&i=m -> data/dt_us_m.csv
#
# Uruchomienie całej analizy:
#   python -m venv .venv && .venv/bin/pip install -r requirements.txt
#   .venv/bin/python main.py
# Pojedynczy punkt, np.: .venv/bin/python p2_trend.py
import p1_dynamika
import p2_trend
import p3_diagnostyka
import p4_ardl
from common import PLOTS_DIR, RESULTS_DIR, load_data

y = load_data()
p1_results = p1_dynamika.run(y)
p2_results = p2_trend.run(y)
p3_diagnostyka.run(y, p2_results)
p4_ardl.run(y)

print(f"\nWykresy zapisano w: {PLOTS_DIR}\nTabele zapisano w: {RESULTS_DIR}")
