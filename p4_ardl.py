# 4. Model ARDL (TODO - kolejny etap)
#
# Potrzebny drugi, merytorycznie powiązany szereg miesięczny ze Stooq, np. indeks
# Nasdaq Composite (^ndq) lub Nasdaq-100 (^ndx): https://stooq.com/q/d/?s=^ndq&i=m
#   x = load_data(BASE_DIR / "data" / "ndq_m.csv")  # ta sama funkcja wczytująca
# Następnie: sprawdzenie stacjonarności obu szeregów, statsmodels.tsa.ardl.ARDL / ardl_select_order,
# mnożniki: indywidualne (współczynniki przy opóźnieniach x), skumulowane, długookresowy.
from common import load_data, print_header


def run(y):
    print_header("4. MODEL ARDL (TODO)")


if __name__ == "__main__":
    run(load_data())
