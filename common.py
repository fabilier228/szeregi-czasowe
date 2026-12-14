# Wspólne elementy dla wszystkich punktów analizy: konfiguracja, wczytanie danych, miary błędów.
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent
DATA_FILE = BASE_DIR / "data" / "dt_us_m.csv"
DATA_URL = "https://stooq.com/q/d/?s=dt.us&i=m"
H = 12  # horyzont oceny poza próbą (ostatnie 12 miesięcy)
PERIOD = 12  # długość cyklu sezonowego (miesiące)

PLOTS_DIR = BASE_DIR / "wykresy"
RESULTS_DIR = BASE_DIR / "wyniki"
PLOTS_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def print_header(title):
    print("\n" + "=" * 60 + f"\n{title}\n" + "=" * 60)


def load_data(path=DATA_FILE, verbose=True):
    """Wczytuje CSV ze Stooq (nagłówki polskie lub angielskie), zwraca szereg cen zamknięcia."""
    if not path.exists():
        sys.exit(f"Brak pliku {path}.\nPobierz dane miesięczne ze strony {DATA_URL} "
                 f"(link 'Pobierz dane w pliku CSV') i zapisz je jako {path}.")
    df = pd.read_csv(path)
    df = df.rename(columns={"Data": "Date", "Zamkniecie": "Close"})
    df["Date"] = pd.to_datetime(df["Date"])
    # Stooq podaje datę ostatniej sesji w miesiącu -> ujednolicamy do początku miesiąca
    df.index = df["Date"].dt.to_period("M").dt.to_timestamp()
    y = df["Close"].astype(float).asfreq("MS")
    y.name = "Zamkniecie"

    if verbose:
        print_header("DANE")
    # Bieżący (niezakończony) miesiąc odrzucamy - jego cena nie jest ceną na koniec miesiąca
    if y.index[-1].to_period("M") == pd.Timestamp.today().to_period("M"):
        if verbose:
            print(f"Usunięto niepełny bieżący miesiąc: {y.index[-1]:%Y-%m}")
        y = y.iloc[:-1]
    if verbose:
        print(f"Zakres: {y.index[0]:%Y-%m} - {y.index[-1]:%Y-%m}, liczba obserwacji: {len(y)}")
        print(f"Braki danych: {y.isna().sum()}")
        print("Uwaga: pierwszy miesiąc (debiut na giełdzie 08.2019) jest niepełny.")
    return y.interpolate()  # ewentualne braki (w danych miesięcznych nie powinny wystąpić)


def errors(actual, predicted):
    """ME, MAE, RMSE, MPE, MAPE (jak na zajęciach) - tylko tam, gdzie jest prognoza/dopasowanie."""
    e = (actual - predicted).dropna()
    a = actual.loc[e.index]
    return {"ME": e.mean(),
            "MAE": e.abs().mean(),
            "RMSE": np.sqrt((e ** 2).mean()),
            "MPE_%": (e / a).mean() * 100,
            "MAPE_%": (e / a).abs().mean() * 100}


def save_fig(fig, filename):
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / filename, dpi=120)
    plt.close(fig)
