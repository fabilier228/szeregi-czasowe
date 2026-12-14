# 1. Analiza wstępna i badanie dynamiki
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

from common import PERIOD, RESULTS_DIR, load_data, print_header, save_fig


def run(y):
    print_header("1. ANALIZA WSTĘPNA I DYNAMIKA")

    # --- Wykres szeregu (skala liniowa i logarytmiczna)
    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(y)
    ax[0].set_title("Dynatrace (DT.US) - cena zamknięcia na koniec miesiąca [USD]")
    ax[1].plot(np.log(y))
    ax[1].set_title("Logarytm ceny")
    save_fig(fig, "01_szereg.png")

    # --- Statystyki opisowe
    stats = pd.Series({
        "liczba obserwacji": len(y),
        "średnia": y.mean(),
        "mediana": y.median(),
        "odchylenie std.": y.std(),
        "współczynnik zmienności [%]": y.std() / y.mean() * 100,
        "minimum": y.min(),
        "data minimum": f"{y.idxmin():%Y-%m}",
        "maksimum": y.max(),
        "data maksimum": f"{y.idxmax():%Y-%m}",
        "skośność": y.skew(),
        "kurtoza (nadwyżka)": y.kurt(),
    })
    print("\nStatystyki opisowe ceny:")
    print(stats.to_string())
    stats.to_csv(RESULTS_DIR / "statystyki_opisowe.csv", header=["wartosc"])

    # --- Indeksy dynamiki, przyrosty, stopy zwrotu
    dynamics = pd.DataFrame({
        "cena": y,
        "przyrost_bezwzgledny": y.diff(),
        "indeks_jednopodstawowy": y / y.iloc[0] * 100,  # podstawa: pierwszy miesiąc = 100
        "indeks_lancuchowy": y / y.shift(1) * 100,      # poprzedni miesiąc = 100
        "stopa_zwrotu_log_%": np.log(y).diff() * 100,
    })
    dynamics.to_csv(RESULTS_DIR / "dynamika.csv")

    # Średnie tempo zmian = średnia geometryczna indeksów łańcuchowych - 1
    n = len(y) - 1
    avg_rate = ((y.iloc[-1] / y.iloc[0]) ** (1 / n) - 1) * 100
    print(f"\nIndeks jednopodstawowy na końcu okresu: {dynamics['indeks_jednopodstawowy'].iloc[-1]:.1f}")
    print(f"Średnie miesięczne tempo zmian (średnia geometryczna): {avg_rate:.2f}%")
    print(f"Średni miesięczny przyrost bezwzględny: {y.diff().mean():.2f} USD")
    print(f"Odchylenie std. miesięcznych stóp zwrotu: {dynamics['stopa_zwrotu_log_%'].std():.2f} p.p.")

    # Zmiany roczne (cena na koniec roku i średnia roczna)
    yearly = pd.DataFrame({
        "cena_koniec_roku": y.resample("YE").last(),
        "srednia_roczna": y.resample("YE").mean(),
    })
    yearly["zmiana_r/r_%"] = yearly["cena_koniec_roku"].pct_change() * 100
    yearly.index = yearly.index.year
    print("\nZmiany roczne:")
    print(yearly.round(2).to_string())
    yearly.to_csv(RESULTS_DIR / "zmiany_roczne.csv")

    fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(dynamics["indeks_jednopodstawowy"])
    ax[0].axhline(100, color="grey", lw=0.8)
    ax[0].set_title("Indeks jednopodstawowy (pierwszy miesiąc = 100)")
    ax[1].bar(dynamics.index, dynamics["stopa_zwrotu_log_%"], width=20)
    ax[1].set_title("Miesięczne logarytmiczne stopy zwrotu [%]")
    save_fig(fig, "02_dynamika.png")

    # --- Identyfikacja składowych: dekompozycja klasyczna (model multiplikatywny)
    decomposition = seasonal_decompose(y, model="multiplicative", period=PERIOD)
    fig = decomposition.plot()
    fig.set_size_inches(10, 8)
    save_fig(fig, "03_dekompozycja.png")

    seasonal_idx = decomposition.seasonal.groupby(decomposition.seasonal.index.month).first()
    print("\nWskaźniki sezonowości (dekompozycja multiplikatywna):")
    print(seasonal_idx.round(3).to_string())

    # Czy jest sezonowość? Rozkład stóp zwrotu wg miesiąca kalendarzowego
    returns = dynamics["stopa_zwrotu_log_%"].dropna()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.boxplot([returns[returns.index.month == m] for m in range(1, 13)], tick_labels=range(1, 13))
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title("Stopy zwrotu wg miesiąca kalendarzowego [%]")
    save_fig(fig, "04_sezonowosc_boxplot.png")

    return {"dynamics": dynamics, "decomposition": decomposition}


if __name__ == "__main__":
    run(load_data())
