# 2. Wygładzanie i modelowanie tendencji
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from common import H, PERIOD, RESULTS_DIR, errors, load_data, print_header, save_fig

MA_K = 4  # rząd średniej ruchomej (jak na zajęciach)
MA_WEIGHTS = np.array([0.1, 0.2, 0.3, 0.4])  # wagi od najstarszej do najnowszej obserwacji


def design_matrix(index, quadratic=False, seasonal=False):
    """Zmienne objaśniające: stała, t (opcjonalnie t^2) i sezonowość w kodowaniu efektów."""
    t = np.arange(1, len(index) + 1)
    X = pd.DataFrame({"t": t}, index=index)
    if quadratic:
        X["t2"] = t ** 2
    if seasonal:
        # Jak w lab5: m_i = M_i - M_12, więc efekty sezonowe sumują się do zera
        months = index.month
        for i in range(1, PERIOD):
            X[f"m{i}"] = (months == i).astype(float) - (months == PERIOD).astype(float)
    return sm.add_constant(X)


def regression_report(name, model):
    """Raport w stylu narzędzia Regresja z Excela: współczynniki, błędy, t, p + R2 i F."""
    table = model.summary2().tables[1].iloc[:, :4]
    table.columns = ["wspolczynnik", "blad_std", "t", "p"]
    print(f"\n{name}: R2={model.rsquared:.3f}, skor. R2={model.rsquared_adj:.3f}, "
          f"F={model.fvalue:.2f} (p={model.f_pvalue:.4f})")
    print(table.round(4).to_string())
    filename = name.lower().replace(" + ", "_").replace(" ", "_")
    table.to_csv(RESULTS_DIR / f"regresja_{filename}.csv")


def run(y):
    print_header("2. WYGŁADZANIE I MODELOWANIE TENDENCJI")

    train, test = y.iloc[:-H], y.iloc[-H:]
    print(f"Próba ucząca: {train.index[0]:%Y-%m} - {train.index[-1]:%Y-%m} ({len(train)} obs.)")
    print(f"Próba testowa: {test.index[0]:%Y-%m} - {test.index[-1]:%Y-%m} ({len(test)} obs.)")

    fitted = {}     # wartości dopasowane w próbie uczącej
    forecasts = {}  # prognozy na okres testowy
    models = {}

    # --- Benchmark naiwny: prognoza = ostatnia obserwowana wartość
    fitted["Naiwna"] = train.shift(1)
    forecasts["Naiwna"] = pd.Series(train.iloc[-1], index=test.index)

    # --- Średnie ruchome (prognoza na t = średnia z k poprzednich okresów)
    # Scentrowana 2x12 - wyłącznie wygładzenie / ocena trendu (nie da się nią prognozować)
    ma_2x12 = y.rolling(12).mean().rolling(2).mean().shift(-6)
    sma = train.rolling(MA_K).mean()
    wma = train.rolling(MA_K).apply(lambda x: np.dot(x, MA_WEIGHTS), raw=True)
    fitted[f"MA({MA_K})"] = sma.shift(1)
    forecasts[f"MA({MA_K})"] = pd.Series(sma.iloc[-1], index=test.index)
    fitted[f"Ważona MA({MA_K})"] = wma.shift(1)
    forecasts[f"Ważona MA({MA_K})"] = pd.Series(wma.iloc[-1], index=test.index)

    # --- Wygładzanie wykładnicze (parametry dobierane przez minimalizację SSE = min. RMSE)
    es_specs = {
        "Brown": {},                                               # tylko poziom
        "Holt": {"trend": "add"},                                  # poziom + trend
        "Holt-Winters": {"trend": "add", "seasonal": "mul",        # + sezonowość multiplikatywna
                         "seasonal_periods": PERIOD},
    }
    print()
    for name, spec in es_specs.items():
        model = ExponentialSmoothing(train, **spec).fit()
        models[name] = model
        fitted[name] = model.fittedvalues
        forecasts[name] = model.forecast(H)
        params = {"alfa": "smoothing_level", "beta": "smoothing_trend", "gamma": "smoothing_seasonal"}
        print(f"{name}: " + ", ".join(f"{k}={model.params[v]:.3f}" for k, v in params.items()
                                      if not np.isnan(model.params.get(v, np.nan))))

    # --- Modele trendu (MNK)
    X_all = {}
    trend_specs = [("Trend liniowy", False, False, False),
                   ("Trend kwadratowy", True, False, False),
                   ("Trend wykładniczy", False, False, True),
                   ("Trend liniowy + sezon", False, True, False)]
    for name, quadratic, seasonal, use_log in trend_specs:
        X = design_matrix(y.index, quadratic, seasonal)
        target = np.log(train) if use_log else train
        model = sm.OLS(target, X.loc[train.index]).fit()
        fit_vals = model.predict(X.loc[train.index])
        fc_vals = model.predict(X.loc[test.index])
        regression_report(name, model)
        if use_log:  # powrót do skali cen (bez korekty obciążenia)
            fit_vals, fc_vals = np.exp(fit_vals), np.exp(fc_vals)
            print(f"-> średnie miesięczne tempo wzrostu wg trendu: {(np.exp(model.params['t']) - 1) * 100:.2f}%")
        models[name], fitted[name], forecasts[name] = model, fit_vals, fc_vals
        X_all[name] = X

    # Efekty sezonowe (kodowanie efektów): odchylenie od trendu w danym miesiącu [USD]
    gammas = models["Trend liniowy + sezon"].params[[f"m{i}" for i in range(1, PERIOD)]]
    effects = pd.Series(list(gammas) + [-gammas.sum()], index=range(1, PERIOD + 1), name="efekt_USD")
    print("\nEfekty sezonowe (odchylenie od trendu, suma = 0):")
    print(effects.round(2).to_string())

    # --- Szybkość i tempo zmian wyznaczone z trendu (jak na zajęciach)
    # liniowy: szybkość = a1; kwadratowy: szybkość_t = a1 + 2*a2*t; tempo = szybkość / trend_t
    t = X_all["Trend liniowy"].loc[train.index, "t"]
    p_lin, p_quad = models["Trend liniowy"].params, models["Trend kwadratowy"].params
    speed = pd.DataFrame({
        "szybkosc_liniowy": p_lin["t"],
        "tempo_liniowy_%": p_lin["t"] / fitted["Trend liniowy"] * 100,
        "szybkosc_kwadratowy": p_quad["t"] + 2 * p_quad["t2"] * t,
        "tempo_kwadratowy_%": (p_quad["t"] + 2 * p_quad["t2"] * t) / fitted["Trend kwadratowy"] * 100,
    })
    speed.to_csv(RESULTS_DIR / "szybkosc_tempo_trend.csv")
    print("\nSzybkość [USD/mies.] i tempo zmian [%/mies.] z trendu (początek i koniec próby):")
    print(speed.iloc[[0, -1]].round(3).to_string())

    # --- Porównanie na wspólnej skali: dopasowanie (w próbie) vs prognoza (poza próbą)
    comparison = pd.DataFrame({
        name: {**{f"{k} (w próbie)": v for k, v in errors(train, fitted[name]).items()},
               **{f"{k} (poza próbą)": v for k, v in errors(test, forecasts[name]).items()}}
        for name in fitted
    }).T
    comparison = comparison.sort_values("RMSE (poza próbą)")
    print("\nPorównanie metod (próba ucząca vs testowa, ostatnie 12 mies.):")
    with pd.option_context("display.width", 250):
        print(comparison.round(2).to_string())
    comparison.to_csv(RESULTS_DIR / "porownanie_metod.csv")

    # --- Wykresy: wygładzenie średnimi ruchomymi oraz dopasowania i prognozy
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(y, label="cena", color="black", lw=1)
    ax.plot(ma_2x12, label="MA 2x12 (scentrowana)")
    ax.plot(y.rolling(MA_K).mean(), label=f"MA({MA_K})")
    ax.plot(y.rolling(MA_K).apply(lambda x: np.dot(x, MA_WEIGHTS), raw=True), label=f"Ważona MA({MA_K})")
    ax.legend()
    ax.set_title("Wygładzanie średnimi ruchomymi")
    save_fig(fig, "05_srednie_ruchome.png")

    fig, ax = plt.subplots(2, 1, figsize=(11, 10), sharex=True)
    panels = [["Brown", "Holt", "Holt-Winters"],
              ["Trend liniowy", "Trend kwadratowy", "Trend wykładniczy", "Trend liniowy + sezon"]]
    for a, names in zip(ax, panels):
        a.plot(y, label="cena", color="black", lw=1.5)
        for name in names:
            line, = a.plot(fitted[name], lw=0.9, alpha=0.8, label=name)
            a.plot(forecasts[name], lw=1.8, ls="--", color=line.get_color())
        a.axvline(test.index[0], color="grey", ls=":")
        a.text(test.index[0], a.get_ylim()[1], " próba testowa", va="top")
        a.legend(loc="upper left")
    ax[0].set_title("Wygładzanie wykładnicze: dopasowanie (ciągła) i prognoza poza próbą (przerywana)")
    ax[1].set_title("Modele trendu: dopasowanie (ciągła) i prognoza poza próbą (przerywana)")
    save_fig(fig, "06_modele_prognozy.png")

    return {"train": train, "test": test, "fitted": fitted, "forecasts": forecasts,
            "models": models, "comparison": comparison}


if __name__ == "__main__":
    run(load_data())
