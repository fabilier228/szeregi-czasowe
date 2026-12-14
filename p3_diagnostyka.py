# 3. Właściwości stochastyczne i diagnostyka (TODO - kolejny etap)
#
# Do zrobienia:
# - korelogramy ACF i PACF (poziomy i stopy zwrotu): statsmodels.graphics.tsaplots.plot_acf / plot_pacf
# - testy stacjonarności: ADF (H0: pierwiastek jednostkowy), KPSS (H0: stacjonarność)
#   statsmodels.tsa.stattools.adfuller / kpss
# - dla wybranego modelu z pkt 2 (p2_results["models"]): autokorelacja reszt (Ljung-Box: acorr_ljungbox),
#   heteroskedastyczność (Breusch-Pagan: het_breuschpagan, ARCH: het_arch)
import p2_trend
from common import load_data, print_header


def run(y, p2_results):
    print_header("3. WŁAŚCIWOŚCI STOCHASTYCZNE I DIAGNOSTYKA (TODO)")


if __name__ == "__main__":
    y = load_data()
    run(y, p2_trend.run(y))
