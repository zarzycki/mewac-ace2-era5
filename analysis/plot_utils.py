#========================================================
# Shared helpers for the traj plotting scripts.
#========================================================

import numpy as np
import matplotlib.colors as mcolors
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter

# NCL "prcp_1" color table (ncl.ucar.edu/Document/Graphics/ColorTables/prcp_1),
# 17 RGB rows 0-255: [0] white, [1..13] cyan->maroon ramp, [14] magenta,
# [15] purple, [16] beige
prcp_1 = np.array([[255, 255, 255], [170, 255, 255], [ 85, 160, 255], [ 29,   0, 255],
                   [126, 229,  91], [ 78, 204,  67], [ 46, 178,  57], [ 30, 153,  61],
                   [255, 255, 102], [255, 204, 102], [255, 136,  76], [255,  25,  25],
                   [204,  61,  61], [165,  49,  49], [237,   0, 237], [137, 103, 205],
                   [250, 240, 230]], dtype=float)/255.


def precip_cmap(nbands):
    """ListedColormap of the first `nbands` prcp_1 ramp colors (cyan onward),
    with white under and purple over. Pair with BoundaryNorm over nbands+1
    levels and contourf(extend="max")."""
    cmap = mcolors.ListedColormap(prcp_1[1:1+nbands])
    cmap.set_under("white")
    cmap.set_over(prcp_1[15])
    return cmap

# NCL named colors -> RGB hex, so plots keep the plot_traj.py palette
ncl_colors = {"blue"        : "#0000FF",
              "green4"      : "#008B00",
              "yellow2"     : "#EEEE00",
              "orange"      : "#FFA500",
              "darkorange3" : "#CD6600",
              "red"         : "#FF0000",
              "Tan"         : "#D2B48C",
              "LightBlue1"  : "#BFEFFF"}

# Saffir-Simpson category (0=TD .. 5=Cat4/5), ordered weak -> strong
ss_colors = ["blue", "green4", "yellow2", "orange", "darkorange3", "red"]
ss_labels = ["TD", "TS", "Cat. 1", "Cat. 2", "Cat. 3", "Cat. 4/5"]


def smooth_track(lon, lat, smoothwin=5, nsub=8):
    """Low-pass a TC track the way plot_traj.py does and return PCHIP curves.

    The tracker runs on a 1x1 grid, so fixes are snapped to whole degrees and
    the track comes out as a staircase. Savitzky-Golay along the track (against
    fix number, not arc length, so repeated fixes stay well behaved) kills that
    grid noise while keeping recurvature; PCHIP then densifies without
    overshoot. lon is unwrapped first so a track crossing the prime meridian
    smooths the short way around.

    Parameters
    ----------
    lon, lat : 1-D arrays, NaN-padded past the end of the track
    smoothwin : filter window in fixes (odd, >=5); 5 is 24 h at 6-hourly
    nsub : sub-segments per fix interval when the caller samples the curve

    Returns
    -------
    (fx, fy) : PchipInterpolators on the fix-number domain [0, npts-1], or
               (None, None) if the track is too short to smooth
    npts : number of valid fixes
    nsub : passed straight back, so callers can densify consistently
    """
    npts = int(np.sum(~np.isnan(lon)))
    if npts <= 3:
        return None, None, npts, nsub

    lonu = np.unwrap(lon[:npts], period=360.)
    latu = lat[:npts].copy()
    win = min(smoothwin, npts if npts % 2 else npts-1)
    if win >= 5:
        lonu = savgol_filter(lonu, win, 2, mode="nearest")
        latu = savgol_filter(latu, win, 2, mode="nearest")
    uu = np.arange(npts)
    return PchipInterpolator(uu, lonu), PchipInterpolator(uu, latu), npts, nsub


# Saffir-Simpson lower bounds (m/s) for TS, Cat. 1, Cat. 2, Cat. 3, Cat. 4/5.
# Category = number of thresholds at or below the wind, i.e.
# np.searchsorted(SS_WIND_THRESH, wind, side="right").
SS_WIND_THRESH = np.array([17., 33., 43., 49., 58.])

# pressure-wind relation (plot_traj.py color_pw branch): the wind thresholds
# turned into (negative) pressure thresholds, ascending
_SS_PRES_THRESH = (SS_WIND_THRESH/4.4/0.514444)**(1/0.76) - 1010.


def ss_category(pres_hpa):
    """Saffir-Simpson category 0..5 from central pressure (hPa).

    Compares -pressure against the pressure-wind thresholds above, counting a
    value equal to a threshold as the higher category.
    Returns 0 for missing/invalid pressure.
    """
    if not np.isfinite(pres_hpa) or pres_hpa <= 0.:
        return 0
    return int(np.searchsorted(_SS_PRES_THRESH, -pres_hpa, side="right"))
