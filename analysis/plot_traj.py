#========================================================
# This file reads in a traj file produced by the TC tracker
# and produces a lat-lon plot of trajectories color-coded by intensity
#
# Python port of plot_traj.ncl
#========================================================

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from scipy.interpolate import PchipInterpolator
from scipy.signal import savgol_filter

from getTrajectories import getTrajectories
from mask_tc import maskTC

# NCL named colors -> RGB hex, so the plot keeps the original palette
ncl_colors = {"blue"        : "#0000FF",
              "green4"      : "#008B00",
              "yellow2"     : "#EEEE00",
              "orange"      : "#FFA500",
              "darkorange3" : "#CD6600",
              "red"         : "#FF0000",
              "Tan"         : "#D2B48C",
              "LightBlue1"  : "#BFEFFF"}

# NCL sizes things two ways: NDC (fraction of the workstation canvas) for fonts
# and markers, and ~pixels for line thickness. matplotlib uses points for all
# three. gsn_open_wks defaults to a 1024x1024 px PNG canvas, so NDC 1.0 is the
# full canvas and one gsLineThicknessF unit is 1/1024 of it. Both conversions
# are pure geometry, so they are dpi-independent.
figWidth = 10.                        # figure width, inches
wkWidth = 1024.                       # NCL PNG canvas width, px (gsn_open_wks)
ndc_to_pt = 72.*figWidth              # NDC fraction   -> points
thickness_to_lw = ndc_to_pt/wkWidth   # gsLineThicknessF -> linewidth

# mpGreatCircleLinesOn. Geodetic is faithful to the NCL, but cartopy reprojects
# every segment individually, so it costs ~10x the draw time of PlateCarree.
# At 6-hourly TC spacing the two differ by well under a line width.
greatCircleLines = True

# The tracker runs on a 1x1 grid, so every fix is snapped to a whole degree and
# the tracks come out as staircases. That jaggedness is discretization noise,
# not real motion, so the fix is to low-pass the track rather than to
# interpolate through it. Savitzky-Golay along the track kills the grid noise
# while keeping recurvature, then PCHIP densifies each segment into a curve.
# Both steps are unconditionally stable and PCHIP cannot overshoot, so a
# smoothed track can never wander outside the box its own fixes span -- which
# a least-squares smoothing spline very much can, given repeated fixes.
# smoothwin is the filter window in fixes (odd, >=5); 5 is 24h at 6-hourly.
smooth_tracks = True
smoothwin = 5
nsub = 8

#========================================================

output_type = "png"
basin = "conus"
cutatTS = False
factor = 1.0

pres_thresh = 950.
basinfilt = 1
filter_by_year = False        # NCL "if (1 .eq. 0)" block 1
filter_by_basin = False       # NCL "if (1 .eq. 0)" block 2

thedir = "../saved_tracks/"
thefile = "trajectories.txt.80000.ACE2"
nVars = -1                    # assign number of columns
headerDelimStr = "start"
isUnstruc = False
nstorms, ntimes, ncols, traj_data = getTrajectories(thedir+"/"+thefile, nVars, headerDelimStr, isUnstruc)

# column 0 holds the parsed header suffix; file data columns start at index 1
lon = traj_data[3, :, :]
lat = traj_data[4, :, :]
wind = traj_data[6, :, :]*factor
pres = traj_data[5, :, :]/100.
yyyy = traj_data[ncols-4, :, :]
mm = traj_data[ncols-3, :, :]
dd = traj_data[ncols-2, :, :]
hh = traj_data[ncols-1, :, :]

print("mean lat: "+str(np.nanmean(lat)))

if filter_by_year:
    for ii in range(nstorms):
        if yyyy[ii, 0] != 2017:
            lat[ii, :] = np.nan
            lon[ii, :] = np.nan
            wind[ii, :] = np.nan

if filter_by_basin:
    for ii in range(nstorms):
        orilat = lat[ii, 0]
        orilon = min(lon[ii, 0], 359.0)
        if maskTC(orilat, orilon) == basinfilt:
            for jj in range(ntimes):
                if not np.isnan(pres[ii, jj]):
                    if pres[ii, jj] < pres_thresh:
                        print("Storm : %d lat: %g lon: %g pres: %g wind: %g YYYYMMDDHH: %d %d %d %d"
                              % (ii, lat[ii, jj], lon[ii, jj], pres[ii, jj], wind[ii, jj],
                                 yyyy[ii, jj], mm[ii, jj], dd[ii, jj], hh[ii, jj]))
            print("------------------------------")
        else:
            lat[ii, :] = np.nan
            lon[ii, :] = np.nan
            wind[ii, :] = np.nan

#--------------------------------------------------------
print("Beginning plot sequence")

if basin == "atlantic":
    minLat, maxLat, minLon, maxLon = 5., 45., 260., 355.
elif basin == "wpac":
    minLat, maxLat, minLon, maxLon = 5., 45., 115., 180.
elif basin == "refine":
    minLat, maxLat, minLon, maxLon = 3., 60., 90., 359.
elif basin == "conus":
    minLat, maxLat, minLon, maxLon = 20., 50., 235., 295.
elif basin == "tropics":
    minLat, maxLat, minLon, maxLon = -65., 65., 20., 380.     # centered on 200
else:
    minLat, maxLat, minLon, maxLon = -90., 90., 0., 360.

centerLon = 0.5*(minLon+maxLon)
mapres = "110m" if basin in ("global", "tropics") else "50m"

fig = plt.figure(figsize=(figWidth, 0.75*figWidth))
ax = plt.axes(projection=ccrs.PlateCarree(central_longitude=centerLon))
if maxLon-minLon >= 359.9:
    ax.set_extent([-180., 180., minLat, maxLat], crs=ax.projection)
else:
    ax.set_extent([minLon, maxLon, minLat, maxLat], crs=ccrs.PlateCarree())

ax.add_feature(cfeature.OCEAN.with_scale(mapres), facecolor=ncl_colors["LightBlue1"])
ax.add_feature(cfeature.LAND.with_scale(mapres), facecolor=ncl_colors["Tan"])
ax.add_feature(cfeature.LAKES.with_scale(mapres), facecolor=ncl_colors["LightBlue1"])
ax.add_feature(cfeature.COASTLINE.with_scale(mapres), linewidth=0.5, edgecolor="black")

gl = ax.gridlines(draw_labels=True, linewidth=0.)
gl.top_labels = False
gl.right_labels = False
gl.xformatter = LongitudeFormatter(degree_symbol="")
gl.yformatter = LatitudeFormatter(degree_symbol="")

SSthresh_wind = np.array([17., 33., 43., 49., 58.])

color_pw = True
if color_pw:
    # NOTE, these are negative pressures
    SSthresh_wind = (SSthresh_wind/4.4/0.514444)**(1/0.76) - 1010

# We need to use thinner lines for the global map
if basin == "global":
    linethicknesses = np.array([0.2, 0.3, 1.3, 1.9, 2.3, 2.7])
elif basin == "tropics":
    linethicknesses = np.array([0.1, 0.25, 0.6, 1.0, 1.3, 1.6])
elif basin == "refine":
    linethicknesses = np.array([0.1, 0.25, 0.9, 1.3, 1.6, 2.2])
else:
    linethicknesses = np.array([0.5, 0.8, 1.3, 1.9, 2.3, 2.6])
#linethicknesses = 6.0*linethicknesses*thickness_to_lw

linecolors = ["blue", "green4", "yellow2", "orange", "darkorange3", "red"]

print(SSthresh_wind)

# Collect the segments and stroke them in one pass at the end -- one artist per
# segment is far too slow. Kept in storm order, as NCL draws them, so later
# storms overlay earlier ones exactly as gsn_add_polyline would.
segs = []
segcolors = []
seglws = []

for i in range(nstorms):
    if i % 1000 == 0:
        print("storm: "+str(i)+" of "+str(nstorms-1))

    # Smooth the whole track once, against fix number rather than arc length so
    # repeated fixes on the grid stay well behaved. lon is unwrapped first or a
    # track crossing the prime meridian would smooth the long way around.
    fx = None
    npts = int(np.sum(~np.isnan(lon[i, :])))
    if smooth_tracks and npts > 3:
        lonu = np.unwrap(lon[i, :npts], period=360.)
        latu = lat[i, :npts].copy()
        win = min(smoothwin, npts if npts % 2 else npts-1)
        if win >= 5:
            lonu = savgol_filter(lonu, win, 2, mode="nearest")
            latu = savgol_filter(latu, win, 2, mode="nearest")
        uu = np.arange(npts)
        fx = PchipInterpolator(uu, lonu)
        fy = PchipInterpolator(uu, latu)

    for j in range(ntimes):

        if color_pw:
            thisWind = -pres[i, j]
            if not np.isnan(thisWind) and thisWind > 0:
                thisWind = -9999.0
        else:
            thisWind = wind[i, j]

        if np.isnan(thisWind):
            continue

        if thisWind < SSthresh_wind[0]:
            icat = 0
        elif thisWind < SSthresh_wind[1]:
            icat = 1
        elif thisWind < SSthresh_wind[2]:
            icat = 2
        elif thisWind < SSthresh_wind[3]:
            icat = 3
        elif thisWind < SSthresh_wind[4]:
            icat = 4
        else:
            icat = 5

        if j != 0:
            if thisWind >= SSthresh_wind[0] or not cutatTS:
                if not (np.isnan(lon[i, j-1]) or np.isnan(lat[i, j-1])):
                    if fx is None:
                        segs.append([(lon[i, j], lat[i, j]), (lon[i, j-1], lat[i, j-1])])
                    else:
                        # draw this segment as its slice of the smoothed track,
                        # so the per-segment intensity colouring is untouched
                        tt = np.linspace(j-1, j, nsub+1)
                        segs.append(np.column_stack([fx(tt), fy(tt)]))
                    segcolors.append(ncl_colors[linecolors[icat]])
                    seglws.append(linethicknesses[icat])

segtransform = ccrs.Geodetic() if greatCircleLines else ccrs.PlateCarree()
ax.add_collection(LineCollection(segs, colors=segcolors, linewidths=seglws,
                                 transform=segtransform))

#******************
# Plot a legend   *
#******************

markerSize = ndc_to_pt*0.010            # NCL default lgMarkerSizeF
labelSize = ndc_to_pt*0.07*0.12         # lgLabelFontHeightF * vpHeightF

if cutatTS:
    legend_colors = ["red", "darkorange3", "orange", "yellow2", "green4"]
    legend_labels = ["Category 4/5", "Category 3", "Category 2",
                     "Category 1", "Tropical Storm"]
else:
    legend_colors = ["red", "darkorange3", "orange", "yellow2", "green4", "blue"]
    legend_labels = ["Cat. 4/5", "Cat. 3", "Cat. 2",
                     "Cat. 1", "TS", "TD"]

# NCL fills vertical legends bottom-to-top, so its arrays render in reverse
legend_colors = legend_colors[::-1]
legend_labels = legend_labels[::-1]
legend_handles = [Line2D([], [], linestyle="none", marker="o", markersize=markerSize,
                         color=ncl_colors[c]) for c in legend_colors]

if basin == "atlantic":
    legend_loc = "upper right"
elif basin in ("tropics", "refine", "conus"):
    legend_loc = "upper left"
else:
    legend_loc = "lower left"

# amParallelPosF/amOrthogonalPosF put the legend box flush into the map corner
ax.legend(legend_handles, legend_labels, loc=legend_loc, fontsize=labelSize,
          framealpha=1.0, handletextpad=0.3, borderpad=0.4, labelspacing=0.4,
          borderaxespad=0.0)

print("Drawing plot")

plt.savefig("PY_traj."+thefile+"."+output_type, dpi=150, bbox_inches="tight")
