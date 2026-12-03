#========================================================
# For one storm in a filtered traj file, walk every track point and draw the
# environment at that time: precipitation accumulated along the track so far
# (shaded, NCL prcp_1), 850 hPa wind (vectors) and Z500 (line contours), plus
# the smoothed storm track so far with the current fix marked. Accumulation is
# built from the 6-hourly mean rate PRATEsfc x 21600 s, summed over every fix
# from track start to the current time. Fields come from
# ../saved_output/output_XXXXX.nc, where XXXXX is the storm index carried in the
# traj header ("start_XXXXX"). Frames are written as PNGs to a standalone folder.
#========================================================

import os
import glob
import shutil
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import xarray as xr
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from matplotlib.lines import Line2D
from matplotlib.colors import BoundaryNorm
import matplotlib.patheffects as pe

from getTrajectories import getTrajectories
from plot_utils import (ncl_colors, ss_colors, ss_labels, smooth_track, ss_category,
                        precip_cmap)

#========================================================

# 1-based storm index into the filtered file (1 = first storm, ...)
storm_index = 13

thedir = "./traj/"
thefile = "all_traj_subset"
ncdir = "../saved_output/"
nctmpl = "output_00723.nc"            # template path; index is swapped below

outroot = "./storm_fields"            # a folder per storm is created under here

# stitch the frames into an animated GIF (needs ImageMagick on PATH); the last
# frame is held longer so the loop pauses on the full swath
make_gif = True
gif_delay = 20                        # centiseconds between frames
gif_end_delay = 100                  # centiseconds to hold the final frame

# track points to render: None = every fix, or a list/range of fix indices for
# quick iteration on the plot styling
#frame_sel = [0, 6, 12, 19]
frame_sel = None

# North Atlantic window (deg): lat S/N, lon E on 0->360
minLat, maxLat, minLon, maxLon = 10., 60., 250., 340.

# track-accumulated precipitation shading, inches (WPC/NCL prcp_1 scale from
# sample_precip.png); 14 bands -> prcp_1 cyan..magenta
precip_levels = [0.05, 0.15, 0.3, 0.5, 1., 1.5, 2., 3., 4., 5., 6., 8., 10., 14., 20.]
mm_per_in = 25.4
z500_levels = np.arange(4800., 6001., 60.)              # m, every 60 m (6 dam)
wind_regrid = 25                                        # quiver arrows across the map
wind_key = 20.                                          # m/s reference arrow
secs_per_step = 21600.                                  # 6 h, PRATEsfc -> mm/step

# current-position marker: size (points) per Saffir-Simpson category 0..5
ss_marker_size = np.array([6., 8., 10., 12., 14., 17.])

#========================================================

nVars = -1
headerDelimStr = "start"
isUnstruc = False
nstorms, ntimes, ncols, traj_data = getTrajectories(thedir+"/"+thefile, nVars, headerDelimStr, isUnstruc)

si = storm_index - 1
if si < 0 or si >= nstorms:
    raise SystemExit("storm_index %d out of range 1..%d" % (storm_index, nstorms))

# column 0 holds the parsed header suffix; file data columns start at index 1
suffix = int(traj_data[0, si, 0])
lon = traj_data[3, si, :]
lat = traj_data[4, si, :]
pres = traj_data[5, si, :]/100.               # Pa -> hPa
yyyy = traj_data[ncols-4, si, :]
mm = traj_data[ncols-3, si, :]
dd = traj_data[ncols-2, si, :]
hh = traj_data[ncols-1, si, :]

npts = int(np.sum(~np.isnan(lon)))
lon, lat, pres = lon[:npts], lat[:npts], pres[:npts]
times = np.array(["%04d-%02d-%02dT%02d:00" % (yyyy[j], mm[j], dd[j], hh[j])
                  for j in range(npts)], dtype="datetime64[ns]")

# smooth the whole track once (plot_traj.py-style low-pass + PCHIP densify)
fx, fy, _, nsub = smooth_track(lon, lat)

ncfile = ncdir + nctmpl.replace("00723", "%05d" % suffix)
print("storm_index %d -> header start_%05d -> %s" % (storm_index, suffix, ncfile))
print("%d track points, %s to %s" % (npts, times[0], times[-1]))

ds = xr.open_dataset(ncfile)
glat = ds["lat"].values
glon = ds["lon"].values

outdir = "%s_%02d_start_%05d" % (outroot, storm_index, suffix)
os.makedirs(outdir, exist_ok=True)

centerLon = 0.5*(minLon+maxLon)
pcmap = precip_cmap(len(precip_levels)-1)
pnorm = BoundaryNorm(precip_levels, pcmap.N)

frames = range(npts) if frame_sel is None else [j for j in frame_sel if j < npts]

accum = np.zeros((glat.size, glon.size))     # track-to-date precip, mm

for j in range(npts):
    snap = ds.sel(time=times[j], method="nearest")
    accum = accum + snap["PRATEsfc"].values*secs_per_step
    if j not in frames:
        continue
    u = snap["U850"].values
    v = snap["V850"].values
    z = snap["Z500"].values

    fig = plt.figure(figsize=(11., 7.))
    ax = fig.add_axes([0.03, 0.04, 0.82, 0.87],
                      projection=ccrs.PlateCarree(central_longitude=centerLon))
    cax = fig.add_axes([0.88, 0.16, 0.02, 0.62])
    ax.set_extent([minLon, maxLon, minLat, maxLat], crs=ccrs.PlateCarree())

    # title is set before gridlines(): the cartopy gridliner otherwise hides it
    ts = str(times[j])[:13].replace("T", " ") + "Z"
    ax.set_title("Storm %d (start_%05d)   accum. precip (shaded), 850 hPa wind (vectors), Z500 (contours)\n%s"
                 % (storm_index, suffix, ts))

    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="white")
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f0f0f0")
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=1.2, edgecolor="black")

    gl = ax.gridlines(draw_labels=["left", "bottom"], linewidth=0.)
    gl.xformatter = LongitudeFormatter(degree_symbol="")
    gl.yformatter = LatitudeFormatter(degree_symbol="")

    cf = ax.contourf(glon, glat, accum/mm_per_in, levels=precip_levels, cmap=pcmap,
                     norm=pnorm, extend="max", transform=ccrs.PlateCarree())
    cs = ax.contour(glon, glat, z, levels=z500_levels, colors="black",
                    linewidths=1.9, transform=ccrs.PlateCarree())
    ax.clabel(cs, fmt="%.0f", fontsize=7)
    q = ax.quiver(glon, glat, u, v, transform=ccrs.PlateCarree(), regrid_shape=wind_regrid,
                  scale=wind_key*30., width=0.0018, color="0.2", zorder=3,
                  edgecolor="white", linewidth=0.4)
    ax.quiverkey(q, 0.86, 1.02, wind_key, "%g m s$^{-1}$" % wind_key, labelpos="E",
                 coordinates="axes", fontproperties={"size": 8})

    # smoothed track up to the current fix; head marker at the smoothed position,
    # sized + coloured by Saffir-Simpson category from central pressure
    if fx is None:
        tlon, tlat = lon[:j+1], lat[:j+1]
        hx, hy = lon[j], lat[j]
    else:
        tt = np.linspace(0., j, max(j, 1)*nsub + 1)
        tlon, tlat = fx(tt), fy(tt)
        hx, hy = float(fx(j)), float(fy(j))
    ax.plot(tlon, tlat, color="0.85", linewidth=2.8, transform=ccrs.Geodetic(), zorder=5,
            path_effects=[pe.Stroke(linewidth=4.0, foreground="black"), pe.Normal()])

    cat = ss_category(pres[j])
    ax.plot(hx, hy, marker="o", markersize=ss_marker_size[cat],
            markerfacecolor=ncl_colors[ss_colors[cat]], markeredgecolor="white",
            markeredgewidth=1.4, transform=ccrs.PlateCarree(), zorder=6)

    handles = [Line2D([], [], linestyle="none", marker="o", markersize=7,
                      markerfacecolor=ncl_colors[c], markeredgecolor="black",
                      markeredgewidth=0.5) for c in ss_colors]
    ax.legend(handles[::-1], ss_labels[::-1], loc="upper left", fontsize=7,
              framealpha=1.0, handletextpad=0.3, borderpad=0.4, labelspacing=0.3)

    cb = fig.colorbar(cf, cax=cax, orientation="vertical")
    cb.set_label("precipitation accumulated along track to date (in.)")

    stamp = "%04d%02d%02d%02d" % (yyyy[j], mm[j], dd[j], hh[j])
    fname = "%s/frame_%03d_%s.png" % (outdir, j, stamp)
    fig.savefig(fname, dpi=150)
    plt.close(fig)
    print("  wrote " + fname)

ds.close()
print("done -> " + outdir)

if make_gif:
    pngs = sorted(glob.glob("%s/frame_*.png" % outdir))
    magick = shutil.which("magick") or shutil.which("convert")
    if not magick:
        print("make_gif: ImageMagick (magick/convert) not on PATH, skipping GIF")
    elif not pngs:
        print("make_gif: no frames to stitch")
    else:
        gif = "%s/storm_%02d_start_%05d.gif" % (outdir, storm_index, suffix)
        cmd = [magick, "-delay", str(gif_delay), *pngs,
               "-delay", str(gif_end_delay), pngs[-1], "-loop", "0", gif]
        subprocess.run(cmd, check=True)
        print("wrote " + gif)
