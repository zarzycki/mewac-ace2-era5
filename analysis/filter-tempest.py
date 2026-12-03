#========================================================
# This file reads in a traj file produced by the TC tracker
# and writes out a second traj file containing only those TCs
# that pass within some great circle distance of a target point,
# optionally also filtering on intensity and on the bearing it arrives from
#========================================================

import numpy as np

from getTrajectories import getTrajectories, writeTrajectories

#========================================================

thedir = "./traj/"
thefile = "all_traj"
outfile = "all_traj_subset"

# target point -- Philadelphia, PA
targetlat = 39.9526
targetlon = -75.1652
# Miami
#targetlat = 25.761681
#targetlon = -80.191788

# how close a storm has to pass to be kept, great circle degrees
critdist = 1.5

# bearing the storm is COMING FROM at closest approach, meteorological wind
# rose convention (0=N, 90=E, 180=S, 270=W). 90->180 keeps storms arriving out
# of the SE quadrant, i.e. moving toward the NW. The window may wrap through
# north, so 315->45 is a legal way to ask for northerlies.
filter_by_bearing = True
minbearing = 0.
maxbearing = 175.

# storm must be at or below this pressure, hPa, at the fix immediately BEFORE
# closest approach -- i.e. its intensity on final approach rather than after
# whatever the target's coastline and terrain have already done to it. If the
# closest approach is the very first fix there is no preceding one, and that
# fix is used instead.
filter_by_pres = True
maxpres = 1000.0

nVars = -1                    # assign number of columns
headerDelimStr = "start"
isUnstruc = False
nstorms, ntimes, ncols, traj_data = getTrajectories(thedir+"/"+thefile, nVars, headerDelimStr, isUnstruc)

# column 0 holds the parsed header suffix; file data columns start at index 1
hdrsuffix = traj_data[0, :, :]
lon = traj_data[3, :, :]
lat = traj_data[4, :, :]
pres = traj_data[5, :, :]/100.

# put the tracks and the target on the same 0->360 convention
lon = np.where(lon < 0., lon+360., lon)
if targetlon < 0.:
    targetlon = targetlon + 360.

print("target point: "+str(targetlat)+" N  "+str(targetlon)+" E")
print("crit distance: "+str(critdist)+" great circle degrees")
if filter_by_bearing:
    print("crit bearing: coming from "+str(minbearing)+" -> "+str(maxbearing)+" deg")
if filter_by_pres:
    print("crit pressure: <= "+str(maxpres)+" hPa just before closest approach")

# great circle distance from every track point to the target, in degrees.
# haversine, so it stays well conditioned at the small separations we care about
dlat = np.radians(lat - targetlat)
dlon = np.radians(lon - targetlon)
a = np.sin(dlat/2.)**2 + np.cos(np.radians(lat))*np.cos(np.radians(targetlat))*np.sin(dlon/2.)**2
gcdist = np.degrees(2.*np.arcsin(np.sqrt(a)))

compass = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

# walk the storms and keep the ones with a close approach inside critdist
keepstorms = []
nfailbearing = 0
nnobearing = 0
nfailpres = 0
nnopres = 0
nclamped = 0

for ii in range(nstorms):
    if np.all(np.isnan(gcdist[ii, :])):
        continue
    mindist = np.nanmin(gcdist[ii, :])
    if mindist > critdist:
        continue
    jj = np.nanargmin(gcdist[ii, :])

    # bracket the closest approach with the track points on either side. Points
    # run contiguously from 0, so clamping at the ends handles the endpoints.
    npts = int(np.sum(~np.isnan(lon[ii, :])))
    ja = max(jj-1, 0)
    jb = min(jj+1, npts-1)

    # the fix immediately before closest approach, which is where the intensity
    # test is applied. ja is that same fix, but name it so the two filters stay
    # independent if the bearing bracket is ever widened.
    jp = ja
    if jj == 0:
        nclamped += 1

    if filter_by_pres:
        if np.isnan(pres[ii, jp]):
            nnopres += 1
            continue
        if pres[ii, jp] > maxpres:
            nfailpres += 1
            continue

    # bearing FROM the later point back toward the earlier one is the direction
    # the storm came out of, which is what the wind rose convention wants
    latb = np.radians(lat[ii, jb])
    lonb = np.radians(lon[ii, jb])
    lata = np.radians(lat[ii, ja])
    lona = np.radians(lon[ii, ja])
    y = np.sin(lona-lonb)*np.cos(lata)
    x = np.cos(latb)*np.sin(lata) - np.sin(latb)*np.cos(lata)*np.cos(lona-lonb)
    if ja == jb or (y == 0. and x == 0.):
        frombearing = np.nan          # stationary or single point, no bearing
    else:
        frombearing = np.degrees(np.arctan2(y, x)) % 360.

    if filter_by_bearing:
        if np.isnan(frombearing):
            nnobearing += 1
            continue
        if minbearing <= maxbearing:
            inbearing = frombearing >= minbearing and frombearing <= maxbearing
        else:
            inbearing = frombearing >= minbearing or frombearing <= maxbearing
        if not inbearing:
            nfailbearing += 1
            continue

    keepstorms.append(ii)
    col0 = "nan" if np.isnan(hdrsuffix[ii, 0]) else int(hdrsuffix[ii, 0])
    print("Storm : %d col0: %s closest approach: %.3f deg at lat: %.2f lon: %.2f pres: %.1f hPa from: %.1f deg (%s)"
          % (ii, col0, mindist, lat[ii, jj], lon[ii, jj], pres[ii, jp], frombearing,
             compass[int((frombearing+11.25)//22.5) % 16]))

nkeep = len(keepstorms)
if filter_by_pres:
    print("Dropped %d storms on pressure, %d with no pressure at that fix" % (nfailpres, nnopres))
if nclamped > 0:
    print("Note: %d storms had closest approach at the first fix, no preceding one" % nclamped)
if filter_by_bearing:
    print("Dropped %d storms on bearing, %d with no defined bearing" % (nfailbearing, nnobearing))
print("Kept %d of %d storms" % (nkeep, nstorms))

if nkeep == 0:
    print("No storms passed the filters, nothing to write")
else:
    traj_subset = traj_data[:, keepstorms, :]
    writeTrajectories(thedir+"/"+outfile, traj_subset, nkeep, ntimes, headerDelimStr)
    print("... wrote "+thedir+"/"+outfile)
