#!/bin/bash

## Machine-specific paths (ACE2_OUTPUT, ACE2_DATA, TEMPESTEXTREMESDIR) and env activation
source "$(dirname "$0")/machines/${ACE2_MACHINE:?set ACE2_MACHINE to a file in machines/, e.g. pm-gpu}.sh"
ace2_activate

## Work in scratch, not the repo: candidate/log files, trajectories.txt.* and
## timing.txt all land in ${ACE2_OUTPUT}/tempest
mkdir -p "${ACE2_OUTPUT}/tempest"
cd "${ACE2_OUTPUT}/tempest" || exit 1

## Unique string (useful for processing multiple data sets in same folder
UQSTR=ACE2

## Path to TempestExtremes binaries: TEMPESTEXTREMESDIR, set in machines/<machine>.sh

## Topography filter file (needs to be on same grid as PSL, U, V, etc. data
TOPOFILE=${ACE2_DATA}/forcing_data/forcing_2020.nc

## If using unstructured CAM-SE ne120 data
CONNECTFLAG=""

## Path where files are (override with PATHTOFILES_OVERRIDE env var, e.g. to
## point at a directory on an external drive instead of the local output/ tree)
PATHTOFILES="${PATHTOFILES_OVERRIDE:-${ACE2_OUTPUT}/output/pressure_level_${1}/}"

## Parallel string
#PARSTRING="mpiexec"
PARSTRING=""

############ TRACKER MECHANICS #####################
starttime=$(date -u +"%s")

DATESTRING=`date +"%s%N"`
FILELISTNAME=filelist.txt.${DATESTRING}
TRAJFILENAME=trajectories.txt.${1}.${UQSTR}
# DetectNodes writes log<NNNNNN>.txt per input file; give this run its own log dir so
# concurrent members (batch-pm-gpu.sh) in the same folder don't delete each other's logs
DNLOGDIR=detectnodes_logs.${DATESTRING}
mkdir -p "$DNLOGDIR"
touch $FILELISTNAME

find ${PATHTOFILES} -name "*output*.nc" | sort -n >> $FILELISTNAME

# Add static file(s) to each line (no `sed -i`: its syntax differs on BSD/macOS vs GNU)
sed "s|$|;${TOPOFILE}|" "$FILELISTNAME" > "${FILELISTNAME}.tmp" && mv "${FILELISTNAME}.tmp" "$FILELISTNAME"

## DEFAULT
DCU_PSLFOMAG=200.0
DCU_PSLFODIST=5.5
DCU_WCFOMAG=-0.4    # Z300Z500 -6.0, T400 -0.4
DCU_WCFODIST=6.5
DCU_WCMAXOFFSET=1.0
DCU_WCVAR="T400"   #DCU_WCVAR generally _DIFF(Z300,Z500) or T400
DCU_MERGEDIST=6.0
SN_TRAJRANGE=8.0
SN_TRAJMINLENGTH=10
SN_TRAJMAXGAP=3
SN_MAXTOPO=15.0   # 150 or 15.0
SN_MAXLAT=50.0
SN_MINWIND=10.0
SN_MINLEN=10

STRDETECT="--verbosity 0 --timestride 1 ${CONNECTFLAG} --logdir ${DNLOGDIR} --out cyclones_tempest.${DATESTRING} --closedcontourcmd PSL,${DCU_PSLFOMAG},${DCU_PSLFODIST},0;${DCU_WCVAR},${DCU_WCFOMAG},${DCU_WCFODIST},${DCU_WCMAXOFFSET} --mergedist ${DCU_MERGEDIST} --searchbymin PSL --outputcmd PSL,min,0;_VECMAG(U850,V850),max,2;HGTsfc,max,0"
echo $STRDETECT
touch cyclones.${DATESTRING}
$PARSTRING ${TEMPESTEXTREMESDIR}/bin/DetectNodes --in_data_list "${FILELISTNAME}" ${STRDETECT} </dev/null
cat cyclones_tempest.${DATESTRING}* >> cyclones.${DATESTRING}
rm cyclones_tempest.${DATESTRING}*

# Stitch candidate cyclones together
${TEMPESTEXTREMESDIR}/bin/StitchNodes --format "i,j,lon,lat,slp,wind,phis" --range ${SN_TRAJRANGE} --minlength ${SN_TRAJMINLENGTH} --maxgap ${SN_TRAJMAXGAP} --in cyclones.${DATESTRING} --out ${TRAJFILENAME} --threshold "wind,>=,${SN_MINWIND},${SN_MINLEN};lat,<=,${SN_MAXLAT},${SN_MINLEN};lat,>=,-${SN_MAXLAT},${SN_MINLEN};phis,<=,${SN_MAXTOPO},${SN_MINLEN}"

# Histogram
# ${TEMPESTEXTREMESDIR}/bin/HistogramNodes --in ${TRAJFILENAME} --out traj_${UQSTR}_tc_density.nc --iloncol 3 --ilatcol 4 --nlon 90 --nlat 45
# HistogramNodes --in all_traj --out density_all.nc --iloncol 3 --ilatcol 4 --nlon 90 --nlat 45

rm ${FILELISTNAME}
rm -rf "$DNLOGDIR"
rm cyclones.${DATESTRING}   #Delete candidate cyclone file

endtime=$(date -u +"%s")
tottime=$(($endtime-$starttime))
printf "${tottime},${TRAJFILENAME}\n" >> timing.txt
