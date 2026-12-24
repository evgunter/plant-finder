#!/bin/bash
# Download PRISM 1991-2020 800 m normals used as climate predictors.
set -e
cd "$(dirname "$0")/../data/raw/prism"
B=https://data.prism.oregonstate.edu/normals/us/800m
get() { f=prism_$1_us_30s_$2_avg_30y.zip; [ -s $f ] || curl -sf --retry 4 -o $f "$B/$1/monthly/$f"; echo $f; }
for m in 2020 202001 202002 202003 202004 202005 202006 202007 202008 202009 202010 202011 202012; do get ppt $m; get tmean $m; done
for m in 2020 202001; do get tmin $m; done
for m in 2020 202007; do get tmax $m; get vpdmax $m; done
