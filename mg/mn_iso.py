#!/usr/bin/env python3
"""Run mg/iso_build.py unchanged except that the --lik evidence only OVERRIDES the teachers it covers
(the matched-null scores cover the six trace teachers; maverick / large3 keep iso_build's response-view evidence).
usage: mn_iso.py <same args as iso_build.py>"""
import sys, os
p = "/home/team07/work/celene/mg/iso_build.py"; src = open(p).read()
old = "ev = {t: -row[t] / sd for t in row}"
assert old in src
src = src.replace(old, "ev = dict(ev, **{t: -row[t] / sd for t in row})")
sys.argv[0] = p
exec(compile(src, p, "exec"))
