#!/bin/bash
# usage: go.sh NAME COVER_WAV "cover text" [extra args]
cd ~/ud && source /opt/pytorch/bin/activate
name=$1; cover=$2; text=$3; shift 3
nohup python attack.py --cover "$cover" --cover_text "$text" --name "$name" "$@" > "$name.log" 2>&1 &
