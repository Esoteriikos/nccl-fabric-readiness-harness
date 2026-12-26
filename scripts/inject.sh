#!/usr/bin/env bash
# Puts one fault on a cluster, or takes it away again. Needs root for the NIC limit.
#
#   scripts/inject.sh nic-limit <host> <interface> <Gbit/s>    RoCE NICs only
#   scripts/inject.sh nic-clear <host> <interface>
#   scripts/inject.sh uplink-load <device> <receiver> <sender> [seconds]
#
# nic-limit caps all eight traffic classes of one NIC. The port stays up and keeps
# reporting its full rate. uplink-load sends RDMA writes between two hosts outside the
# allocation, whose NICs <device> sit on different leaves, until the time is over.
set -euo pipefail

limit() { # host interface rate, where 0 means no limit
  ssh "$1" sudo mlnx_qos -i "$2" --ratelimit="$3,$3,$3,$3,$3,$3,$3,$3"
}

case ${1:-} in
  nic-limit) limit "$2" "$3" "$4" ;;
  nic-clear) limit "$2" "$3" 0 ;;
  uplink-load)
    seconds=${5:-900}
    ssh "$3" timeout "$seconds" ib_write_bw -d "$2" -q 8 --run_infinitely > /dev/null &
    sleep 3
    ssh "$4" timeout "$seconds" ib_write_bw -d "$2" -q 8 --run_infinitely "$3" > /dev/null &
    echo "loading for $seconds s; stop earlier with: kill $(jobs -p | tr '\n' ' ')"
    disown -a
    ;;
  *)
    sed -n '2,10p' "$0" | cut -c3-
    exit 2
    ;;
esac
