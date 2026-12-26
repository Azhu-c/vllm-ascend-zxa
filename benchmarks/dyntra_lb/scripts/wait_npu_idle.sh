#!/usr/bin/env bash
set -u

usage() {
    cat <<'EOF'
Usage: bash wait_npu_idle.sh [--devices ID,ID,...] [--interval SECONDS] -- COMMAND [ARG ...]

Wait until every selected Ascend NPU has no running processes, then run COMMAND once.
Use the NPU IDs shown by npu-smi info. By default, watch all visible NPUs.
The default polling interval is 15 seconds. Press Ctrl+C to cancel the wait.
EOF
}

log() {
    printf '[%s] %s\n' "$(date '+%F %T')" "$*" >&2
}

fail() {
    log "Error: $*"
    exit 1
}

devices=''
interval=15
while (( $# > 0 )); do
    case "$1" in
        --devices)
            [[ ${2-} =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ ]] ||
                fail 'Use a comma-separated list of NPU IDs, e.g. --devices 0,1.'
            devices=$2
            shift 2
            ;;
        --interval)
            [[ ${2-} =~ ^[1-9][0-9]*$ ]] || fail '--interval must be a positive integer.'
            interval=$2
            shift 2
            ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        *) fail "Unexpected argument '$1'. Put the command after --. See --help." ;;
    esac
done
(( $# > 0 )) || fail 'Supply a command after --. See --help.'
command -v npu-smi >/dev/null 2>&1 || fail 'Run this script where npu-smi is installed.'

if [[ -z $devices ]]; then
    if ! inventory=$(LC_ALL=C npu-smi info -l); then
        fail 'npu-smi info -l failed.'
    fi
    devices=$(LC_ALL=C awk -F ':' '
        $1 ~ /^[[:space:]]*NPU([[:space:]]+ID)?[[:space:]]*$/ && $2 ~ /^[[:space:]]*[0-9]+[[:space:]]*$/ {
            id = $2 + 0
            if (!seen[id]++) {
                printf "%s%s", separator, id
                separator = ","
            }
        }
    ' <<< "$inventory") || fail 'Could not parse the NPU inventory.'
    [[ -n $devices ]] || fail 'Could not list visible NPU IDs. Check npu-smi info and pass --devices.'
fi

log "Watching NPU $devices every $interval seconds."
previous_busy=''
while :; do
    if ! status=$(LC_ALL=C npu-smi info); then
        fail 'npu-smi info failed.'
    fi

    # Require an explicit idle row per card; a missing card or table is an error.
    if ! busy=$(LC_ALL=C awk -F '[|]' -v devices="$devices" '
        BEGIN { count = split(devices, ids, ",") }
        /^[[:space:]]*[|]/ {
            if (!pid_column) {
                for (column = 2; column < NF; column++) {
                    if (tolower($column) ~ /^[[:space:]]*process[[:space:]]+id[[:space:]]*$/) {
                        pid_column = column
                        break
                    }
                }
                next
            }
            # A process row starts with the NPU ID, sometimes followed by the chip ID.
            has_card_id = ($2 ~ /^[[:space:]]*[0-9]+([[:space:]]|$)/)
            if (has_card_id && $pid_column ~ /^[[:space:]]*[0-9]+[[:space:]]*$/) {
                busy[$2 + 0] = 1
                next
            }
            for (column = 2; column < NF; column++) {
                cell = $column
                if (cell ~ /^[[:space:]]*No running processes found in NPU[[:space:]]+[0-9]+[[:space:]]*$/) {
                    sub(/^.*NPU[[:space:]]+/, "", cell)
                    idle[cell + 0] = 1
                    next
                }
            }
            if (has_card_id) busy[$2 + 0] = 1
        }
        END {
            for (i = 1; i <= count; i++) {
                id = ids[i] + 0
                if (id in busy) {
                    printf "%s%s", separator, id
                    separator = ","
                } else if (!(id in idle)) {
                    exit 1
                }
            }
        }
    ' <<< "$status"); then
        fail "Could not verify the process table for NPU $devices. Check the NPU IDs and npu-smi info output."
    fi

    if [[ -z $busy ]]; then
        log "NPU $devices are idle. Starting the command."
        exec -- "$@"
    fi
    if [[ $busy != "$previous_busy" ]]; then
        log "NPU $busy still have running processes. Waiting."
        previous_busy=$busy
    fi
    sleep "$interval" || fail 'Polling sleep was interrupted.'
done
