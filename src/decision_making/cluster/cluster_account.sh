# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
# Shared Duke account settings for Bash cluster launchers.
# Set cluster_host, cluster_scratch and cluster_email from a NetID.
cluster_account() {
    local netid="${1:-}"
    # Reject anything that is not a valid NetID
    if [[ ! "$netid" =~ ^[a-zA-Z][a-zA-Z0-9_-]*$ ]]; then
        echo 'Set NETID to your Duke NetID (a letter followed by letters, digits, underscores, or hyphens), or pass it explicitly.' >&2
        return 2
    fi
    cluster_host="$netid@login.cs.duke.edu"
    cluster_scratch="/usr/project/xtmp/$netid"
    cluster_email="$netid@duke.edu"
}

# Take the NetID from --netid, $NETID or the first argument; leave the rest in cluster_args.
cluster_setup_args() {
    # NetID source: --netid flag, $NETID before --, or first positional
    case "${1:-}" in
        --netid)
            [[ $# -ge 4 && "$3" == -- ]] || return 2
            cluster_account "$2" || return
            shift 3
            ;;
        --)
            [[ $# -ge 2 ]] || return 2
            cluster_account "${NETID:-}" || return
            shift
            ;;
        *)
            [[ $# -ge 2 ]] || return 2
            cluster_account "$1" || return
            shift
            ;;
    esac
    cluster_args=("$@")
}
