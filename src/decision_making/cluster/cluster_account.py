# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Duke account settings for local cluster clients."""

import hashlib
import json
import os
from pathlib import Path
import re

LOGIN = 'login.cs.duke.edu'
CACHE_ROOT = Path('.campaign-dashboard')
NETID_ERROR = 'Set NETID to your Duke NetID or supply an explicit cluster target. See decision_making/cluster/README.md.'
PATH_KEYS = ('controller_homes', 'search_directories')
SSH_TARGET = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]*(?:@[A-Za-z0-9_][A-Za-z0-9_.-]*)?')
NETID = re.compile(r'[A-Za-z][A-Za-z0-9_-]*')


def resolve_target(config_path=None, *, host=None, refresh=False):
    """Resolve the cluster SSH target and its remote paths, or None if nothing is configured."""
    config = json.loads(config_path.read_text()) if config_path is not None else {}
    # The config file must hold a JSON object
    if not isinstance(config, dict):
        raise ValueError('Cluster config must be a JSON object.')
    configured_host = config.get('ssh_host')
    # A refresh may not switch to a different host
    if refresh and host is not None and configured_host is not None and host != configured_host:
        raise ValueError('--host must match the SSH target in --config when refreshing.')
    target = host if host is not None else configured_host
    # Fall back to the Duke login node for $NETID
    if target is None:
        netid = os.environ.get('NETID')
        # No target and no NetID: nothing to connect to
        if not netid:
            return None
        if not NETID.fullmatch(netid):
            raise ValueError(NETID_ERROR)
        target = f'{netid}@{LOGIN}'
    # Only plain aliases or USER@HOST are allowed
    if not isinstance(target, str) or not SSH_TARGET.fullmatch(target):
        raise ValueError('Use a simple SSH alias or USER@HOST as the cluster target.')

    user, _, server = target.partition('@')
    # Default Duke accounts to their xtmp scratch directories
    if server == LOGIN and NETID.fullmatch(user):
        scratch = f'/usr/project/xtmp/{user}'
        config.setdefault('controller_homes', [f'{scratch}/campaign_automation'])
        config.setdefault('search_directories', [f'{scratch}/ECE459'])
    # A refresh needs somewhere to search
    if refresh and not any(key in config for key in PATH_KEYS):
        raise ValueError('Set controller_homes or search_directories in --config to refresh this SSH target.')
    # Path settings must be lists of absolute remote paths
    for key in PATH_KEYS:
        if key not in config:
            continue
        paths = config[key]
        if not isinstance(paths, list) or any(not isinstance(path, str) or not path.startswith('/') for path in paths):
            raise ValueError(f'Set {key} to a list of absolute paths in --config. Use [] if none apply.')
    return dict(config, ssh_host=target)


def target_key(host):
    """Short stable hash of an SSH host, used to name its cache."""
    return hashlib.sha256(host.encode()).hexdigest()[:12]


def default_cache(target):
    """Pick the dashboard cache directory for a target."""
    return CACHE_ROOT / target_key(target['ssh_host']) if target else CACHE_ROOT
