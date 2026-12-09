# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Historical CSV-startup recovery entry point, retired from new execution.

November 17 artifacts and exact executable sources remain in their immutable
cluster checkouts. Current experiments use campaign.py, its attempt records,
verified actor imports and the existing controller rather than recovery scripts.
"""


def main():
    """Refuse to run and point to the campaign workflow instead."""
    raise SystemExit('Historical recovery runner retired. Use campaign import-runs/prepare '
                     'for new work; inspect historical experiment.json artifacts read-only '
                     'in the dashboard. Frozen historical checkouts remain unchanged.')


# Run as a script
if __name__ == '__main__':
    main()
