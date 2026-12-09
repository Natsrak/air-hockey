# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Shared reward and contact geometry for Campaign 5 bank goals."""

BANK_GOAL_REWARD = 15.
SIDE_RAILS = ('rail_left_straight', 'rail_right_straight')


def puck_contact_partners(physics, puck_geom):
    """Return the geoms currently touching the puck."""
    return {contact.geom2 if contact.geom1 == puck_geom else contact.geom1
            for contact in physics.puck_contacts
            if contact.dist <= 0 and puck_geom in (contact.geom1, contact.geom2)}
