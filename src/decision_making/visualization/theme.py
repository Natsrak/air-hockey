"""One look for every MuJoCo view of the table.

The palette, rink markings and window layout come from the self-play viewer, so
interactive, seeded-playback, scripted-opponent and raw-physics windows all
match it. Only render colors and render-only scene geoms change; the physics
model (masses, sizes, contacts) is untouched.

AI attribution: extracted from the self-play viewer into this shared module
with Claude Code (Dec 2026); colors and geometry are the original authors'.
"""
import mujoco
import numpy as np

ROBOT_COLOR = (.12, .85, .75, 1.)       # teal: robot / learner mallet
OPPONENT_COLOR = (.96, .38, .27, 1.)    # coral: opponent mallet
TABLE_COLOR = (.09, .18, .24, 1.)
PUCK_COLOR = (.98, .81, .38, 1.)
RAIL_COLOR = (.29, .40, .48, 1.)
BACKDROP_COLOR = (.045, .068, .085, 1.)
CENTER_LINE_COLOR = (.34, .48, .54, 1.)
WINDOW_RGB = (.055, .083, .107)
HEADER_RGB = (.09, .135, .17)

RAIL_PREFIXES = ('rail_', 'corner_', 'nub_')
LINE_HEIGHT = 22   # header pixels per overlay text line (unscaled)


def apply_theme(model, *, near_color=ROBOT_COLOR, far_color=OPPONENT_COLOR):
    """Recolor the table, puck, rails and both mallets in place.

    ``near_color`` paints ``mallet_geom`` (the robot-end body) and ``far_color``
    paints ``opponent_geom``. A mallet that is hidden (alpha 0, as in the
    single-mallet environments) stays hidden.
    """
    model.geom('table').rgba[:] = TABLE_COLOR
    model.geom('puck_visual').rgba[:] = PUCK_COLOR
    # Paint each mallet its player's color.
    for name, color in (('mallet_geom', near_color), ('opponent_geom', far_color)):
        try:
            geom = model.geom(name)
        except KeyError:
            continue
        hidden = geom.rgba[3] == 0.
        geom.rgba[:] = color
        # Keep a hidden mallet invisible.
        if hidden:
            geom.rgba[3] = 0.
    # Paint every rail, corner and nub geom.
    for geom in range(model.ngeom):
        # Only boundary geoms get the rail color.
        if model.geom(geom).name.startswith(RAIL_PREFIXES):
            model.geom_rgba[geom] = RAIL_COLOR


def rink_geoms(model, near_color=ROBOT_COLOR, far_color=OPPONENT_COLOR):
    """Return (type, size, pos, rgba) for the backdrop, center line and goal marks."""
    table = model.geom('table')
    x, y = table.pos[:2]
    half_width, half_length = table.size[:2]
    box = mujoco.mjtGeom.mjGEOM_BOX
    geoms = [(box, (20., 20., .01), (x, y, -.065), BACKDROP_COLOR)]
    # Center line plus a colored goal mark at each end.
    for width, center_y, color in ((half_width - .02, y, CENTER_LINE_COLOR),
                                   (.075, y - half_length + .018, near_color),
                                   (.075, y + half_length - .018, far_color)):
        geoms.append((box, (width, .002, .0001), (x, center_y, .0002), color))
    return geoms


def paint_rink(scene, model, *, near_color=ROBOT_COLOR, far_color=OPPONENT_COLOR):
    """Append the rink markings to a scene (call after each ``mjv_updateScene``)."""
    axes = np.eye(3).ravel()
    # Add each marking as a render-only scene geom.
    for kind, size, pos, rgba in rink_geoms(model, near_color, far_color):
        # Stop if the scene has no room left.
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, kind, np.asarray(size, dtype=float), np.asarray(pos, dtype=float),
                            axes, np.asarray(rgba, dtype=np.float32))
        geom.specular = 0.
        scene.ngeom += 1


def style_passive_viewer(viewer, model):
    """Theme a ``mujoco.viewer.launch_passive`` window: colors, markings, top-down camera."""
    with viewer.lock():
        apply_theme(model)
        user = getattr(viewer, 'user_scn', None)
        # Draw markings in the viewer's user scene when it has one.
        if user is not None:
            user.ngeom = 0
            paint_rink(user, model)
        table = model.geom('table')
        viewer.cam.lookat[:] = table.pos
        viewer.cam.distance = 1.8
        viewer.cam.azimuth = 90
        viewer.cam.elevation = -90


def viewports(framebuffer, window_size, *, header_lines=4, footer_lines=3):
    """Split the window into the rink, a text header above it and a footer below."""
    width, height = framebuffer
    scale = height / max(1, window_size[1])
    gutter = min(width // 8, height // 10, max(1, round(12 * scale)))
    header = min(height // 3, round((LINE_HEIGHT * header_lines + 10) * scale))
    footer = min(height // 4, round((LINE_HEIGHT * footer_lines + 6) * scale))
    return (mujoco.MjrRect(gutter, footer, width - 2 * gutter, height - header - footer),
            mujoco.MjrRect(gutter, height - header, width - 2 * gutter, header),
            mujoco.MjrRect(gutter, 0, width - 2 * gutter, footer))
