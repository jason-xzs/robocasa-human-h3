"""Episode-specific hand roles and source/condition comparison evidence."""
from pathlib import Path
from .artifacts import sha

REVISION = 'source_roles_geometry_20261120'
CANVAS_REVISION = 'shared_canvas_visible_fist_20261123'
CONTACT_CFG_REVISION = 'source_pose_contact_cfg_20261124'


def validate_source(source):
    roles = source.get('hand_roles', {})
    active = roles.get('transport')
    if active not in ('LEFT', 'RIGHT'):
        raise ValueError('Inspect and specify the anatomical transport hand for this episode')
    closing = source['task'] in ('bottle_cabinet', 'cup_drawer')
    if closing and roles.get('close') != ('RIGHT' if active == 'LEFT' else 'LEFT'):
        raise ValueError('Specify the separate closing hand from source evidence')
    phases = ('grasp', 'place', 'close') if closing else ('grasp', 'place')
    for phase in phases:
        evidence = source.get('role_evidence', {}).get(phase, {})
        expected = roles['close'] if phase == 'close' else active
        if (evidence.get('hand') != expected or not evidence.get('observation') or
                evidence.get('frame') not in source['frames_reviewed']):
            raise ValueError('Missing source hand evidence: ' + phase)
    for key in ('target_description', 'origin_description', 'destination_description', 'scene_description'):
        if not source.get(key):
            raise ValueError('Missing source description: ' + key)
    if closing and (not source.get('closing_surface') or source.get('closing_mode') != 'dorsal_push'):
        raise ValueError('Record the observed contact surface and dorsal push explicitly')
    return roles


def motion(source):
    roles = validate_source(source)
    active = roles['transport']
    other = 'RIGHT' if active == 'LEFT' else 'LEFT'
    text = (f"{source['scene_description']} {active} grasps {source['target_description']} "
            f"while supported at {source['origin_description']}, lifts with continuous contact, "
            f"carries it into {source['destination_description']}, lowers until supported, "
            'releases and withdraws clear. ')
    if source['task'] in ('bottle_cabinet', 'cup_drawer'):
        text += (f"Only after {active} clears, {other} presses {source['closing_surface']} with the backs "
                 'of its curled fingers, thumb resting against its own fingers, and closes the furniture once. '
                 'Keep the handle and panel rigid, attached and unchanged. The placed object becomes hidden '
                 'naturally behind the closing furniture and stays inside. End closed and still. ')
    else:
        text += f'{other} remains empty and idle at its original wrist. '
    return text


def validate_comparisons(inputs, source):
    """Require hash-bound visual evidence, never treat presence as a visual verdict."""
    for state in ('first', 'last'):
        check = inputs.get('geometry_review', {}).get(state, {})
        item = check.get('comparison', {})
        path = Path(item.get('path', ''))
        if (not path.is_file() or item.get('sha256') != sha(path) or
                item.get('image_sha256') != inputs[state]['sha256'] or
                item.get('source_video_sha256') != source['source_sha256'] or
                item.get('source_frame') != check.get('source_frame')):
            raise ValueError('Missing matching source/condition comparison: ' + state)
        # Individual observations keep hardware and target checks from disappearing
        # into a generic "same scene" approval; they still need actual inspection.
        for key in ('target_shape_material_scale', 'handle_panel_mounts', 'stationary_objects', 'hand_roles'):
            if not check.get(key):
                raise ValueError('Inspect ' + state + ': ' + key)


def validate_canvas(inputs, source):
    """Bind the cross-endpoint inspection to both actual images, not approval prose."""
    check = inputs.get('canvas_review', {})
    if (check.get('decision') != 'pass' or
            check.get('first_sha256') != inputs['first']['sha256'] or
            check.get('last_sha256') != inputs['last']['sha256']):
        raise ValueError('Inspect the same-canvas pair after the final image edit')
    for key in ('camera', 'stationary_props', 'target_transition', 'hardware_transition'):
        if not check.get(key):
            raise ValueError('Missing cross-endpoint inspection: ' + key)
    if source['task'] in ('bottle_cabinet', 'cup_drawer'):
        posture = inputs.get('opening_contact_posture', {})
        allowed = ('visible_curled', 'outside_source_crop') if source.get('preparation_revision') == CONTACT_CFG_REVISION else ('visible_curled',)
        if posture.get('visibility') not in allowed:
            raise ValueError('This recipe requires a visible empty closing fist without changing the camera')
