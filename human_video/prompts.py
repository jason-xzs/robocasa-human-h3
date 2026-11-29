"""Shared H3 text layout and image edits, preserving reviewed scene facts."""
import math
from .source_contract import REVISION as SOURCE_REVISION, CANVAS_REVISION, CONTACT_CFG_REVISION, motion as source_motion

REVISION = 'paired_canvas_contact_20261117'
ANCHORED_REVISION = 'anchored_fist_20261118'
CONTACT_REVISION = 'contact_boundary_20261119'
CLOSURE_NEGATIVE_PROMPT = (
    'A hand opens and grasps or hooks around the furniture handle. Thumb and fingers pinch the handle. '
    'Fingers pass through a solid door or drawer. A door sweeps through a hand. '
    'Bending, melting, transparent or duplicated furniture. A handle detaches or changes size. '
    'Switched left and right hand duties. Extra hands, fused fingers, floating objects, repeated attempts. '
    'Camera movement, zoom, changing viewpoint, changing object identity.')


def video_prompt(source, events=()):
    # Keep the successful food-transfer prompt byte-for-byte unchanged. Only
    # closure jobs use the new guidance branch and contact-path description.
    if source.get('preparation_revision') == CONTACT_CFG_REVISION:
        current = dict(source, preparation_revision=CANVAS_REVISION)
        prompt = video_prompt(current, events)
        if source['task'] in ('bottle_cabinet', 'cup_drawer'):
            closing = source['hand_roles']['close']
            prompt = prompt.replace('The camera stays at the opening viewpoint.',
                'Match the original source viewpoints at both endpoints; only the small source head movement is allowed.')
            path = (f'{closing} travels around the free edge to the OUTSIDE face of the open door before pushing. '
                    'The hand remains on that exterior face throughout the hinge arc, never in the swept solid panel. '
                    if source['task'] == 'bottle_cabinet' else
                    f'{closing} approaches the outward-facing drawer front from the viewer side. '
                    'The curled finger backs push the original contact surface directly inward along the drawer rails. ')
            prompt = prompt.replace(' End in the completed reference state.',
                ' '+path+f'The {closing} hand stays empty; its thumb touches its own curled fingers, '
                'and the handle stays outside the fist for the entire action. End in the completed reference state.')
        return prompt
    frames = max(124, 17 * math.ceil((source['human_duration_seconds'] * 24 - 5) / 17) + 5)
    end = (frames - 1) / 24
    if events:
        alignment = 'Picture 1 shows the opening state. ' + ' '.join(
            f"Picture {i+2} shows {e['role']} near {e['time_seconds']:.2f} seconds."
            for i, e in enumerate(events))
    else:
        alignment = f'Picture 1 (from Shot 1) aligns with 0.00 seconds; Picture 2 (from Shot 1) aligns with {end:.2f} seconds.'
    continuity = ''
    if source.get('preparation_revision') in (ANCHORED_REVISION, CONTACT_REVISION, SOURCE_REVISION, CANVAS_REVISION):
        continuity = (' Exactly two arms belong to one person throughout: the existing left wrist leads to the left hand, '
                      'and the existing right wrist leads to the right hand. The transporting hand closes around the object '
                      'while it is still supported, lifts only after securing its grip, carries it with continuous contact, '
                      'lowers its base onto the destination, and only then releases. ')
        if source['task'] in ('bottle_cabinet', 'cup_drawer'):
            if source.get('preparation_revision') in (SOURCE_REVISION, CANVAS_REVISION):
                active = source['hand_roles']['transport']
                closing = source['hand_roles']['close']
            else:
                active, closing = 'LEFT', 'RIGHT'
            visibility = source.get('right_hand_visibility', 'visible_curled')
            continuity += (('The RIGHT hand is already an empty loose fist in the opening image and keeps that same curled shape throughout. '
                            if visibility == 'visible_curled' else
                            'The RIGHT hand remains outside the original crop until the closing stage, then enters already curled into an empty loose fist. ') +
                           'After LEFT finishes placement and clears the furniture, RIGHT moves as one '
                           'closed hand to press with the backs of the curled fingers. Its thumb remains resting against '
                           'its own fingers during the entire push. Furniture moves only during that contact. ')
            if closing == 'LEFT':
                continuity = continuity.replace('RIGHT', '__CLOSE__').replace('LEFT', active).replace('__CLOSE__', closing)
    motion = source_motion(source) if source.get('preparation_revision') in (SOURCE_REVISION, CANVAS_REVISION) else source['motion_text']
    if source.get('preparation_revision') == CANVAS_REVISION:
        continuity += (' The camera stays at the opening viewpoint. The background is the same solid scene '
                       'throughout, including when a sleeve briefly hides it. ')
    return (f'How the reference pictures align with the target video — {alignment}\n\n'
            'integrated_multimodal_description:\n[Shot 1] Live-action. '
            + motion + continuity +
            ' Preserve the reference camera projection, crop, furniture scale and scene identities. '
            'Only the task object and active hands move; stationary props remain fixed. '
            'One continuous natural operation with separate coherent fingers, supported placement and real contact. '
            'No empty grasp, repeated attempt, extra gesture, cuts, dissolves, ghost images, added objects or robot remnants. '
            'End in the completed reference state.\n\noverall_soundscape:\n'
            'Quiet indoor ambience and soft contact sounds, without speech.\n\nnon_diegetic_music:\nNone.\n')


def opening_prompt(scene, pose, *, preformed_right_fist=False):
    if preformed_right_fist:
        pose += (' The existing anatomical RIGHT wrist ends in an EMPTY loose fist from the start, '
                 'palm creases toward camera, thumb resting against its own curled fingers on image-right '
                 'when knuckles point image-up. Keep that wrist at its original location, away from the furniture; '
                 'do not advance the closing action. LEFT remains empty and ready to grasp the target. '
                 'This is one person with exactly two arms and two hands.')
    return ('Use case: precise-object-edit. Image 1 is the edit target, the original robot opening. '
            'Replace only visible robot hands and attached forearms with photoreal human hands, light tan skin, '
            'short nails and charcoal sleeves at corresponding wrists. Keep the exact camera, crop, furniture geometry, '
            'target material, object count, positions and decorations. Do not expose additional space or advance the task. '
            + scene + ' ' + pose +
            ' If an identity witness image is supplied, use it only for the identity of the occluded object; '
            'Image 1 alone defines opening layout and pose. Output one 1536x1024 image; no border or text.')


def ending_prompt(task, target, final_state, *, transport_hand):
    if transport_hand not in ('LEFT', 'RIGHT'):
        raise ValueError('Specify the transport hand observed in this episode')
    idle = 'RIGHT' if transport_hand == 'LEFT' else 'LEFT'
    if task in ('plate_bowl', 'tray_plate'):
        origin, destination = ('plate','bowl') if task=='plate_bowl' else ('tray','plate')
        return ('Use case: precise-object-edit. Edit Image 1, the approved HUMAN OPENING, as the fixed canvas. '
                f'Move exactly the same {target} from its source {origin} into the existing receiving {destination}. '
                'Remove it from the source without duplicating it. '+final_state+
                ' Preserve every non-target prop, container outline, material, painted decoration and cropped boundary '
                f'at exactly its original pixel location. Keep the {idle} hand, wrist, fingers and sleeve EXACTLY unchanged. '
                f'Change only the target and {transport_hand} hand: {transport_hand} releases and withdraws naturally toward its original wrist, '
                'empty and clear of all objects. Do not move a dish to make room for a hand. Same person and camera. '
                'No extra limbs, ghost images or robot remnants. Output one 1536x1024 image.')
    return closure_prompt(final_state)


def contact_prompt(observation):
    return closure_prompt(observation)


def canvas_closure_prompt(task, target, observation, *, transport_hand, closing_hand):
    """A single human canvas; source end witnesses hardware identity, not new framing."""
    if task not in ('bottle_cabinet', 'cup_drawer') or {transport_hand, closing_hand} != {'LEFT', 'RIGHT'}:
        raise ValueError('Specify the two source hand roles for a closure task')
    furniture = 'hinged cabinet door' if task == 'bottle_cabinet' else 'sliding drawer'
    topology = ('The open foreground door is the SAME single door that rotates closed; '
                'its former foreground area must reveal the original counter, not retain a second panel. '
                if task == 'bottle_cabinet' else '')
    return ('Use case: precise-object-edit. Edit Image 1, the approved HUMAN OPENING, as the fixed canvas. '
            'Image 2 is the original ROBOT END only to identify closed furniture, its handle and mounts; '
            'do not copy its camera shift, robot limbs or background layout. '
            f'Complete this one task: {target} is fully inside the original furniture and hidden after closure. '
            'Remove the target from the countertop without adding a second object. '
            f'Close the existing {furniture} with its original hinge/slide, preserving its true thickness, '
            'front decoration, handle length, mount positions and material. '
            f'{transport_hand} is empty and withdrawn clear. {closing_hand} remains the SAME EMPTY FIST as Image 1, '
            'thumb against its own fingers, backs of curled fingers touching the original front/bar area; '
            'no hook or pinch around the handle. '
            'Keep the camera, cropped boundaries and EVERY stationary prop from Image 1 in place, '
            'including silhouettes, cut/broken edges, appliance controls and markings. '
            'Only the task object, articulated furniture and two human arms can change. '
            'Do not invent appliances or a sink in areas uncovered by a moving hand. '
            + topology + observation + ' One 1536x1024 image, no text.')


def visible_fist_opening_prompt(scene, pose):
    return (opening_prompt(scene, pose) +
            ' Initial human resting-pose adjustment: show the existing anatomical RIGHT hand as an empty '
            'relaxed fist just inside the right edge, connected to one charcoal-sleeved forearm entering '
            'from the lower-right edge. Keep it clear of the bottle, door and handle; no early task contact. '
            'Palm creases face the camera and thumb rests on its own curled fingers on image-right '
            'when knuckles point up. Exactly two arms total. Do not widen or move the camera to reveal this hand. '
            'LEFT stays at the corresponding source wrist, ready to pick up the still-supported bottle.')


def closure_prompt(observation, *, visible_hands=('LEFT', 'RIGHT'), closing_hand='RIGHT'):
    """Use only the matching source state; an opening image can reintroduce the target."""
    if not set(visible_hands) <= {'LEFT', 'RIGHT'} or closing_hand not in ('LEFT', 'RIGHT'):
        raise ValueError('Specify anatomical hands actually visible in the source crop')
    poses = []
    for hand in ('LEFT', 'RIGHT'):
        if hand not in visible_hands:
            poses.append(f'{hand} is outside the original crop: do not add any part of that hand or arm.')
        elif hand == closing_hand:
            thumb = 'image-right' if hand == 'RIGHT' else 'image-left'
            poses.append(f'{hand} empty fully curled loose fist, palm creases toward camera and thumb on {thumb} '
                         'when knuckles point image-up; thumb rests on its own curled fingers. '
                         'The backs of curled fingers contact the original front surface. '
                         'No thumb or finger hooks behind a handle and no handle is enclosed in the fist.')
        else:
            thumb = 'image-right' if hand == 'LEFT' else 'image-left'
            poses.append(f'{hand} empty relaxed dorsal hand, thumb on {thumb} when fingers point image-up, '
                         'at its existing wrist, clear of furniture.')
    return ('Use case: precise-object-edit. Edit this original robot frame as the fixed canvas. '
            'Preserve source camera projection, crop, furniture pose, handles, mounting posts and stationary props. '
            'Replace only visible robot hands and forearms with photoreal light-tan human hands, short nails and charcoal sleeves '
            'at corresponding wrists. Replace the ENTIRE attached metallic forearm, not just its end. '
            + ' '.join(poses) + ' ' + observation+
            ' Preserve handle length relative to the panel; natural hand occlusion is allowed. '
            'Do not lengthen, move or erase a handle to make it visible around the fist. No additional visible scene, robot remnants or labels. '
            'One 1536x1024 image.')


def segment_prompt(phase, observation):
    action = (
        'LEFT closes its fingers around the original bottle while the bottle is supported, lifts it, '
        'places it fully supported inside the original open cabinet, releases it and clears the door. '
        'Then RIGHT enters already curled into an empty fist and brings the backs of its curled fingers '
        'to the original door contact point. After LEFT clears, RIGHT starts pushing the door along its original hinge arc. '
        'Finish at the supplied first clearly visible dorsal-contact state with the door still partly open. '
        'Keep the source crop; do not expose an initially hidden RIGHT hand by moving the camera.'
        if phase == 'place' else
        'Start with the bottle already supported inside the cabinet and LEFT empty and clear. '
        'RIGHT is already touching the door with the backs of its curled fingers. '
        'Keep this same empty fist, with thumb resting against its own fingers, and push the door closed. '
        'Maintain visible contact until closure, following the original hinge arc. '
        'The same thin rigid door and fixed handle rotate together without bending or changing thickness. '
        'No regrasp, handle grip, reopening, placement action or post-task gesture.')
    return ('How the reference pictures align with the target video — Picture 1 (from Shot 1) '
            'aligns with 0.00 seconds; Picture 2 (from Shot 1) aligns with 5.125 seconds.\n\n'
            'integrated_multimodal_description:\n[Shot 1] Live-action, fixed source first-person camera. '
            + action + ' ' + observation +
            ' Exactly two anatomically coherent hands, each attached to its existing forearm. '
            'Keep the original camera crop, furniture dimensions, handle mounts, object materials and all stationary props. '
            'One natural continuous motion, no empty grasp, extra hand, cuts, camera motion or duplicated objects.\n\n'
            'overall_soundscape:\nQuiet room and soft contact sounds.\n\nnon_diegetic_music:\nNone.\n')
