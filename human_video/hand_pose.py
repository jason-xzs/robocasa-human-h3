"""Image-plane hand orientation; surface and finger direction are explicit.

Reference: Temple University Press Hands-on Anatomy, figure 4.4 (right palmar
hand, fingers downward, thumb image-left). Rotating the view 180 degrees gives
an upright right palmar hand with thumb image-right. Dorsal view reverses this.
This describes a reference pose; it does not infer anatomy from image pixels.
"""

REFERENCE = 'https://temple.manifoldapp.org/read/a852952e-bd23-4a54-be97-be3a7ef5039f/section/fb71fe32-554a-413c-ab1d-0454b2fb90cb'
_THUMB_UPRIGHT = {('right','palmar'):'right', ('left','palmar'):'left',
                  ('right','dorsal'):'left', ('left','dorsal'):'right'}
_DIRECTIONS = ['up','left','down','right']


def thumb_direction(hand, surface, fingers='up'):
    if (hand,surface) not in _THUMB_UPRIGHT or fingers not in _DIRECTIONS:
        raise ValueError('Hand left/right, surface palmar/dorsal and explicit finger direction required')
    base = _DIRECTIONS.index(_THUMB_UPRIGHT[hand,surface])
    return _DIRECTIONS[(base + _DIRECTIONS.index(fingers)) % 4]


def describe(hand, surface, fingers='up'):
    thumb = thumb_direction(hand,surface,fingers)
    visible = 'palm creases and thenar pad' if surface=='palmar' else 'back-of-hand tendons and fingernails'
    return (f'Anatomical {hand.upper()} hand, {surface} surface toward camera ({visible}), '
            f'finger/knuckle axis points image-{fingers.upper()}: '
            f'thumb/thenar side must be image-{thumb.upper()}. '
            'This is anatomical handedness, independent of which side of the image the wrist occupies.')
