import math
from typing import Dict, Tuple, List

# MediaPipe Hands landmark indices for reference
# 0:wrist
# Thumb: 1:CMC, 2:MCP, 3:IP, 4:Tip
# Index: 5:MCP, 6:PIP, 7:DIP, 8:Tip
# Middle: 9:MCP, 10:PIP, 11:DIP, 12:Tip
# Ring: 13:MCP, 14:PIP, 15:DIP, 16:Tip
# Pinky: 17:MCP, 18:PIP, 19:DIP, 20:Tip

def _angle(a, b, c) -> float:
    """Return angle ABC (in degrees) with b as vertex. Points are (x,y)."""
    ax, ay = a
    bx, by = b
    cx, cy = c
    ab = (ax - bx, ay - by)
    cb = (cx - bx, cy - by)
    dot = ab[0]*cb[0] + ab[1]*cb[1]
    lab = math.hypot(*ab)
    lcb = math.hypot(*cb)
    if lab * lcb == 0:
        return 0.0
    cosang = max(-1.0, min(1.0, dot / (lab * lcb)))
    return math.degrees(math.acos(cosang))

def _get_point(landmarks, idx, w, h):
    lm = landmarks[idx]
    return (lm.x * w, lm.y * h)

def finger_states(landmarks, image_size: Tuple[int, int]) -> Dict[str, bool]:
    """Return dict of which fingers are open using joint angles."""
    w, h = image_size
    # Get keypoints
    pts = {i: _get_point(landmarks, i, w, h) for i in range(21)}

    # Angles at PIP for the four fingers
    def pip_open(mcp, pip, tip, thresh=160.0):
        ang = _angle(pts[mcp], pts[pip], pts[tip])
        return ang > thresh

    # Thumb angle at IP
    def thumb_open(mcp=2, ip=3, tip=4, thresh=160.0):
        ang = _angle(pts[mcp], pts[ip], pts[tip])
        return ang > thresh

    return {
        "thumb": thumb_open(),
        "index": pip_open(5, 6, 8),
        "middle": pip_open(9, 10, 12),
        "ring": pip_open(13, 14, 16),
        "pinky": pip_open(17, 18, 20),
    }

def _vector(a, b):
    return (b[0]-a[0], b[1]-a[1])

def _angle_between(v1, v2) -> float:
    dot = v1[0]*v2[0] + v1[1]*v2[1]
    l1 = math.hypot(*v1)
    l2 = math.hypot(*v2)
    if l1*l2 == 0:
        return 180.0
    cosang = max(-1.0, min(1.0, dot/(l1*l2)))
    return math.degrees(math.acos(cosang))

def classify_gesture(landmarks, image_size: Tuple[int,int]) -> Tuple[str, Dict[str, bool]]:
    """Return (gesture_name, states)."""
    w, h = image_size
    states = finger_states(landmarks, (w, h))

    open_count = sum(1 for k,v in states.items() if v)
    # Basic gestures
    if open_count == 0:
        return "Fist", states
    if open_count == 5:
        return "Open Palm", states

    # Peace sign: index + middle open, ring+pinky closed. Thumb can be either, but prefer closed.
    if states["index"] and states["middle"] and (not states["ring"]) and (not states["pinky"]):
        return "Peace Sign", states

    # Thumbs up: thumb open, others closed, and thumb pointing up (y decreases from MCP to TIP)
    # Check orientation
    mcp = _get_point(landmarks, 2, w, h)
    tip = _get_point(landmarks, 4, w, h)
    thumb_vec = _vector(mcp, tip)
    up_vec = (0.0, -1.0)  # up in image coordinates (y smaller is up)
    angle_to_up = _angle_between(thumb_vec, up_vec)
    # Conditions
    others_closed = (not states["index"]) and (not states["middle"]) and (not states["ring"]) and (not states["pinky"])
    if states["thumb"] and others_closed and angle_to_up < 35 and (tip[1] < mcp[1]):
        return "Thumbs Up", states

    # If ambiguous, return the closest match by rules
    # Prefer Peace Sign if two fingers open are index+middle
    if states["index"] and states["middle"] and open_count == 2:
        return "Peace Sign", states

    # Default
    return "Unknown", states
