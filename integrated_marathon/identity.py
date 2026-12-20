"""Conservative recovery of fragmented tracks and ambiguous bib ownership."""
import numpy as np

from clothing import clothing_distance


def center(box):
    return np.asarray(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2))


def overlap(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return area / max(1, (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area)


def reconnect(box, appearance, people, observed_raw, frame, fps, samples, other_boxes):
    """Return a unique dormant segment only when motion, size and clothing agree."""
    if appearance is None:
        return None
    options = []
    for pid, state in people.items():
        gap = frame - state['last_frame']
        if state['raw_id'] in observed_raw or not samples <= gap <= .8 * fps:
            continue
        if state.get('split_retired') or state['seen_count'] < 3 or not state.get('ever_moving'):
            continue
        old = state['box']
        height = old[3] - old[1]
        new_height = box[3] - box[1]
        if min(height, new_height) < 55 or not .65 <= new_height / height <= 1.55:
            continue
        past = state.get('trajectory_tail', [])
        if len(past) < 2:
            continue
        first, last = past[0], past[-1]
        velocity = (center(last[1]) - center(first[1])) / max(1, last[0] - first[0])
        prediction = center(last[1]) + velocity * gap
        displacement = center(box) - center(old)
        if np.linalg.norm(velocity) > .1 and np.dot(displacement, velocity) < -2:
            continue
        error = float(np.linalg.norm(center(box) - prediction)) / height
        distance = clothing_distance(state.get('appearance'), appearance)
        if error > .30 or distance > .22:
            continue
        if any(np.linalg.norm(center(other) - prediction) / height <= error + .12 for other in other_boxes):
            continue
        options.append((error + distance, pid))
    options.sort()
    if options and (len(options) == 1 or options[1][0] - options[0][0] >= .12):
        return options[0][1]
    return None


def associate_pose(frame, visible, model):
    """Attach shoulder/hip quadrilaterals only to unambiguous pose/person matches."""
    result = model.predict(frame, device=0, imgsz=960, conf=.30, classes=[0], verbose=False)[0]
    if result.boxes is None or result.keypoints is None:
        return
    boxes = result.boxes.xyxy.cpu().numpy()
    points = result.keypoints.data.cpu().numpy()
    pairs = []
    for pid, person in visible.items():
        for index, box in enumerate(boxes):
            score = overlap(person['box'], box)
            if score >= .55:
                pairs.append((score, pid, index))
    for score, pid, index in pairs:
        rivals = [v for v, p, i in pairs if (p == pid or i == index) and (p, i) != (pid, index)]
        if rivals and score - max(rivals) < .12:
            continue
        person = visible[pid]
        if points.shape[2]>=3:
            person["landmarks"]=points[index].copy()
            ankles=[p for p in points[index][[15,16]] if p[2]>=.65 and
                    person["box"][0]<=p[0]<=person["box"][2]]
            if ankles:
                h=person["box"][3]-person["box"][1]
                y=float(max(p[1] for p in ankles))+.04*h
                if abs(y-person["box"][3])<=.12*h:
                    person["ankle"]=y
        torso = points[index][[5, 6, 12, 11]]
        if torso.shape[1] < 3 or min(torso[:, 2]) < .5:
            continue
        visible[pid]['pose_torso'] = torso[:, :2].astype(np.float32)


def pose_cost(box, person):
    import cv2

    torso = person.get('pose_torso')
    if torso is None:
        return None
    hull = cv2.convexHull(torso)
    if cv2.contourArea(hull) < 25:
        return None
    midpoint = center(box)
    scale = max(1, person['box'][3] - person['box'][1])
    distance = cv2.pointPolygonTest(hull, tuple(map(float, midpoint)), True) / scale
    return distance


def unambiguous_pose_owner(box, contenders):
    scores = [(pose_cost(box, person), pid) for pid, person in contenders.items()]
    if any(score is None for score, _ in scores):
        return None
    scores.sort(reverse=True)
    if scores and scores[0][0] >= -.025 and (len(scores) == 1 or scores[0][0] - scores[1][0] >= .035):
        return scores[0][1]
    return None


def partial_number(text):
    """Save incomplete evidence without guessing digits or granting a full vote."""
    import re

    value = re.sub(r'[^0-9?]', '', str(text))
    count = sum(c.isdigit() for c in value)
    return value if 3 <= count <= 4 and len(value) <= 5 else ''
