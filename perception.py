from __future__ import annotations

import base64
import json
import logging
import os
import re
from dataclasses import dataclass
from io import BytesIO
from typing import Optional

import cv2
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)
logging.getLogger('openai').setLevel(logging.ERROR)
logging.getLogger('httpx').setLevel(logging.ERROR)

_HSV_RANGES: dict[str, list[tuple[int, int, int]]] = {
    'red': [(0, 100, 60), (10, 255, 255), (170, 100, 60), (180, 255, 255)],
    'blue': [(100, 100, 60), (130, 255, 255)],
    'green': [(40, 60, 60), (80, 255, 255)],
    'yellow': [(20, 100, 100), (35, 255, 255)],
    'orange': [(11, 100, 100), (19, 255, 255)],
    'purple': [(130, 50, 50), (160, 255, 255)],
    'white': [(0, 0, 200), (180, 30, 255)],
}

_SHAPE_SYNONYMS = {
    'cube': ['cube', 'block', 'box', 'square'],
    'bowl': ['bowl', 'container', 'bin', 'dish', 'receptacle', 'cylinder'],
}


@dataclass
class Detection:
    label: str
    bbox: list[int]
    centroid: tuple[int, int]
    confidence: float = 1.0

    @classmethod
    def from_bbox(cls, label: str, bbox: list[int], confidence: float = 1.0) -> 'Detection':
        x1, y1, x2, y2 = bbox
        return cls(label=label, bbox=bbox, centroid=(int((x1 + x2) / 2), int((y1 + y2) / 2)), confidence=confidence)


def _encode_image_b64(rgb: np.ndarray) -> str:
    image = Image.fromarray(rgb)
    buffer = BytesIO()
    image.save(buffer, format='JPEG', quality=90)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def _clean_json(text: str) -> str:
    return re.sub(r'^```[a-z]*\n?', '', text.strip()).rstrip('`').strip()


def _parse_with_gpt4o(text: str, client) -> tuple[str, Optional[str]]:
    system = (
        'Extract the pick target and optional place target from a robot instruction. '
        'Return only JSON with keys "pick" and "place". Use null for "place" if the user only asks to pick an object.'
    )
    response = client.chat.completions.create(
        model='gpt-4o',
        temperature=0,
        max_tokens=80,
        messages=[
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': text},
        ],
    )
    payload = json.loads(_clean_json(response.choices[0].message.content))
    return payload['pick'], payload.get('place')


def _detect_with_gpt4o(rgb: np.ndarray, descriptions: list[str], client) -> list[Detection]:
    image_b64 = _encode_image_b64(rgb)
    height, width = rgb.shape[:2]
    prompt = '\n'.join(f'{index + 1}. {description}' for index, description in enumerate(descriptions))
    system = (
        f'You are grounding object descriptions in a {width}x{height} top-down robot image. '
        'Return only a JSON array in the same order as the descriptions. '
        'Each item must be {"label": "<description>", "bbox": [x1, y1, x2, y2]} or {"label": "<description>", "bbox": null}.'
    )
    response = client.chat.completions.create(
        model='gpt-4o',
        temperature=0,
        max_tokens=300,
        messages=[
            {'role': 'system', 'content': system},
            {
                'role': 'user',
                'content': [
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{image_b64}', 'detail': 'high'}},
                    {'type': 'text', 'text': f'Locate:\n{prompt}'},
                ],
            },
        ],
    )
    items = json.loads(_clean_json(response.choices[0].message.content))
    detections = []
    for item, description in zip(items, descriptions):
        bbox = item.get('bbox')
        if bbox is None:
            continue
        x1, y1, x2, y2 = [int(value) for value in bbox]
        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width - 1))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height - 1))
        if x2 <= x1 or y2 <= y1:
            continue
        detections.append(Detection.from_bbox(description, [x1, y1, x2, y2]))
    return detections


def _fallback_parse_prompt(text: str) -> tuple[str, Optional[str]]:
    patterns = [
        r'(?:pick up|grab|take)\s+the\s+(.+?)\s+and\s+(?:place|put|drop|move)\s+it\s+(?:in(?:to)?|on(?:to)?)\s+the\s+(.+)',
        r'(?:move|transfer)\s+the\s+(.+?)\s+(?:to|into|onto)\s+the\s+(.+)',
        r'(?:place|put)\s+the\s+(.+?)\s+in(?:to)?\s+the\s+(.+)',
    ]
    pick_only_patterns = [
        r'(?:pick up|pick|grab|take)\s+the\s+(.+)',
        r'(?:pick up|pick|grab|take)\s+(.+)',
    ]
    text = text.strip()
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip().rstrip('.,'), match.group(2).strip().rstrip('.,')
    for pattern in pick_only_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).strip().rstrip('.,'), None
    parts = re.split(r'\s+and\s+', text, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) == 2:
        return parts[0].strip(), parts[1].strip()
    raise ValueError(f'Could not parse prompt: {text!r}')


def _extract_colour_shape(description: str) -> tuple[Optional[str], Optional[str]]:
    text = description.lower()
    colour = next((name for name in _HSV_RANGES if name in text), None)
    shape = None
    for canonical, aliases in _SHAPE_SYNONYMS.items():
        if any(alias in text for alias in aliases):
            shape = canonical
            break
    return colour, shape


def canonical_scene_label(description: str) -> Optional[str]:
    colour, shape = _extract_colour_shape(description)
    if colour is None or shape is None:
        return None
    return f'{colour}_{shape}'


def _colour_mask(rgb: np.ndarray, colour: str) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ranges = _HSV_RANGES[colour]
    if len(ranges) == 4:
        mask_a = cv2.inRange(hsv, np.array(ranges[0]), np.array(ranges[1]))
        mask_b = cv2.inRange(hsv, np.array(ranges[2]), np.array(ranges[3]))
        mask = cv2.bitwise_or(mask_a, mask_b)
    else:
        mask = cv2.inRange(hsv, np.array(ranges[0]), np.array(ranges[1]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def _touches_image_border(contour, width: int, height: int) -> bool:
    x, y, w, h = cv2.boundingRect(contour)
    return x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1


def _score_contour(contour, shape: Optional[str]) -> float:
    x, y, w, h = cv2.boundingRect(contour)
    area = float(cv2.contourArea(contour))
    perimeter = max(float(cv2.arcLength(contour, True)), 1.0)
    circularity = 4.0 * np.pi * area / (perimeter * perimeter)
    aspect = w / max(h, 1)
    fill_ratio = area / max(w * h, 1)
    if shape == 'cube':
        return -abs(aspect - 1.0) * 2.0 - abs(fill_ratio - 0.85) * 4.0 - abs(area - 350.0) / 350.0
    if shape == 'bowl':
        return area * 0.002 - abs(aspect - 1.0) * 2.0 - abs(fill_ratio - 0.65) * 4.0 - abs(circularity - 0.3) * 0.5
    return area


def _detect_with_hsv(rgb: np.ndarray, description: str) -> Optional[Detection]:
    colour, shape = _extract_colour_shape(description)
    if colour is None:
        return None
    mask = _colour_mask(rgb, colour)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    height, width = mask.shape
    non_border = [contour for contour in contours if not _touches_image_border(contour, width, height)]
    candidates = non_border or contours
    best = max(candidates, key=lambda contour: _score_contour(contour, shape))
    if cv2.contourArea(best) < 40:
        return None
    moments = cv2.moments(best)
    if moments['m00'] == 0:
        return None
    u = int(moments['m10'] / moments['m00'])
    v = int(moments['m01'] / moments['m00'])
    x, y, w, h = cv2.boundingRect(best)
    return Detection(label=description, bbox=[x, y, x + w, y + h], centroid=(u, v))


class Perceiver:
    def __init__(self):
        api_key = os.environ.get('OPENAI_API_KEY')
        if api_key:
            from openai import OpenAI

            self._client = OpenAI(api_key=api_key, max_retries=0, timeout=8.0)
            self._backend = 'gpt4o'
        else:
            self._client = None
            self._backend = 'hsv_fallback'

    @property
    def backend(self) -> str:
        return self._backend

    def parse_prompt(self, text: str) -> tuple[str, Optional[str]]:
        if self._backend == 'gpt4o':
            try:
                return _parse_with_gpt4o(text, self._client)
            except Exception:
                pass
        return _fallback_parse_prompt(text)

    def detect_objects(self, rgb: np.ndarray, descriptions: list[str]) -> list[Detection]:
        detections: list[Detection] = []
        if self._backend == 'gpt4o':
            try:
                detections = _detect_with_gpt4o(rgb, descriptions, self._client)
            except Exception:
                pass
        found = {detection.label for detection in detections}
        for description in descriptions:
            if description in found:
                continue
            detection = _detect_with_hsv(rgb, description)
            if detection is not None:
                detections.append(detection)
        return detections

    def annotate_image(self, rgb: np.ndarray, detections: list[Detection]) -> np.ndarray:
        output = rgb.copy()
        for detection in detections:
            x1, y1, x2, y2 = detection.bbox
            cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(output, detection.centroid, 5, (255, 0, 0), -1)
            cv2.putText(output, detection.label[:30], (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        return output
