"""
Beauty Processing Pipeline

Orchestrates all 10 beauty modules in the correct order.
"""

import numpy as np
import cv2
from modules.face_detect import detect_faces
from modules.face_segment import parse_face_regions
from modules.skin_beautify import skin_beautify
from modules.skin_smooth import skin_smooth
from modules.skin_whiten import skin_whiten
from modules.face_slim import face_slim
from modules.body_slim import body_slim
from modules.eye_enlarge import eye_enlarge
from modules.nose_slim import nose_slim
from modules.lip_enhance import lip_enhance
from modules.blemish_remove import blemish_remove
from modules.teeth_whiten import teeth_whiten


# Pipeline execution order (from the technical design document)
PIPELINE_ORDER = [
    # Step 1: Repair (remove blemishes first)
    {"name": "祛痘祛斑", "module": "blemish_remove", "required": True},
    # Step 2: Smoothing (foundation for later steps)
    {"name": "磨皮", "module": "skin_smooth", "required": True},
    # Step 3: Color adjustments
    {"name": "美肤", "module": "skin_beautify", "required": True},
    {"name": "美白", "module": "skin_whiten", "required": True},
    # Step 4: Local facial features (before face slimming)
    {"name": "美牙", "module": "teeth_whiten", "required": False},
    {"name": "大眼", "module": "eye_enlarge", "required": True},
    {"name": "瘦鼻", "module": "nose_slim", "required": True},
    {"name": "丰唇", "module": "lip_enhance", "required": True},
    # Step 5: Global face deformation (last)
    {"name": "瘦脸", "module": "face_slim", "required": True},
    # Step 6: Body (independent of face)
    {"name": "瘦身", "module": "body_slim", "required": False},
]


class BeautyPipeline:
    """
    Beauty processing pipeline.

    Processes an image through all enabled beauty modules in the correct order.
    """

    def __init__(self):
        self.face_info = None
        self.face_regions = None

    def process(self, image: np.ndarray, params: dict, target_face: int = 0) -> dict:
        """
        Process an image through the beauty pipeline.

        Args:
            image: Input BGR image
            params: Dictionary of module parameters, e.g.:
                {
                    "skin_beautify": {"evenness": 50, "brightness_boost": 30, ...},
                    "skin_smooth": {"smooth_strength": 40, "detail_preserve": 70},
                    ...
                }
            target_face: Index of face to process (0 = largest face)

        Returns:
            {
                "image": np.ndarray,  # Processed image
                "faces_detected": int,
                "face_regions": dict,  # Parsed face regions
            }
        """
        # Step 0: Face detection & segmentation
        faces = detect_faces(image)
        if not faces:
            return {
                "image": image,
                "faces_detected": 0,
                "face_regions": None,
                "error": "No face detected in the image",
            }

        face = faces[min(target_face, len(faces) - 1)]
        landmarks_106 = face.get("landmark_106")
        landmarks_5 = face.get("landmark_5")

        # Fallback: if 106-point landmarks not available, use 5-point
        if landmarks_106 is None:
            return {
                "image": image,
                "faces_detected": len(faces),
                "face_regions": None,
                "error": "106-point landmarks not available. Try a clearer face photo.",
            }

        # Parse face regions
        face_regions = parse_face_regions(image, landmarks_106)

        result = image.copy()

        # Execute pipeline modules in order
        for step in PIPELINE_ORDER:
            module_name = step["module"]
            module_params = params.get(module_name, {})

            # Skip if no parameters provided (module disabled)
            if not module_params:
                continue

            try:
                result = self._apply_module(result, module_name, module_params,
                                           landmarks_106, face_regions)
            except Exception as e:
                print(f"Warning: Module {module_name} failed: {e}")
                continue

        return {
            "image": result,
            "faces_detected": len(faces),
            "face_regions": face_regions,
        }

    def _apply_module(
        self,
        image: np.ndarray,
        module_name: str,
        params: dict,
        landmarks_106: np.ndarray,
        face_regions: dict,
    ) -> np.ndarray:
        """Apply a single beauty module."""

        if module_name == "skin_beautify":
            return skin_beautify(
                image,
                skin_mask=face_regions["skin"],
                evenness=params.get("evenness", 0),
                brightness_boost=params.get("brightness_boost", 0),
                glow_intensity=params.get("glow_intensity", 0),
                tone_warm=params.get("tone_warm", 0),
            )

        elif module_name == "skin_smooth":
            return skin_smooth(
                image,
                skin_mask=face_regions["skin"],
                smooth_strength=params.get("smooth_strength", 0),
                detail_preserve=params.get("detail_preserve", 70),
            )

        elif module_name == "skin_whiten":
            return skin_whiten(
                image,
                skin_mask=face_regions["skin"],
                whiteness=params.get("whiteness", 0),
                tone_style=params.get("tone_style", "neutral"),
                transparency=params.get("transparency", 0),
                shadow_lift=params.get("shadow_lift", 0),
            )

        elif module_name == "face_slim":
            return face_slim(
                image,
                landmarks_106=landmarks_106,
                slim_strength=params.get("slim_strength", 0),
                jaw_narrow=params.get("jaw_narrow", 0),
                chin_shape=params.get("chin_shape", 0),
            )

        elif module_name == "body_slim":
            return body_slim(
                image,
                landmarks_106=landmarks_106,
                waist_slim=params.get("waist_slim", 0),
                shoulder_slim=params.get("shoulder_slim", 0),
            )

        elif module_name == "eye_enlarge":
            return eye_enlarge(
                image,
                landmarks_106=landmarks_106,
                enlarge_strength=params.get("enlarge_strength", 0),
                outer_corner_lift=params.get("outer_corner_lift", 0),
                pupil_brighten=params.get("pupil_brighten", 0),
            )

        elif module_name == "nose_slim":
            return nose_slim(
                image,
                landmarks_106=landmarks_106,
                slim_strength=params.get("slim_strength", 0),
                wing_narrow=params.get("wing_narrow", 0),
                bridge_highlight=params.get("bridge_highlight", 0),
            )

        elif module_name == "lip_enhance":
            return lip_enhance(
                image,
                landmarks_106=landmarks_106,
                lip_size=params.get("lip_size", 0),
                lip_fullness=params.get("lip_fullness", 0),
                lip_color=params.get("lip_color", None),
                lip_smooth=params.get("lip_smooth", 0),
            )

        elif module_name == "blemish_remove":
            return blemish_remove(
                image,
                skin_mask=face_regions["skin"],
                acne_remove=params.get("acne_remove", 0),
                spot_remove=params.get("spot_remove", 0),
            )

        elif module_name == "teeth_whiten":
            return teeth_whiten(
                image,
                landmarks_106=landmarks_106,
                whiten_strength=params.get("whiten_strength", 0),
                brightness=params.get("brightness", 0),
                yellow_remove=params.get("yellow_remove", 0),
            )

        else:
            return image
